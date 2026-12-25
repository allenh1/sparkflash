// Copyright (c) 2026 Hunter L. Allen
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

// Cluster control, the model shelf and the playground. The cluster pages talk to the lead's
// agent through the console; only administrators reach them.

function needsAgent(view) {
  if (S.me.console.agent) return false;
  put(view.body,
    card(null, null, emptyState("No lead agent is set", "Launching, stopping and configuring the cluster goes through an agent on the lead node. Give this console the agent's address and secret file under Settings.", h("button", { class: "btn primary", onclick: () => go("settings/console") }, "Open settings")))
  );
  return true;
}

function jobBadge(job) {
  if (job.status === "running") return badge("accent", "Running");
  if (job.status === "succeeded") return badge("good", "Done");
  return badge("critical", "Failed" + (job.exit_code !== null && job.exit_code !== undefined ? " (" + job.exit_code + ")" : ""));
}

/** Follows one job's log until it ends. */
function showJob(job) {
  let timer = null;
  const status = h("div", { class: "row wrap" });
  const log = h("pre", { class: "log", tabIndex: 0 }, "Reading the log…");
  const fill = async () => {
    try {
      const data = await agent("/api/jobs/" + job.id);
      const pinned = log.scrollTop + log.clientHeight >= log.scrollHeight - 30;
      put(clear(status), jobBadge(data), h("span", { class: "muted" }, "Started " + F.stamp(data.started_ms)), data.finished_ms ? h("span", { class: "muted" }, "· took " + F.ms(data.finished_ms - data.started_ms)) : null, data.progress && data.progress.total ? h("span", { class: "muted" }, `· ${data.progress.done} of ${data.progress.total} ${data.progress.detail || ""}`) : null);
      log.textContent = (data.log || []).join("\n") || "(no output yet)";
      if (pinned) log.scrollTop = log.scrollHeight;
      if (data.status !== "running" && timer) {
        clearInterval(timer);
        timer = null;
      }
    } catch (error) {
      log.textContent = error.message;
    }
  };
  modal(
    job.label || job.kind,
    (close) => ({
      body: h("div", { class: "stack" }, status, job.command ? h("div", { class: "faint mono", style: "font-size:12px;overflow-wrap:anywhere" }, job.command) : null, log),
      foot: [h("button", { class: "btn", onclick: close }, "Close")],
    }),
    { wide: true }
  );
  fill();
  timer = setInterval(() => {
    if (!document.body.contains(log)) {
      clearInterval(timer);
      return;
    }
    fill();
  }, 2000);
}

/** Starts one of the lead's actions and opens its first job. */
async function runAction(name, body, after) {
  const reply = await agent("/api/actions/" + name, { method: "POST", body: body || {} });
  const jobs = reply.jobs || [];
  toast(jobs.length === 1 ? `Started: ${jobs[0].label || jobs[0].kind}.` : `Started ${jobs.length} jobs.`);
  if (after) after();
  if (jobs.length === 1) showJob(jobs[0]);
}

/** Averages unevenly spaced readings into the buckets a chart draws. */
function bucketize(points, fromMs, toMs, bucketSecs, fields) {
  const step = bucketSecs * 1000;
  const sums = new Map();
  for (const point of points) {
    if (point.t_ms < fromMs || point.t_ms >= toMs) continue;
    const t = Math.floor(point.t_ms / step) * step;
    const slot = sums.get(t) || { t, n: {}, sum: {} };
    for (const field of fields) {
      const value = point[field];
      if (value === null || value === undefined) continue;
      slot.sum[field] = (slot.sum[field] || 0) + Number(value);
      slot.n[field] = (slot.n[field] || 0) + 1;
    }
    sums.set(t, slot);
  }
  return [...sums.values()].sort((a, b) => a.t - b.t).map((slot) => {
    const out = { t: slot.t };
    for (const field of fields) out[field] = slot.n[field] ? slot.sum[field] / slot.n[field] : null;
    return out;
  });
}

const CLUSTER_WINDOWS = { "1h": 3600, "24h": 86400, "7d": 604800, "30d": 2592000, "90d": 7776000 };

async function pageCluster(view) {
  view.title("Cluster", "The serving group: its state, its nodes and what is running on it");
  if (needsAgent(view)) return;
  const box = h("div");
  put(view.tools, rangePicker(() => load()), h("button", { class: "btn icon", "aria-label": "Refresh", title: "Refresh", onclick: () => load() }, icon("refresh")));
  put(view.body, box);

  const confirmRun = async (button, name, ask) => {
    const yes = await confirmAction(ask);
    if (yes) act(button, () => runAction(name, {}, load));
  };

  const load = async () => {
    box.classList.add("stale");
    let state;
    let jobs;
    let series;
    let seen;
    try {
      const windowSecs = CLUSTER_WINDOWS[S.range] || 86400;
      [state, jobs, series, seen] = await Promise.all([agent("/api/state"), agent("/api/jobs"), agent("/api/series" + query({ window_secs: windowSecs })), api("/api/cluster" + query({ range: S.range }))]);
    } catch (error) {
      if (!view.alive()) return;
      put(clear(box), banner("critical", h("b", null, "The lead agent did not answer. "), error.message), h("p", { class: "muted" }, "The gateway keeps serving without it. Check that the agent is running on the lead and that both sides hold the same secret."));
      return;
    } finally {
      box.classList.remove("stale");
    }
    if (!view.alive()) return;
    const latest = state.latest || {};
    const telemetry = state.cluster || {};
    const online = latest.online === true;
    const ready = latest.ready === true;
    const live = seen.live || {};
    const busy = (jobs || []).filter((job) => job.status === "running");
    const next = [];

    if (state.config_error) next.push(banner("critical", h("b", null, "The lead's configuration has a problem. "), state.config_error));

    const launchButton = h(
      "button",
      {
        class: "btn primary",
        disabled: online,
        title: online ? "The group is already up" : "Start every rank",
        onclick: (event) =>
          confirmRun(event.currentTarget, "launch", {
            title: "Launch the cluster?",
            message: "Every rank is started with the saved configuration. Loading the weights takes a few minutes; the gateway answers 503 until rank 0 is ready.",
            confirm: "Launch",
          }),
      },
      "Launch"
    );
    const stopButton = h(
      "button",
      {
        class: "btn danger",
        onclick: (event) =>
          confirmRun(event.currentTarget, "stop", {
            title: "Stop the cluster?",
            message: live.in_flight > 0 ? `${F.int(live.in_flight)} ${live.in_flight === 1 ? "call is" : "calls are"} being served right now. Rank 0 drains first, then every rank is stopped; callers get errors until it is launched again.` : "Every rank is stopped. Callers get errors until it is launched again.",
            confirm: "Stop the cluster",
            danger: true,
          }),
      },
      "Stop"
    );
    const checkButton = h("button", { class: "btn", title: "Ask every node whether its rank process is alive. Changes nothing.", onclick: (event) => act(event.currentTarget, () => runAction("status", {}, load)) }, "Check the ranks");
    const syncButton = h(
      "button",
      {
        class: "btn",
        title: "Copy the build (binary and kernels) from the lead to the other nodes",
        onclick: (event) =>
          confirmRun(event.currentTarget, "sync", {
            title: "Copy the build to every node?",
            message: "The lead's binary and kernel files are copied to the other nodes. A running group keeps the files it started with; the copies are used at the next launch.",
            confirm: "Copy",
          }),
      },
      "Deploy the build"
    );

    next.push(
      h(
        "section",
        { class: "card" },
        h(
          "div",
          { class: "card-body row wrap", style: "gap:16px" },
          h(
            "div",
            { class: "grow" },
            h("div", { class: "row wrap" }, h("h3", { style: "font-size:17px;font-weight:640" }, telemetry.model || (state.config && state.config.model ? state.config.model.id : "") || "No model selected"), online ? (ready ? badge("good", "Serving") : badge("warning", "Starting")) : badge("critical", "Offline"), busy.length ? badge("accent", busy.length === 1 ? busy[0].label || "1 job running" : busy.length + " jobs running") : null),
            h("div", { class: "muted", style: "margin-top:4px;font-size:13px" }, [state.hostname ? "Lead " + state.hostname : null, state.limits ? `${state.limits.world_size} ${state.limits.world_size === 1 ? "rank" : "ranks"}` : null, telemetry.max_seq_len ? F.compact(telemetry.max_seq_len) + " token window" : null, telemetry.fabric_mode ? "fabric: " + telemetry.fabric_mode : null].filter(Boolean).join(" · "))
          ),
          h("div", { class: "row wrap" }, checkButton, syncButton, stopButton, launchButton)
        ),
        // Why the page says offline: the lead's own words, kept out of the way because a stopped group always has them.
        state.last_error && !online ? h("details", { class: "card-note" }, h("summary", null, "What the lead's last reading said"), h("div", { class: "mono" }, state.last_error)) : null
      )
    );

    next.push(
      h(
        "div",
        { class: "grid kpis five gap-top" },
        kpi({ label: "Decode speed", tip: TIPS.decode(), value: F.rate(telemetry.decode_tok_per_s !== undefined ? telemetry.decode_tok_per_s : latest.decode_tok_per_s), unit: "tok/s", foot: "latest reading" }),
        kpi({ label: "Prefill speed", tip: help("Prefill speed", "Prompt tokens computed per second before the first reply token. Cached tokens are not computed and do not count here."), value: F.compact(telemetry.prefill_tok_per_s !== undefined ? telemetry.prefill_tok_per_s : latest.prefill_tok_per_s), unit: "tok/s", foot: "latest reading" }),
        kpi({ label: "Draft tokens kept", tip: help("Draft tokens kept", "The model drafts several tokens ahead and checks them in one step. This is the share of drafted tokens the check kept; the higher it is, the more tokens each step yields.", "It depends on the text being written. Code and repetitive text keep more than free-form reasoning."), value: F.pct(telemetry.acceptance_rate !== undefined ? telemetry.acceptance_rate : latest.acceptance_rate), foot: telemetry.draft_tokens_proposed ? `${F.compact(telemetry.draft_tokens_accepted)} of ${F.compact(telemetry.draft_tokens_proposed)}` : "" }),
        kpi({ label: "In lanes now", tip: help("Lanes", "A lane serves one call at a time. Calls past the number of lanes wait in a queue."), value: F.int(latest.running), foot: `${F.int(latest.waiting)} waiting` + (state.limits ? ` · ${F.int(state.limits.max_concurrency)} lanes` : "") }),
        kpi({ label: "Through the gateway", value: F.int(live.in_flight), foot: `${F.compact(live.served)} served since the console started` })
      )
    );

    const nodes = telemetry.nodes || [];
    next.push(
      h(
        "section",
        { class: "card gap-top" },
        h("div", { class: "card-head" }, h("div", { class: "grow" }, h("h3", null, "Nodes"), h("div", { class: "sub" }, "As rank 0 last reported them"))),
        h(
          "div",
          { class: "card-body flush" },
          table(
            [
              { title: "Rank", cell: (node) => badge("", String(node.rank), false) },
              { title: "Host", cell: (node) => h("span", { class: "mono" }, node.hostname || "–") },
              {
                title: "Memory in use",
                cell: (node) => {
                  if (!node.uma_total_gib) return "–";
                  const used = node.uma_total_gib - node.uma_free_gib;
                  return h("div", { class: "row", style: "min-width:220px" }, h("div", { class: "grow" }, meterBarPlain(used, node.uma_total_gib)), h("span", { class: "num muted nowrap" }, `${used.toFixed(0)} of ${node.uma_total_gib.toFixed(0)} GiB`));
                },
              },
              { title: "GPU clock", num: true, cell: (node) => (node.gpu_clock_mhz ? F.int(node.gpu_clock_mhz) + " MHz" : "–") },
              { title: "Driver", cell: (node) => node.driver_version || "–" },
              { title: "Rail 0", num: true, cell: (node) => (node.rail0_speed_mbps ? (node.rail0_speed_mbps / 1000).toFixed(0) + " Gb/s" : "–") },
              { title: "Rail 1", num: true, cell: (node) => (node.rail1_speed_mbps ? (node.rail1_speed_mbps / 1000).toFixed(0) + " Gb/s" : "–") },
            ],
            nodes,
            { empty: emptyState(online ? "No node report yet" : "The group is offline", online ? "Rank 0 has not reported its nodes yet." : "Launch the cluster to see its nodes here.") }
          )
        )
      )
    );

    const windowSecs = CLUSTER_WINDOWS[S.range] || 86400;
    const to = state.now_ms || Date.now();
    const range = { from_ms: to - windowSecs * 1000, to_ms: to, bucket_secs: seen.range.bucket_secs };
    const speed = bucketize(series.points || [], range.from_ms, range.to_ms, range.bucket_secs, ["decode_tok_per_s", "prefill_tok_per_s", "running", "waiting", "acceptance_rate"]);
    next.push(
      h(
        "div",
        { class: "grid two gap-top" },
        chartCard("Decode speed", "As the lead sampled it", { kind: "lines", label: "Decode speed over time", points: speed, range, format: (value) => F.rate(value) + " tok/s", series: [{ label: "Decode speed", color: SERIES[0], value: (p) => p.decode_tok_per_s }], empty: "The lead has no samples for this period." }, TIPS.decode()),
        chartCard("Lanes in use", "Calls running and waiting", { kind: "lines", label: "Lanes in use over time", points: speed, range, format: (value) => F.rate(value), series: [{ label: "Running", color: SERIES[0], value: (p) => p.running }, { label: "Waiting", color: SERIES[1], value: (p) => p.waiting }], empty: "The lead has no samples for this period." }),
        chartCard("Health check", "How long rank 0 took to answer the console", { kind: "lines", label: "Health check latency over time", points: (seen.series || []).map((sample) => ({ t: sample.t, ms: sample.v && sample.v.up ? sample.v.health_ms : null })), range: seen.range, format: F.ms, series: [{ label: "Answer time", color: SERIES[0], value: (p) => p.ms }], empty: "No health check was recorded in this period." }),
        chartCard("Draft tokens kept", "Share of drafted tokens the check kept", { kind: "lines", label: "Draft acceptance over time", points: speed, range, format: (value) => F.pct(value), series: [{ label: "Kept", color: SERIES[0], value: (p) => p.acceptance_rate }], empty: "The lead has no samples for this period." })
      )
    );

    next.push(
      h(
        "section",
        { class: "card gap-top" },
        h("div", { class: "card-head" }, h("div", { class: "grow" }, h("h3", null, "Activity"), h("div", { class: "sub" }, "Jobs the lead ran. Select one for its log."))),
        h(
          "div",
          { class: "card-body flush" },
          table(
            [
              { title: "Job", cell: (job) => h("div", null, h("span", { style: "font-weight:560" }, job.label || job.kind), h("div", { class: "sub truncate", style: "max-width:60ch" }, job.last_line || "")) },
              { title: "State", cell: jobBadge },
              { title: "Progress", cell: (job) => (job.progress && job.progress.total ? h("div", { class: "row", style: "min-width:140px" }, h("div", { class: "grow" }, meterBarPlain(job.progress.done, job.progress.total)), h("span", { class: "num muted" }, `${job.progress.done}/${job.progress.total}`)) : "") },
              { title: "Started", cell: (job) => h("span", { class: "nowrap" }, F.stamp(job.started_ms)) },
              { title: "Took", num: true, cell: (job) => (job.finished_ms ? F.ms(job.finished_ms - job.started_ms) : "…") },
            ],
            (jobs || []).slice().sort((a, b) => b.started_ms - a.started_ms).slice(0, 25),
            { empty: emptyState("No jobs yet", "Launches, stops, deploys and weight preparation show up here."), onRow: showJob }
          )
        )
      )
    );
    put(clear(box), ...next);
  };

  await load();
  every(15, () => load().catch(() => {}));
}

// ---- models ----

const VERDICTS = {
  runs: { kind: "good", text: "Runs here" },
  no_room: { kind: "warning", text: "Does not fit" },
  missing: { kind: "warning", text: "Missing a part" },
  unknown: { kind: "", text: "Not judged" },
};

function fitBadge(fit) {
  const verdict = VERDICTS[(fit && fit.verdict) || "unknown"] || VERDICTS.unknown;
  return badge(verdict.kind, verdict.text);
}

function fitDetail(model) {
  const fit = model.fit;
  if (!fit) return h("p", { class: "muted" }, "The lead did not judge this model.");
  return h(
    "div",
    { class: "stack" },
    h("div", { class: "row wrap" }, fitBadge(fit), model.gated ? badge("warning", "Gated on the Hub") : null, model.cached === false ? badge("", "Not downloaded", false) : null),
    h("p", null, fit.summary || ""),
    (fit.missing || []).length ? h("div", null, h("div", { class: "label" }, "What is missing"), h("ul", { style: "margin:6px 0 0;padding-left:18px" }, fit.missing.map((part) => h("li", null, typeof part === "string" ? part : JSON.stringify(part))))) : null,
    (fit.configurations || []).length
      ? table(
          [
            { title: "Nodes", num: true, cell: (row) => F.int(row.world) },
            { title: "Verdict", cell: (row) => fitBadge(row) },
            { title: "Engine", cell: (row) => (row.engine_ready ? "Ready" : "Not built") },
            { title: "Weights a node", num: true, cell: (row) => F.bytes(row.rank_weights_bytes) + (row.rank_weights_planned ? " (planned)" : "") },
            { title: "Cache a token", num: true, cell: (row) => F.bytes(row.kv_bytes_per_token) },
          ],
          fit.configurations
        )
      : null,
    h("dl", { class: "kv" }, fit.family ? [h("dt", null, "Family"), h("dd", null, fit.family)] : null, fit.window ? [h("dt", null, "Context window"), h("dd", null, F.int(fit.window) + " tokens")] : null, fit.weights_bytes ? [h("dt", null, "Weights"), h("dd", null, F.bytes(fit.weights_bytes) + (fit.weights_measured ? "" : " (estimated)"))] : null)
  );
}

async function pageModels(view) {
  view.title("Models", "What is on the lead's shelf, what fits this cluster, and swapping between them");
  if (needsAgent(view)) return;
  const box = h("div", null, card(null, null, emptyState("Reading the lead's model cache", "The lead checks every cached model against this cluster. On a large cache this takes a while.")));
  put(view.tools, h("button", { class: "btn icon", "aria-label": "Refresh", title: "Refresh", onclick: () => load() }, icon("refresh")));
  put(view.body, box);

  const shelfActions = (item, load) => {
    if (item.active) return badge("good", "Selected");
    if (item.preparing) return badge("accent", "Preparing");
    if (!item.compatible) return h("span", { class: "faint", title: item.note || "" }, "Needs another layout");
    if (item.prepared) {
      return h(
        "button",
        {
          class: "btn sm primary",
          onclick: async (event) => {
            const yes = await confirmAction({
              title: "Swap to this model?",
              message: `The serving group is stopped, ${item.id} becomes the selected model, and the group is launched with it. Callers get errors from the stop until the new model is ready, usually a few minutes. If the launch fails the cluster stays down until you launch again.`,
              confirm: "Stop and swap",
              danger: true,
            });
            if (yes) act(event.target, () => runAction("swap", { id: item.id }, load));
          },
        },
        "Swap to it"
      );
    }
    if (!item.complete) {
      return h("button", { class: "btn sm", title: "Fetch the rest of this model to the lead's cache", onclick: (event) => act(event.currentTarget, () => runAction("download", { id: item.id }, load)) }, "Finish download");
    }
    return h(
      "button",
      {
        class: "btn sm",
        title: "Build each node's share of the weights while the current model keeps serving",
        onclick: (event) => act(event.currentTarget, () => runAction("prepare-model", { id: item.id }, load)),
      },
      "Prepare in background"
    );
  };

  const search = h("input", { class: "input", type: "search", placeholder: "Search Hugging Face, or paste a model id", "aria-label": "Search models", style: "max-width:420px" });
  const results = h("div");
  const runSearch = async (button) => {
    const text = search.value.trim();
    if (!text) return;
    await act(button, async () => {
      put(clear(results), emptyState("Searching", "Asking the lead to search and judge each result."));
      const data = await agent("/api/models/search" + query({ q: text, limit: 12 }));
      clear(results);
      if (data.error) put(results, banner("warning", data.error));
      put(results,
        table(
          [
            { title: "Model", cell: (model) => h("div", null, h("span", { class: "mono" }, model.id), h("div", { class: "sub" }, [model.family, model.context_tokens ? F.compact(model.context_tokens) + " window" : null, model.downloads ? F.compact(model.downloads) + " downloads" : null].filter(Boolean).join(" · "))) },
            { title: "On this cluster", cell: (model) => h("div", null, fitBadge(model.fit), h("div", { class: "sub", style: "white-space:normal;max-width:60ch" }, model.fit ? model.fit.summary : "")) },
            { title: "", cell: (model) => (model.cached && model.complete ? badge("", "On the shelf", false) : model.fit && model.fit.verdict === "runs" ? h("button", { class: "btn sm", onclick: (event) => act(event.currentTarget, async () => { const yes = await confirmAction({ title: "Download this model?", message: `${model.id} is fetched from Hugging Face to the lead's cache. Large models take a long time and a lot of disk.` + (model.gated ? " The Hub gates this repository: the lead needs a Hub login that has accepted its terms." : ""), confirm: "Download" }); if (yes) await runAction("download", { id: model.id }, load); }) }, "Download") : null) },
          ],
          data.models || [],
          { empty: emptyState("No model found", "Nothing on the Hub or in the cache matches."), onRow: (model) => drawer(model.id, fitDetail(model)) }
        )
      );
    });
  };
  search.addEventListener("keydown", (event) => {
    if (event.key === "Enter") runSearch(null);
  });

  async function load() {
    box.classList.add("stale");
    let data;
    try {
      data = await agent("/api/models");
    } catch (error) {
      if (view.alive()) put(clear(box), banner("critical", h("b", null, "The lead agent did not answer. "), error.message));
      return;
    } finally {
      box.classList.remove("stale");
    }
    if (!view.alive()) return;
    const shelf = data.shelf || [];
    const others = (data.models || []).filter((model) => !shelf.some((item) => item.id === model.id));
    put(clear(box),
      data.error ? banner("warning", data.error) : "",
      h(
        "section",
        { class: "card" },
        h("div", { class: "card-head" }, h("div", { class: "grow" }, h("h3", null, "Shelf"), h("div", { class: "sub" }, "Cached models this build can serve. Prepare one in the background, then swap to it."))),
        h(
          "div",
          { class: "card-body flush" },
          table(
            [
              { title: "Model", cell: (item) => h("div", null, h("span", { class: "mono", style: "font-weight:560" }, item.id), h("div", { class: "sub", style: "white-space:normal;max-width:70ch" }, [item.release, item.note].filter(Boolean).join(" · "))) },
              { title: "Size", num: true, cell: (item) => F.bytes(item.bytes) },
              { title: "Download", cell: (item) => (item.complete ? badge("good", "Complete") : badge("warning", "Partial")) },
              { title: "Weights ready on", cell: (item) => (item.requires_conversion === false ? h("span", { class: "muted" }, "No preparation needed") : h("div", { class: "row", style: "min-width:150px" }, h("div", { class: "grow" }, meterBarPlain((item.prepared_ranks || []).length, item.world_size || 1)), h("span", { class: "num muted nowrap" }, `${(item.prepared_ranks || []).length} of ${item.world_size || 1} nodes`))) },
              { title: "", cell: (item) => h("div", { class: "row", style: "justify-content:flex-end" }, shelfActions(item, load)) },
            ],
            shelf,
            { empty: emptyState("The shelf is empty", "No cached model on the lead is one this build serves. Search below to find and download one.") }
          )
        )
      ),
      others.length
        ? h(
            "section",
            { class: "card gap-top" },
            h("div", { class: "card-head" }, h("div", { class: "grow" }, h("h3", null, "Also in the cache"), h("div", { class: "sub" }, "Models on the lead's disk that are not on the shelf, and why. Select one for the details."))),
            h(
              "div",
              { class: "card-body flush" },
              table(
                [
                  { title: "Model", cell: (model) => h("div", null, h("span", { class: "mono" }, model.id), h("div", { class: "sub" }, [model.model_type, model.complete ? null : "partial download"].filter(Boolean).join(" · "))) },
                  { title: "Size", num: true, cell: (model) => F.bytes(model.bytes) },
                  { title: "On this cluster", cell: (model) => h("div", null, fitBadge(model.fit), h("div", { class: "sub", style: "white-space:normal;max-width:70ch" }, model.fit ? model.fit.summary : "")) },
                ],
                others,
                { onRow: (model) => drawer(model.id, fitDetail(model)) }
              )
            )
          )
        : "",
      h(
        "section",
        { class: "card gap-top" },
        h("div", { class: "card-head" }, h("div", { class: "grow" }, h("h3", null, "Find a model"), h("div", { class: "sub" }, "Each result is judged against this cluster before anything is downloaded."))),
        h("div", { class: "card-body stack" }, h("div", { class: "row" }, search, h("button", { class: "btn", onclick: (event) => runSearch(event.currentTarget) }, "Search")), results)
      )
    );
  }
  await load();
}

// ---- playground ----

async function pagePlayground(view) {
  view.title("Playground", "Talk to the model with your own token's limits. Calls here are recorded like any other.");
  let models = [];
  try {
    const listed = await api("/api/playground/models");
    models = (listed.data || []).map((model) => model.id);
  } catch (error) {
    put(view.body, banner("warning", h("b", null, "The model is not answering. "), error.message));
  }
  if (!view.alive()) return;
  const turns = []; // { role, content }
  let controller = null;
  const model = select(models.length ? models.map((id) => ({ value: id, label: id })) : [{ value: "", label: "No model is being served" }], models[0] || "", () => {}, "Model");
  const system = h("textarea", { class: "input", rows: 3, placeholder: "Optional. Sets the model's role for the whole conversation.", "aria-label": "System prompt" });
  const maxTokens = h("input", { class: "input num", type: "number", min: 1, value: 1024, "aria-label": "Most reply tokens" });
  const temperature = h("input", { class: "input num", type: "number", min: 0, max: 2, step: 0.1, value: 0.7, "aria-label": "Temperature" });
  const input = h("textarea", { class: "input", rows: 3, placeholder: "Write a message. Enter sends, Shift+Enter adds a line.", "aria-label": "Message" });
  const chat = h("div", { class: "chat" });
  const readout = h("div", { class: "muted", style: "font-size:13px;min-height:20px" });
  const send = h("button", { class: "btn primary" }, "Send");
  const stop = h("button", { class: "btn", hidden: true }, "Stop");
  const reset = h("button", { class: "btn ghost" }, "New conversation");

  const bubble = (role) => {
    const think = h("div", { class: "think", hidden: true });
    const text = h("div");
    const node = h("div", { class: "msg " + role }, h("div", { class: "role" }, role === "user" ? "You" : "Model"), think, text);
    put(chat, node);
    node.scrollIntoView({ block: "end" });
    return { think, text };
  };

  const run = async () => {
    const message = input.value.trim();
    if (!message || controller) return;
    input.value = "";
    turns.push({ role: "user", content: message });
    bubble("user").text.textContent = message;
    const out = bubble("assistant");
    const body = { model: model.value, messages: [...(system.value.trim() ? [{ role: "system", content: system.value.trim() }] : []), ...turns], stream: true, stream_options: { include_usage: true }, max_tokens: Number(maxTokens.value) || 1024, temperature: Number(temperature.value) };
    controller = new AbortController();
    send.hidden = true;
    stop.hidden = false;
    readout.textContent = "Waiting for the first token…";
    const started = performance.now();
    let first = null;
    let reply = "";
    let usage = null;
    try {
      const response = await fetch("/api/playground/chat", { method: "POST", headers: { "content-type": "application/json", "x-sparkflash-console": "1" }, body: JSON.stringify(body), signal: controller.signal, credentials: "same-origin" });
      if (!response.ok) {
        const text = await response.text();
        let detail = text;
        try {
          const parsed = JSON.parse(text);
          detail = parsed.error && parsed.error.message ? parsed.error.message : parsed.error || text;
        } catch (error) {
          detail = text;
        }
        throw new Error(typeof detail === "string" ? detail : JSON.stringify(detail));
      }
      const reader = response.body.getReader();
      const decoder = new TextDecoder();
      let pending = "";
      for (;;) {
        const { value, done } = await reader.read();
        if (done) break;
        pending += decoder.decode(value, { stream: true });
        let cut;
        while ((cut = pending.indexOf("\n")) >= 0) {
          const line = pending.slice(0, cut).trim();
          pending = pending.slice(cut + 1);
          if (!line.startsWith("data:")) continue;
          const data = line.slice(5).trim();
          if (data === "[DONE]") continue;
          let event;
          try {
            event = JSON.parse(data);
          } catch (error) {
            continue;
          }
          if (event.error) throw new Error(event.error.message || JSON.stringify(event.error));
          if (event.usage) usage = event.usage;
          const delta = event.choices && event.choices[0] ? event.choices[0].delta || {} : {};
          const thought = delta.reasoning_content || delta.reasoning;
          if (thought) {
            if (first === null) first = performance.now();
            out.think.hidden = false;
            out.think.textContent += thought;
          }
          if (delta.content) {
            if (first === null) first = performance.now();
            reply += delta.content;
            out.text.textContent = reply;
          }
        }
      }
      turns.push({ role: "assistant", content: reply });
    } catch (error) {
      if (error.name === "AbortError") {
        out.text.textContent = reply + " [stopped]";
        if (reply) turns.push({ role: "assistant", content: reply });
      } else {
        out.text.textContent = reply;
        put(chat, banner("critical", error.message));
        turns.pop();
      }
    } finally {
      const total = performance.now() - started;
      const parts = [];
      if (first !== null) parts.push("first token after " + F.ms(first - started));
      if (usage) {
        const cached = usage.prompt_tokens_details ? usage.prompt_tokens_details.cached_tokens || 0 : 0;
        parts.push(`${F.int(usage.prompt_tokens)} prompt tokens (${F.pct(share(cached, usage.prompt_tokens))} from cache)`);
        parts.push(`${F.int(usage.completion_tokens)} reply tokens`);
        if (first !== null && usage.completion_tokens > 1 && total > first - started) parts.push(F.rate((usage.completion_tokens - 1) / ((total - (first - started)) / 1000)) + " tok/s");
      }
      parts.push("took " + F.ms(total));
      readout.textContent = parts.join(" · ");
      controller = null;
      send.hidden = false;
      stop.hidden = true;
      input.focus();
    }
  };

  send.addEventListener("click", run);
  stop.addEventListener("click", () => controller && controller.abort());
  reset.addEventListener("click", () => {
    if (controller) controller.abort();
    turns.length = 0;
    clear(chat);
    readout.textContent = "";
    input.focus();
  });
  input.addEventListener("keydown", (event) => {
    if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
      event.preventDefault();
      run();
    }
  });
  S.leave = () => {
    if (controller) controller.abort();
    return null;
  };

  put(view.body,
    h(
      "div",
      { class: "grid", style: "grid-template-columns:minmax(0,1fr) 300px;align-items:start" },
      h("section", { class: "card" }, h("div", { class: "card-body stack" }, chat, h("div", { class: "faint", style: "font-size:12.5px" }, "The conversation lives in this page only. The console stores token counts and timings, never the text."), input, h("div", { class: "row wrap" }, send, stop, reset, h("span", { class: "grow" }), readout))),
      h(
        "section",
        { class: "card" },
        h(
          "div",
          { class: "card-body stack" },
          h("div", { class: "field" }, h("label", null, "Model"), model),
          h("div", { class: "field" }, h("label", null, "System prompt"), system),
          h("div", { class: "field" }, h("label", null, "Most reply tokens", help("Most reply tokens", "The reply stops once it reaches this many tokens, reasoning included.", "1,024 suits a chat turn. Raise it for long answers or models that reason at length before answering.")), maxTokens),
          h("div", { class: "field" }, h("label", null, "Temperature", help("Temperature", "How freely the model picks among likely next tokens. 0 always takes the most likely one; higher values vary more.", "0.7 for conversation; 0 when you want the same answer every time.")), temperature)
        )
      )
    )
  );
  input.focus();
}
