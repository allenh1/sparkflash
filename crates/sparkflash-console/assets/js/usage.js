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

// Overview, Requests and Cache: what was served, to whom, and how much of it was not recomputed.

// One color an entity, on every page. Orange and yellow are never drawn side by side.
const INK = {
  fresh: SERIES[0], // prompt tokens that were computed
  memory: SERIES[1], // prompt tokens held in a lane's memory
  pool: SERIES[2], // prompt tokens restored from the KV pool
  reply: SERIES[3], // tokens written
};

const TIPS = {
  cached: () => help("Cached prompt tokens", "Prompt tokens whose state was already on hand, so the model did not compute them again. A long conversation that grows by one turn re-sends everything before it; with a warm cache only the new turn costs prefill time.", "Higher is better. A low share with long, repeating prompts usually means callers change the start of the prompt (a timestamp in the system message, for example)."),
  memory: () => help("Held in lane memory", "Cached tokens that were still in the serving node's own memory, in the lane that served the earlier call. The fastest kind of hit: nothing is read back."),
  pool: () => help("Restored from the KV pool", "Cached tokens whose state was read back from the pool server, because no lane on the serving node still held it. Slower than lane memory, far faster than computing the tokens again."),
  ttft: () => help("Time to first token", "From the gateway receiving a call to the first token leaving it. It covers queueing, prefill of the uncached part of the prompt and the first decode step.", "The median (p50) is the usual wait; p95 is what the slowest one call in twenty sees."),
  decode: () => help("Decode speed", "Tokens written per second while a reply streams, averaged over calls, as the serving node measured it. With several calls running at once each one is slower while the total goes up."),
  errors: () => help("Failed calls", "Calls the serving side answered with a server error (500 and up) or that broke mid-stream. Refused calls (bad token, over a limit, a request the model cannot take) are counted apart."),
};

function freshOf(point) {
  return Math.max(0, (point.prompt_tokens || 0) - (point.cached_tokens || 0));
}

/** Whether calls in these totals said where their cached tokens came from. */
function splitKnown(totals) {
  return (totals.pool_reported || 0) > 0;
}

function liveStrip(live, consoleInfo) {
  const piece = (label, reading, configured, downKind = "critical") => {
    if (!configured) return badge("", label + ": not set up", false);
    if (!reading) return badge("", label + ": no reading yet");
    return reading.up ? badge("good", label + ": up") : h("span", { title: reading.error || "" }, badge(downKind, label + ": down"));
  };
  return h(
    "div",
    { class: "row wrap", style: "gap:8px;margin-bottom:14px" },
    piece("Serving", live.serve, true),
    piece("KV pool", live.pool, consoleInfo.pool, "warning"),
    isAdmin() ? piece("Lead agent", live.agent, consoleInfo.agent, "warning") : null,
    badge(live.in_flight > 0 ? "accent" : "", `${F.int(live.in_flight)} in flight`, live.in_flight > 0),
    live.records_lost > 0 ? h("span", { title: "The database could not take these call records, and they were dropped. Check the database." }, badge("critical", `${F.int(live.records_lost)} records lost`)) : null
  );
}

async function pageOverview(view) {
  view.title("Overview", isAdmin() ? "Everything served through the gateway" : "Calls made with your tokens");
  const box = h("div");
  put(view.tools, rangePicker(() => load()), h("button", { class: "btn icon", "aria-label": "Refresh", title: "Refresh", onclick: () => load() }, icon("refresh")));
  put(view.body, box);

  const load = async () => {
    box.classList.add("stale");
    let data;
    try {
      data = await api("/api/overview" + query({ range: S.range }));
    } finally {
      box.classList.remove("stale");
    }
    if (!view.alive()) return;
    const now = data.summary;
    const before = data.previous || {};
    const series = data.series || [];
    const column = (pick) => buckets(series, data.range).map((slot) => (slot.point ? pick(slot.point) : 0));
    const gaps = (pick) => buckets(series, data.range).map((slot) => (slot.point ? pick(slot.point) : null));
    const tokens = (totals) => (totals.prompt_tokens || 0) + (totals.completion_tokens || 0);
    const next = [];

    const open = (data.alerts || []).filter((alert) => !alert.resolved_ms).sort((a, b) => (a.severity === "critical" ? 0 : 1) - (b.severity === "critical" ? 0 : 1));
    for (const alert of open.slice(0, 2)) {
      next.push(banner(alert.severity === "critical" ? "critical" : "warning", h("b", null, alert.severity === "critical" ? "Critical: " : "Warning: "), alert.message, h("span", { class: "faint" }, " · since " + F.ago(alert.first_seen_ms))));
    }
    if (open.length > 2) next.push(h("div", { style: "margin:-6px 0 14px" }, h("a", { href: "#/alerts" }, `${open.length - 2} more ${open.length - 2 === 1 ? "alert" : "alerts"}`)));
    next.push(liveStrip(data.live, S.me.console));

    if (!now.requests && !(before.requests > 0)) {
      next.push(
        card(
          null,
          null,
          emptyState(
            "No calls in this period",
            "Calls made through the gateway with an API token appear here within seconds.",
            h("button", { class: "btn primary", onclick: () => go("tokens") }, "Create or copy a token")
          )
        )
      );
    }

    next.push(
      h(
        "div",
        { class: "grid kpis six" },
        kpi({ label: "Calls", value: F.compact(now.requests), delta: { now: now.requests, before: before.requests, upIsGood: true, neutral: true }, trend: column((p) => p.requests), foot: "in this period" }),
        kpi({ label: "Tokens", value: F.compact(tokens(now)), delta: { now: tokens(now), before: tokens(before), neutral: true }, trend: column(tokens), foot: `${F.compact(now.prompt_tokens)} in · ${F.compact(now.completion_tokens)} out` }),
        kpi({ label: "Prompt served from cache", tip: TIPS.cached(), value: F.pct(share(now.cached_tokens, now.prompt_tokens)), delta: { now: share(now.cached_tokens, now.prompt_tokens), before: share(before.cached_tokens, before.prompt_tokens), upIsGood: true }, trend: gaps((p) => share(p.cached_tokens, p.prompt_tokens)), foot: `${F.compact(now.cached_tokens)} tokens not recomputed` }),
        kpi({ label: "Time to first token", tip: TIPS.ttft(), value: F.ms(now.ttft_p50_ms), delta: { now: now.ttft_p50_ms, before: before.ttft_p50_ms, upIsGood: false }, trend: gaps((p) => p.ttft_p50_ms), foot: `median · p95 ${F.ms(now.ttft_p95_ms)}` }),
        kpi({ label: "Decode speed", tip: TIPS.decode(), value: F.rate(now.decode_tps_avg), unit: now.decode_tps_avg === null || now.decode_tps_avg === undefined ? "" : "tok/s", delta: { now: now.decode_tps_avg, before: before.decode_tps_avg, upIsGood: true }, trend: gaps((p) => p.decode_tps_avg), foot: "average per call" }),
        kpi({ label: "Failed calls", tip: TIPS.errors(), value: F.pct(share(now.errors, now.requests), 1), delta: { now: share(now.errors, now.requests), before: share(before.errors, before.requests), upIsGood: false }, trend: column((p) => p.errors), foot: `${F.int(now.errors)} failed · ${F.int(now.refused)} refused` })
      )
    );

    next.push(
      h(
        "div",
        { class: "grid two gap-top" },
        chartCard("Tokens", "Per interval. Cached prompt tokens cost no prefill time.", {
          kind: "columns",
          label: "Tokens over time",
          points: series,
          range: data.range,
          total: "Total",
          series: [
            { label: "Cached prompt", color: INK.memory, value: (p) => p.cached_tokens || 0 },
            { label: "Computed prompt", color: INK.fresh, value: freshOf },
            { label: "Reply", color: INK.reply, value: (p) => p.completion_tokens || 0 },
          ],
        }),
        chartCard("Calls", "Answered, refused (4xx) and failed (5xx) per interval.", {
          kind: "columns",
          label: "Calls over time",
          points: series,
          range: data.range,
          total: "Total",
          format: F.int,
          series: [
            { label: "Answered", color: SERIES[0], value: (p) => Math.max(0, (p.requests || 0) - (p.errors || 0) - (p.refused || 0)) },
            { label: "Refused", color: MUTED, value: (p) => p.refused || 0 },
            { label: "Failed", color: CRITICAL, value: (p) => p.errors || 0 },
          ],
        }),
        chartCard(
          "Time to first token",
          "Median and 95th percentile per interval.",
          {
            kind: "lines",
            label: "Time to first token over time",
            points: series,
            range: data.range,
            format: F.ms,
            series: [
              { label: "Median (p50)", color: SERIES[0], value: (p) => p.ttft_p50_ms },
              { label: "p95", color: SERIES[1], value: (p) => p.ttft_p95_ms },
            ],
          },
          TIPS.ttft()
        ),
        chartCard(
          "Decode speed",
          "Average tokens per second while replies stream.",
          {
            kind: "lines",
            label: "Decode speed over time",
            points: series,
            range: data.range,
            format: (value) => F.rate(value) + " tok/s",
            series: [{ label: "Decode speed", color: SERIES[0], value: (p) => p.decode_tps_avg }],
          },
          TIPS.decode()
        )
      )
    );

    const usageCell = (row) => h("div", null, F.compact(row.tokens !== undefined ? row.tokens : (row.prompt_tokens || 0) + (row.completion_tokens || 0)), h("div", { class: "sub" }, `${F.compact(row.prompt_tokens)} in · ${F.compact(row.completion_tokens)} out`));
    const cachedCell = (row) => F.pct(share(row.cached_tokens, row.prompt_tokens));
    const tables = [];
    tables.push(
      h(
        "section",
        { class: "card" },
        h("div", { class: "card-head" }, h("div", { class: "grow" }, h("h3", null, "Busiest tokens"), h("div", { class: "sub" }, "By tokens used in this period")), h("button", { class: "btn sm ghost", onclick: () => go("tokens") }, "All tokens")),
        h(
          "div",
          { class: "card-body flush" },
          table(
            [
              { title: "Token", cell: (row) => h("div", null, row.name, row.prefix ? h("div", { class: "sub" }, h("span", { class: "mono" }, row.prefix + "…"), isAdmin() && row.user_name ? " · " + row.user_name : "") : null) },
              { title: "Calls", num: true, cell: (row) => F.int(row.requests) },
              { title: "Tokens", num: true, cell: usageCell },
              { title: "Cached", num: true, cell: cachedCell },
            ],
            data.top_tokens || [],
            { empty: emptyState("No token was used", "Nothing was called in this period."), onRow: (row) => openRequestsFor({ token: row.id || "" }) }
          )
        )
      )
    );
    tables.push(
      h(
        "section",
        { class: "card" },
        h("div", { class: "card-head" }, h("div", { class: "grow" }, h("h3", null, "Models"), h("div", { class: "sub" }, "What was asked for"))),
        h(
          "div",
          { class: "card-body flush" },
          table(
            [
              { title: "Model", cell: (row) => h("span", { class: "mono" }, row.name || "(none named)") },
              { title: "Calls", num: true, cell: (row) => F.int(row.requests) },
              { title: "Tokens", num: true, cell: usageCell },
              { title: "Cached", num: true, cell: cachedCell },
            ],
            data.top_models || [],
            { empty: emptyState("No model was called", "Nothing was called in this period."), onRow: (row) => openRequestsFor({ model: row.id || "" }) }
          )
        )
      )
    );
    if (isAdmin() && data.top_users) {
      tables.push(
        h(
          "section",
          { class: "card" },
          h("div", { class: "card-head" }, h("div", { class: "grow" }, h("h3", null, "People"), h("div", { class: "sub" }, "By tokens used in this period")), h("button", { class: "btn sm ghost", onclick: () => go("users") }, "All users")),
          h(
            "div",
            { class: "card-body flush" },
            table(
              [
                { title: "User", cell: (row) => row.name || row.user_name || "(removed)" },
                { title: "Calls", num: true, cell: (row) => F.int(row.requests) },
                { title: "Tokens", num: true, cell: usageCell },
                { title: "Cached", num: true, cell: cachedCell },
              ],
              data.top_users,
              { empty: emptyState("Nobody called", "Nothing was called in this period."), onRow: (row) => openRequestsFor({ user: row.id }) }
            )
          )
        )
      );
    }
    next.push(h("div", { class: "grid " + (tables.length === 3 ? "three" : "two") + " gap-top" }, tables));
    put(clear(box), ...next);
  };

  await load();
  every(30, () => load().catch(() => {}));
}

// ---- requests ----

let requestFilter = {};

function openRequestsFor(filter) {
  requestFilter = filter;
  go("requests");
}

function promptSplit(row) {
  const cached = row.cached_tokens || 0;
  const pool = row.pool_hit_tokens;
  if (pool === null || pool === undefined) {
    return [
      { label: "Cached", value: cached, color: INK.memory },
      { label: "Computed", value: Math.max(0, (row.prompt_tokens || 0) - cached), color: INK.fresh },
    ];
  }
  // Cached parts first, as the charts stack them: the filled left of a bar is what was not computed.
  return [
    { label: "Restored from the pool", value: pool, color: INK.pool },
    { label: "Held in lane memory", value: row.memory_hit_tokens === null || row.memory_hit_tokens === undefined ? Math.max(0, cached - pool) : row.memory_hit_tokens, color: INK.memory },
    { label: "Computed", value: Math.max(0, (row.prompt_tokens || 0) - cached), color: INK.fresh },
  ];
}

function requestDetail(row) {
  const split = promptSplit(row);
  const drafts = (row.draft_accepted || 0) + (row.draft_rejected || 0);
  const item = (name, value) => (value === null || value === undefined || value === "" ? null : [h("dt", null, name), h("dd", null, value)]);
  return h(
    "div",
    { class: "stack", style: "gap:18px" },
    h("div", { class: "row wrap" }, statusBadge(row.status), row.stream ? badge("", "streamed", false) : badge("", "one reply", false), h("span", { class: "muted" }, F.stamp(row.ts_ms))),
    row.error ? banner(row.status >= 500 ? "critical" : "warning", row.error) : null,
    h(
      "div",
      null,
      h("div", { class: "label", style: "margin-bottom:8px" }, `Prompt: ${F.int(row.prompt_tokens)} tokens`),
      segmentedBar(split, F.int) || h("div", { class: "faint" }, "No prompt tokens were counted."),
      row.pool_hit_tokens === null || row.pool_hit_tokens === undefined ? h("div", { class: "faint", style: "font-size:12.5px;margin-top:6px" }, "The serving build did not say whether the cached part came from lane memory or from the pool.") : null
    ),
    h(
      "dl",
      { class: "kv" },
      item("Token", h("span", null, row.token_name || "(removed)", row.token_prefix ? h("span", { class: "faint mono" }, " " + row.token_prefix + "…") : null)),
      item("User", row.user_name),
      item("Came through", row.source === "playground" ? "the console's playground" : "the gateway"),
      item("Endpoint", h("code", null, row.endpoint)),
      item("Model", h("code", null, row.model || "(none named)")),
      item("Reply tokens", F.int(row.completion_tokens)),
      item("Reasoning tokens", row.reasoning_tokens ? F.int(row.reasoning_tokens) : null),
      item("Image tokens", row.image_tokens ? F.int(row.image_tokens) : null),
      item("Time to first token", row.ttft_ms === null ? null : F.ms(row.ttft_ms)),
      item("Total time", F.ms(row.total_ms)),
      item("Decode speed", row.decode_tps === null || row.decode_tps === undefined ? null : F.rate(row.decode_tps) + " tok/s"),
      item("Prefill speed", row.prefill_tps === null || row.prefill_tps === undefined ? null : F.compact(row.prefill_tps) + " tok/s"),
      item("Draft tokens kept", drafts ? `${F.int(row.draft_accepted)} of ${F.int(drafts)} (${F.pct(share(row.draft_accepted, drafts))})` : null),
      item("Request size", F.bytes(row.request_bytes)),
      item("Reply size", F.bytes(row.response_bytes)),
      item("Caller address", row.client_ip ? h("code", null, row.client_ip) : null),
      item("Record", "#" + row.id)
    ),
    h("div", { class: "faint", style: "font-size:12.5px" }, "The console records counts and timings only. Prompts and replies are never stored.")
  );
}

async function pageRequests(view) {
  view.title("Requests", "Every call the gateway took, newest first");
  const filter = { status: "", model: "", token: "", user: "", ...requestFilter };
  requestFilter = {};
  let rows = [];
  let models = [];
  let more = false;
  const filters = h("div", { class: "filters" });
  const box = h("section", { class: "card" });
  put(view.body, filters, box);

  const params = (extra = {}) => query({ range: S.range, status: filter.status, model: filter.model, token: filter.token, user: filter.user, ...extra });

  const drawFilters = () => {
    put(clear(filters),
      rangePicker(() => load(true)),
      select(
        [
          { value: "", label: "Any outcome" },
          { value: "ok", label: "Answered" },
          { value: "refused", label: "Refused (4xx)" },
          { value: "error", label: "Failed (5xx)" },
        ],
        filter.status,
        (value) => {
          filter.status = value;
          load(true);
        },
        "Outcome"
      ),
      select([{ value: "", label: "Any model" }, ...models.map((model) => ({ value: model, label: model }))], filter.model, (value) => {
        filter.model = value;
        load(true);
      }, "Model"),
      filter.token ? h("span", { class: "chip" }, "One token", h("button", { "aria-label": "Clear the token filter", onclick: () => { filter.token = ""; load(true); } }, "×")) : null,
      filter.user ? h("span", { class: "chip" }, "One user", h("button", { "aria-label": "Clear the user filter", onclick: () => { filter.user = ""; load(true); } }, "×")) : null,
      h("span", { class: "grow" }),
      h("a", { class: "btn", href: "/api/requests.csv" + params({ limit: 10000 }), download: "requests.csv" }, icon("download"), "Export CSV")
    );
  };

  const draw = () => {
    put(clear(box),
      h(
        "div",
        { class: "card-body flush" },
        table(
          [
            { title: "Time", cell: (row) => h("span", { class: "nowrap", title: new Date(row.ts_ms).toISOString() }, F.stamp(row.ts_ms)) },
            { title: "Token", class: "nowrap", cell: (row) => h("div", null, row.token_name || h("span", { class: "faint" }, "(none)"), isAdmin() && row.user_name ? h("div", { class: "sub" }, row.user_name) : null) },
            { title: "Model", class: "nowrap", wide: true, cell: (row) => h("span", { title: row.model || "" }, shortModel(row.model) || "–") },
            { title: "Outcome", cell: (row) => statusBadge(row.status) },
            { title: "Prompt", num: true, cell: (row) => F.int(row.prompt_tokens) },
            { title: "From cache", cell: (row) => h("div", { class: "row", style: "gap:8px" }, thinSplit(promptSplit(row)), h("span", { class: "num muted" }, F.pct(share(row.cached_tokens, row.prompt_tokens)))), width: "150px" },
            { title: "Reply", num: true, cell: (row) => F.int(row.completion_tokens) },
            { title: "First token", num: true, cell: (row) => F.ms(row.ttft_ms) },
            { title: "Total", num: true, wide: true, cell: (row) => F.ms(row.total_ms) },
            { title: "tok/s", num: true, wide: true, cell: (row) => F.rate(row.decode_tps) },
          ],
          rows,
          {
            empty: emptyState("No calls match", "Nothing was recorded for this period and these filters."),
            onRow: (row) => drawer(`${row.model || "Call"} · ${F.time(row.ts_ms)}`, requestDetail(row)),
          }
        )
      ),
      more ? h("div", { style: "padding:12px;text-align:center;border-top:1px solid var(--border)" }, h("button", { class: "btn", onclick: (event) => act(event.currentTarget, () => load(false)) }, "Load older calls")) : null
    );
  };

  const load = async (reset = true) => {
    box.classList.add("stale");
    try {
      const before = !reset && rows.length ? rows[rows.length - 1].id : null;
      const data = await api("/api/requests" + params({ before, limit: 100 }));
      if (!view.alive()) return;
      rows = reset ? data.rows : rows.concat(data.rows);
      models = data.models || models;
      more = data.rows.length >= (data.limit || 100);
      drawFilters();
      draw();
    } finally {
      box.classList.remove("stale");
    }
  };
  drawFilters();
  await load(true);
}

// ---- cache ----

/** Per-interval reads of the pool from its running counters. A counter that went back is a restart. */
function poolIntervals(series) {
  const out = [];
  for (let i = 1; i < series.length; i += 1) {
    const a = series[i - 1].v || {};
    const b = series[i].v || {};
    const gets = (b.gets || 0) - (a.gets || 0);
    const hits = (b.get_hits || 0) - (a.get_hits || 0);
    const ram = (b.ram_hits || 0) - (a.ram_hits || 0);
    if (gets < 0 || hits < 0 || ram < 0) continue;
    out.push({ t: series[i].t, ram, drive: Math.max(0, hits - ram), miss: Math.max(0, gets - hits), used: b.used_bytes, ram_used: b.ram_used_bytes });
  }
  return out;
}

async function pageCache(view) {
  view.title("Cache", "How much of each prompt was not computed again, and where it came from");
  const box = h("div");
  put(view.tools, rangePicker(() => load()), h("button", { class: "btn icon", "aria-label": "Refresh", title: "Refresh", onclick: () => load() }, icon("refresh")));
  put(view.body, box);

  const load = async () => {
    box.classList.add("stale");
    let usage;
    let pool;
    try {
      [usage, pool] = await Promise.all([api("/api/overview" + query({ range: S.range })), api("/api/pool" + query({ range: S.range }))]);
    } finally {
      box.classList.remove("stale");
    }
    if (!view.alive()) return;
    const now = usage.summary;
    const before = usage.previous || {};
    const known = splitKnown(now);
    const fresh = freshOf(now);
    const next = [];

    if (now.requests > 0 && !known) {
      next.push(
        banner(
          "info",
          h("b", null, "Lane memory and pool hits are counted together for now. "),
          "The serving build running does not say, call by call, whether cached tokens were still in a lane or were read back from the pool. A build with the per-call pool count fills in the split here; the pool server's own counters below are exact either way."
        )
      );
    }

    next.push(
      h(
        "div",
        { class: "grid kpis" },
        kpi({ label: "Prompt served from cache", tip: TIPS.cached(), value: F.pct(share(now.cached_tokens, now.prompt_tokens)), delta: { now: share(now.cached_tokens, now.prompt_tokens), before: share(before.cached_tokens, before.prompt_tokens), upIsGood: true }, foot: `of ${F.compact(now.prompt_tokens)} prompt tokens` }),
        kpi({ label: "Tokens not recomputed", value: F.compact(now.cached_tokens), delta: { now: now.cached_tokens, before: before.cached_tokens, upIsGood: true }, foot: "cached prompt tokens" }),
        kpi({ label: "Held in lane memory", tip: TIPS.memory(), value: known ? F.compact(now.memory_hit_tokens) : "–", foot: known ? F.pct(share(now.memory_hit_tokens, now.prompt_tokens)) + " of the prompt" : "not reported by this build" }),
        kpi({ label: "Restored from the pool", tip: TIPS.pool(), value: known ? F.compact(now.pool_hit_tokens) : "–", foot: known ? F.pct(share(now.pool_hit_tokens, now.prompt_tokens)) + " of the prompt" : "not reported by this build" })
      )
    );

    const parts = known
      ? [
          { label: "Restored from the pool", value: now.pool_hit_tokens || 0, color: INK.pool },
          { label: "Held in lane memory", value: now.memory_hit_tokens || 0, color: INK.memory },
          { label: "Computed", value: fresh, color: INK.fresh },
        ]
      : [
          { label: "Cached (lane memory or pool)", value: now.cached_tokens || 0, color: INK.memory },
          { label: "Computed", value: fresh, color: INK.fresh },
        ];
    const seriesSplit = known
      ? [
          // Lane memory sits between the pool and the computed part, in the palette's own order.
          { label: "Restored from the pool", color: INK.pool, value: (p) => p.pool_hit_tokens || 0 },
          { label: "Held in lane memory", color: INK.memory, value: (p) => p.memory_hit_tokens || 0 },
          { label: "Computed", color: INK.fresh, value: freshOf },
        ]
      : [
          { label: "Cached (lane memory or pool)", color: INK.memory, value: (p) => p.cached_tokens || 0 },
          { label: "Computed", color: INK.fresh, value: freshOf },
        ];
    next.push(
      h(
        "div",
        { class: "grid two gap-top" },
        card("Where prompt tokens came from", "All calls in this period", segmentedBar(parts, F.compact) || emptyState("No prompt tokens", "Nothing was called in this period.")),
        chartCard("Prompt tokens by source", "Per interval", { kind: "columns", label: "Prompt tokens by source over time", points: usage.series || [], range: usage.range, total: "Prompt tokens", series: seriesSplit })
      )
    );

    // The pool server itself.
    const latest = pool.latest;
    if (!pool.configured) {
      next.push(h("div", { class: "gap-top" }, card("KV pool server", null, emptyState("The pool is not set up here", "Give the console the pool's address under Settings to see its fill, its reads and how many came from memory or from its drive.", isAdmin() ? h("button", { class: "btn", onclick: () => go("settings/console") }, "Open settings") : null))));
    } else if (!(latest && latest.up) && !(pool.series || []).length) {
      next.push(h("div", { class: "gap-top" }, card("KV pool server", null, banner("warning", h("b", null, "The pool cannot be read. "), latest && latest.error ? latest.error : "No reading yet; the first one arrives within a minute."))));
    } else {
      // A pool that stopped answering still has a history: show the last reading and say how old it is.
      const up = Boolean(latest && latest.up);
      const last = (pool.series || [])[(pool.series || []).length - 1];
      const stat = up ? latest.stat : last.v;
      const readAt = up ? latest.t : last.at || last.t;
      if (!up) next.push(h("div", { class: "gap-top" }, banner("warning", h("b", null, "The pool cannot be read. "), latest && latest.error ? latest.error + ". " : "", "The figures below are its last reading, from " + F.ago(readAt) + ".")));
      const driveHits = Math.max(0, (stat.get_hits || 0) - (stat.ram_hits || 0));
      const misses = Math.max(0, (stat.gets || 0) - (stat.get_hits || 0));
      const figure = (label, value, tip) => h("div", null, h("div", { class: "muted row", style: "font-size:12.5px;gap:6px" }, label, tip || null), h("div", { style: "font-size:18px;font-weight:620" }, value));
      const intervals = poolIntervals(pool.series || []);
      next.push(
        h(
          "div",
          { class: "grid two gap-top" },
          card(
            "KV pool server",
            (up ? "Read " : "Last read ") + F.ago(readAt),
            h(
              "div",
              { class: "stack", style: "gap:16px" },
              h(
                "div",
                null,
                h("div", { class: "meter-row" }, h("span", { class: "row", style: "gap:6px" }, "Memory tier", help("Memory tier", "The pool keeps its most recently used pages in memory, so reading them back needs no drive access. When the tier is full the oldest pages move down to the drive.", "A full memory tier is normal. Raise its size on the pool server only if drive hits dominate and the server has memory to spare.")), meterBarPlain(stat.ram_used_bytes, stat.ram_capacity_bytes), h("span", { class: "num muted" }, `${F.bytes(stat.ram_used_bytes)} of ${F.bytes(stat.ram_capacity_bytes)}`)),
                h("div", { class: "meter-row" }, h("span", { class: "row", style: "gap:6px" }, "Drive", help("Drive budget", "Everything the pool holds counts against its drive budget. When the budget is reached the pool evicts its oldest pages; conversations that come back after that are computed again.", "Sustained evictions with a falling hit rate mean the budget is too small for the traffic.")), meterBar(stat.used_bytes, stat.capacity_bytes), h("span", { class: "num muted" }, `${F.bytes(stat.used_bytes)} of ${F.bytes(stat.capacity_bytes)}`))
              ),
              h(
                "div",
                { class: "grid", style: "grid-template-columns:repeat(auto-fit,minmax(130px,1fr));gap:14px" },
                figure("Pages held", F.compact(stat.pool_pages)),
                figure("Reads answered", F.pct(share(stat.get_hits, stat.gets)), help("Reads answered", "Of the pages the serving node asked the pool for, the share the pool still had. A miss means the page was evicted or never stored, and its tokens are computed again.")),
                figure("Writes", F.compact(stat.puts)),
                figure("Already held", F.compact(stat.put_dedups), help("Already held", "Writes of a page the pool already had, stored once. Shared prefixes (the same system prompt across conversations) land here.")),
                figure("Moved to drive", F.compact(stat.demotions)),
                figure("Evicted", F.compact(stat.evictions)),
                stat.put_refusals ? figure("Writes refused", F.compact(stat.put_refusals)) : null,
                stat.digest_mismatches ? h("div", { title: "A page read back did not match its checksum and was not used." }, figure("Checksum failures", F.int(stat.digest_mismatches)), badge("critical", "check the drive")) : null
              )
            )
          ),
          card(
            "Pool reads since it started",
            `${F.compact(stat.gets)} pages asked for`,
            segmentedBar(
              [
                { label: "From the pool's memory", value: stat.ram_hits || 0, color: SERIES[0] },
                { label: "From the pool's drive", value: driveHits, color: SERIES[1] },
                { label: "Not held (computed again)", value: misses, color: MUTED, darkInk: true },
              ],
              F.compact
            ) || emptyState("No reads yet", "The serving node has not asked the pool for a page since the pool started.")
          )
        )
      );
      next.push(
        h(
          "div",
          { class: "grid two gap-top" },
          chartCard("Pool reads", "Pages per interval, by where the pool found them", {
            kind: "columns",
            label: "Pool reads over time",
            points: intervals,
            range: pool.range,
            total: "Pages asked for",
            empty: "The pool's counters need two readings in this period before a chart can be drawn.",
            series: [
              { label: "From memory", color: SERIES[0], value: (p) => p.ram },
              { label: "From the drive", color: SERIES[1], value: (p) => p.drive },
              { label: "Not held", color: MUTED, value: (p) => p.miss },
            ],
          }),
          chartCard("Pool fill", "Bytes held against the drive budget", {
            kind: "lines",
            label: "Pool fill over time",
            points: (pool.series || []).map((sample) => ({ t: sample.t, used: (sample.v || {}).used_bytes })),
            range: pool.range,
            format: F.bytes,
            binary: true,
            ceiling: stat.capacity_bytes || 0,
            series: [{ label: "Held", color: SERIES[0], value: (p) => p.used }],
          })
        )
      );
    }
    put(clear(box), ...next);
  };

  await load();
  every(30, () => load().catch(() => {}));
}

/** A meter that never turns to a warning color: a full memory tier is the normal state. */
function meterBarPlain(value, max) {
  const part = max > 0 ? Math.min(1, value / max) : 0;
  return h("div", { class: "meter", role: "meter", "aria-valuemin": 0, "aria-valuemax": max, "aria-valuenow": value }, h("i", { style: "width:" + (part * 100).toFixed(1) + "%" }));
}
