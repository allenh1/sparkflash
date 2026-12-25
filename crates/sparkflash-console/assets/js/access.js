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

// Sign-in, API tokens, users, alerts and the audit log.

function renderLogin(message) {
  stopRefresh();
  closeDrawer();
  closeModal();
  const input = h("input", { class: "input mono", type: "password", autocomplete: "off", spellcheck: false, placeholder: "sf_…", "aria-label": "API token", id: "login-token" });
  const note = h("div", { role: "alert", style: "color:var(--critical-text);font-size:13px;min-height:19px" }, message || "");
  const button = h("button", { class: "btn primary", type: "submit", style: "width:100%" }, "Sign in");
  const form = h(
    "form",
    { class: "stack" },
    h("div", { class: "field" }, h("label", { for: "login-token" }, "API token", help("Signing in", "The console has no passwords. You sign in with one of your API tokens whose scope is “full”; a token of scope “inference” can call the model and nothing else.", "Keep one full-scope token for yourself and hand out inference-only tokens to programs.")), input),
    note,
    button
  );
  form.addEventListener("submit", async (event) => {
    event.preventDefault();
    const token = input.value.trim();
    if (!token) {
      note.textContent = "Paste a token first.";
      return;
    }
    button.disabled = true;
    note.textContent = "";
    try {
      S.me = await api("/api/login", { method: "POST", body: { token }, quiet401: true });
      input.value = "";
      boot();
    } catch (error) {
      note.textContent = error.message;
    } finally {
      button.disabled = false;
    }
  });
  clear(document.getElementById("app")).append(
    h(
      "main",
      { class: "login" },
      h(
        "div",
        { class: "card login-card" },
        h("div", { class: "brand-mark" }, s("svg", { viewBox: "0 0 24 24" }, s("path", { d: ICONS.bolt }))),
        h("h1", null, "SparkFlash Console"),
        h("p", { class: "muted", style: "margin-bottom:18px" }, "Sign in with an API token of scope “full”."),
        form,
        h("p", { class: "faint", style: "font-size:12.5px;margin-top:16px" }, "First time here? The console wrote the first administrator's token to its bootstrap token file when it first started. Lost every full-scope token? Run the console's ", h("code", null, "recover"), " command on its server.")
      )
    )
  );
  input.focus();
}

// ---- tokens ----

function gatewayBase() {
  const bind = (S.me.console.gateway_bind || "").trim();
  const port = bind.includes(":") ? bind.slice(bind.lastIndexOf(":") + 1) : "";
  return `${location.protocol}//${location.hostname}${port ? ":" + port : ""}/v1`;
}

function tokenState(token) {
  if (token.revoked_ms) return { kind: "", text: "Revoked", live: false };
  if (token.expires_ms && token.expires_ms <= Date.now()) return { kind: "warning", text: "Expired", live: false };
  if (token.expires_ms && token.expires_ms - Date.now() < 7 * 86400 * 1000) return { kind: "warning", text: "Expires " + F.until(token.expires_ms), live: true };
  return { kind: "good", text: "Active", live: true };
}

const TOKEN_HELP = {
  scope: () => help("Scope", "What the token may do. “Inference” calls the model through the gateway and nothing else. “Full” also signs in to this console with its owner's role.", "Give programs and other people inference tokens. Keep full tokens few, and never put one in a script."),
  expiry: () => help("Expiry", "After this moment the gateway refuses the token. An expired token stays listed, with its history.", "Set an expiry on anything handed to another person or a temporary job. A token for a long-running service can stay without one if you rotate it when people leave."),
  rpm: () => help("Calls a minute", "The most calls this token may start in any one minute. A call past the limit is refused with status 429 and a Retry-After header.", "Leave empty for people you trust. Set it for shared or automated tokens so one runaway loop cannot fill every lane."),
  daily: () => help("Tokens a day", "The most prompt and reply tokens this token may use in a calendar day (UTC). Once reached, calls are refused until the day turns.", "Leave empty unless you are sharing capacity between people and want a fair split."),
  monthly: () => help("Tokens a month", "The most prompt and reply tokens this token may use in a calendar month (UTC).", "Leave empty unless you account for usage monthly."),
  models: () => help("Allowed models", "Model names this token may ask for. Empty means any model the cluster serves.", "Leave empty. Restrict it only when a token is meant for one model and you want a typo refused instead of served."),
};

function tokenForm({ token, users, onDone }) {
  const editing = Boolean(token);
  const admin = isAdmin();
  const fields = {
    name: h("input", { class: "input", id: "tk-name", type: "text", maxLength: 80, value: editing ? token.name : "", placeholder: "laptop, ci, notebook…" }),
    note: h("input", { class: "input", id: "tk-note", type: "text", maxLength: 300, value: editing ? token.note || "" : "", placeholder: "What it is for" }),
    owner: admin && !editing ? select((users || []).filter((user) => !user.disabled).map((user) => ({ value: user.id, label: user.name })), S.me.user.id, () => {}, "Owner") : null,
    scope: !editing
      ? select(
          [
            { value: "inference", label: "Inference: call the model only" },
            { value: "full", label: "Full: also sign in to this console" },
          ],
          "inference",
          () => {},
          "Scope"
        )
      : null,
    expiry: select(
      [
        ...(editing ? [{ value: "keep", label: token.expires_ms ? "Keep (" + F.day(token.expires_ms) + ")" : "Keep (never expires)" }] : []),
        { value: "0", label: "Never" },
        { value: "7", label: "In 7 days" },
        { value: "30", label: "In 30 days" },
        { value: "90", label: "In 90 days" },
        { value: "365", label: "In a year" },
      ],
      editing ? "keep" : "0",
      () => {},
      "Expiry"
    ),
    rpm: h("input", { class: "input num", id: "tk-rpm", type: "number", min: 1, placeholder: "no limit", value: editing && token.rpm_limit ? token.rpm_limit : "" }),
    daily: h("input", { class: "input num", id: "tk-daily", type: "number", min: 1, placeholder: "no limit", value: editing && token.daily_token_limit ? token.daily_token_limit : "" }),
    monthly: h("input", { class: "input num", id: "tk-monthly", type: "number", min: 1, placeholder: "no limit", value: editing && token.monthly_token_limit ? token.monthly_token_limit : "" }),
    models: h("input", { class: "input mono", id: "tk-models", type: "text", placeholder: "any model", spellcheck: false, value: editing ? (token.allowed_models || []).join(", ") : "" }),
  };
  const number = (input) => (input.value.trim() === "" ? null : Number(input.value));
  modal(editing ? "Edit token" : "New API token", (close) => ({
    body: h(
      "div",
      { class: "form-grid" },
      h("div", { class: "field wide" }, h("label", { for: "tk-name" }, "Name"), fields.name, h("div", { class: "hint" }, "Shown in usage tables. Name it for where it will live.")),
      fields.owner ? h("div", { class: "field" }, h("label", null, "Owner"), fields.owner) : null,
      fields.scope ? h("div", { class: "field" }, h("label", null, "Scope", TOKEN_HELP.scope()), fields.scope) : null,
      h("div", { class: "field" }, h("label", null, "Expires", TOKEN_HELP.expiry()), fields.expiry),
      h("div", { class: "field" + (fields.owner || fields.scope ? "" : " wide") }, h("label", { for: "tk-note" }, "Note"), fields.note),
      admin
        ? [
            h("div", { class: "wide muted", style: "font-size:12.5px;font-weight:600;letter-spacing:.04em;text-transform:uppercase;margin-top:4px" }, "Limits (optional)"),
            h("div", { class: "field" }, h("label", { for: "tk-rpm" }, "Calls a minute", TOKEN_HELP.rpm()), fields.rpm),
            h("div", { class: "field" }, h("label", { for: "tk-daily" }, "Tokens a day", TOKEN_HELP.daily()), fields.daily),
            h("div", { class: "field" }, h("label", { for: "tk-monthly" }, "Tokens a month", TOKEN_HELP.monthly()), fields.monthly),
            h("div", { class: "field" }, h("label", { for: "tk-models" }, "Allowed models", TOKEN_HELP.models()), fields.models, h("div", { class: "hint" }, "Comma separated.")),
          ]
        : null
    ),
    foot: [
      h("button", { class: "btn", onclick: close }, "Cancel"),
      h(
        "button",
        {
          class: "btn primary",
          onclick: (event) =>
            act(event.currentTarget, async () => {
              const body = {
                name: fields.name.value.trim(),
                note: fields.note.value.trim(),
                rpm_limit: number(fields.rpm),
                daily_token_limit: number(fields.daily),
                monthly_token_limit: number(fields.monthly),
                allowed_models: fields.models.value.split(",").map((model) => model.trim()).filter(Boolean),
              };
              if (!body.name) throw new Error("Give the token a name.");
              const days = fields.expiry.value;
              if (editing) {
                body.expires_ms = days === "keep" ? token.expires_ms : days === "0" ? null : Date.now() + Number(days) * 86400 * 1000;
                await api("/api/tokens/" + token.id, { method: "PATCH", body });
                close();
                toast("Token saved.");
                onDone();
              } else {
                body.expires_days = Number(days);
                body.scope = fields.scope.value;
                if (fields.owner) body.user_id = Number(fields.owner.value);
                const reply = await api("/api/tokens", { method: "POST", body });
                close();
                showSecret(reply.token, reply.secret, "Token created");
                onDone();
              }
            }),
        },
        editing ? "Save" : "Create token"
      ),
    ],
  }));
}

/** The one time a token's secret is on screen. */
function showSecret(token, secret, title) {
  const base = gatewayBase();
  const exampleFor = (model) => `curl ${base}/chat/completions \\\n  -H "Authorization: Bearer ${secret}" \\\n  -H "Content-Type: application/json" \\\n  -d '{"model": "${model}", "messages": [{"role": "user", "content": "Hello"}]}'`;
  let example = exampleFor("MODEL");
  const shown = h("pre", { class: "log" }, example);
  // The command names the model being served, once the serving node has said which that is.
  api("/api/playground/models")
    .then((reply) => {
      const served = reply && reply.data && reply.data[0] && reply.data[0].id;
      if (!served) return;
      example = exampleFor(served);
      shown.textContent = example;
    })
    .catch(() => {});
  modal(
    title,
    (close) => ({
      body: h(
        "div",
        { class: "stack" },
        banner("warning", h("b", null, "Copy it now. "), "This is the only time the token is shown. The console keeps a fingerprint of it, not the token."),
        h("div", { class: "field" }, h("div", { class: "label" }, token.name), h("div", { class: "secret-box" }, secret), h("div", { class: "row" }, copyButton(secret, "Copy token"))),
        token.scope === "inference"
          ? h("div", { class: "field" }, h("div", { class: "label" }, "Try it"), shown, h("div", { class: "row" }, copyButton(() => example, "Copy command"), h("span", { class: "hint muted" }, "Any OpenAI-compatible client works: set its base URL to ", h("code", null, base), ".")))
          : h("div", { class: "hint muted" }, "This token signs in to the console. Do not put it in scripts.")
      ),
      foot: [h("button", { class: "btn primary", onclick: close }, "I have copied it")],
    }),
    { sticky: true }
  );
}

function usageCell(used, limit) {
  if (!limit) return h("span", { class: "num" }, F.compact(used));
  return h("div", { style: "min-width:96px" }, h("div", { class: "num nowrap", style: "font-size:12.5px;margin-bottom:3px" }, `${F.compact(used)} of ${F.compact(limit)}`), meterBar(used, limit));
}

async function tokenTelemetry(token, actions) {
  const body = drawer(token.name, emptyState("Loading", "Reading this token's usage."));
  const fill = async () => {
    const data = await api("/api/overview" + query({ range: S.range, token: token.id }));
    const now = data.summary;
    const state = tokenState(token);
    const item = (name, value) => [h("dt", null, name), h("dd", null, value)];
    put(clear(body),
      h(
        "div",
        { class: "stack", style: "gap:16px" },
        h("div", { class: "row wrap" }, badge(state.kind, state.text), badge(token.scope === "full" ? "accent" : "", token.scope === "full" ? "Full" : "Inference", false), h("span", { class: "mono faint" }, token.prefix + "…")),
        actions ? actions(token) : null,
        h("div", { class: "row" }, rangePicker(() => fill().catch(fail))),
        h(
          "div",
          { class: "grid", style: "grid-template-columns:repeat(2,minmax(0,1fr))" },
          kpi({ label: "Calls", value: F.compact(now.requests), foot: `${F.int(now.errors)} failed · ${F.int(now.refused)} refused` }),
          kpi({ label: "Tokens", value: F.compact((now.prompt_tokens || 0) + (now.completion_tokens || 0)), foot: `${F.compact(now.prompt_tokens)} in · ${F.compact(now.completion_tokens)} out` }),
          kpi({ label: "Prompt from cache", value: F.pct(share(now.cached_tokens, now.prompt_tokens)), foot: `${F.compact(now.cached_tokens)} tokens` }),
          kpi({ label: "First token (median)", value: F.ms(now.ttft_p50_ms), foot: `p95 ${F.ms(now.ttft_p95_ms)}` })
        ),
        chartCard("Tokens", "Per interval", {
          kind: "columns",
          label: "This token's usage over time",
          points: data.series || [],
          range: data.range,
          total: "Total",
          height: 180,
          series: [
            { label: "Cached prompt", color: INK.memory, value: (p) => p.cached_tokens || 0 },
            { label: "Computed prompt", color: INK.fresh, value: freshOf },
            { label: "Reply", color: INK.reply, value: (p) => p.completion_tokens || 0 },
          ],
        }),
        h(
          "dl",
          { class: "kv" },
          item("Owner", token.user_name || "–"),
          item("Created", F.day(token.created_ms)),
          item("Expires", token.expires_ms ? F.stamp(token.expires_ms) : "Never"),
          item("Last used", token.last_used_ms ? `${F.ago(token.last_used_ms)}${token.last_used_ip ? " from " + token.last_used_ip : ""}` : "Never"),
          item("Calls a minute", token.rpm_limit ? F.int(token.rpm_limit) : "No limit"),
          item("Used today", token.daily_token_limit ? `${F.compact(token.used_today)} of ${F.compact(token.daily_token_limit)}` : F.compact(token.used_today)),
          item("Used this month", token.monthly_token_limit ? `${F.compact(token.used_month)} of ${F.compact(token.monthly_token_limit)}` : F.compact(token.used_month)),
          item("Allowed models", (token.allowed_models || []).length ? token.allowed_models.join(", ") : "Any"),
          item("All time", `${F.compact(token.requests_total)} calls · ${F.compact(token.tokens_total)} tokens`),
          token.note ? item("Note", token.note) : null
        ),
        h("div", null, h("button", { class: "btn", onclick: () => { closeDrawer(); openRequestsFor({ token: token.id }); } }, "See its calls"))
      )
    );
  };
  await fill();
}

async function pageTokens(view) {
  const admin = isAdmin();
  const mayCreate = admin || S.me.console.members_manage_tokens;
  view.title("API tokens", admin ? "Who may call the model, and how much each token has used" : "Your tokens and what each has used");
  let scope = admin ? "all" : "mine";
  let showDead = false;
  let users = [];
  const box = h("div");
  const createButton = h("button", { class: "btn primary", onclick: () => tokenForm({ users, onDone: load }) }, icon("plus"), "New token");
  if (mayCreate) put(view.tools, createButton);
  put(view.body, box);

  const actions = (token) => {
    const state = tokenState(token);
    const own = token.user_id === S.me.user.id;
    if (!(admin || (own && S.me.console.members_manage_tokens))) return null;
    if (token.revoked_ms) return null;
    return h(
      "div",
      { class: "row wrap", style: "gap:8px" },
      h("button", { class: "btn sm", onclick: () => { closeDrawer(); tokenForm({ token, users, onDone: load }); } }, "Edit"),
      state.live
        ? h(
            "button",
            {
              class: "btn sm",
              title: "Replace the secret. The old one stops working at once.",
              onclick: async (event) => {
                const current = token.id === S.me.token.id;
                const yes = await confirmAction({
                  title: "Rotate this token?",
                  message: `“${token.name}” gets a new secret and the old one stops working at once. Anything still using the old secret is refused until it is given the new one.` + (current ? " You are signed in with this token, so you will be signed out." : ""),
                  confirm: "Rotate",
                });
                if (!yes) return;
                act(event.target, async () => {
                  const reply = await api(`/api/tokens/${token.id}/rotate`, { method: "POST" });
                  closeDrawer();
                  showSecret(reply.token, reply.secret, "Token rotated");
                  if (!reply.signed_out) load();
                });
              },
            },
            "Rotate"
          )
        : null,
      h(
        "button",
        {
          class: "btn sm danger",
          onclick: async (event) => {
            const current = token.id === S.me.token.id;
            const yes = await confirmAction({
              title: "Revoke this token?",
              message: `“${token.name}” stops working at once and cannot be brought back. Its usage history is kept.` + (current ? " You are signed in with this token, so you will be signed out." : ""),
              confirm: "Revoke",
              danger: true,
            });
            if (!yes) return;
            act(event.target, async () => {
              const reply = await api(`/api/tokens/${token.id}/revoke`, { method: "POST" });
              closeDrawer();
              toast("Token revoked.");
              if (reply.signed_out) {
                S.me = null;
                renderLogin("The token you signed in with was revoked.");
              } else load();
            });
          },
        },
        "Revoke"
      )
    );
  };

  const draw = (tokens) => {
    const mine = tokens.filter((token) => token.user_id === S.me.user.id);
    const pool = scope === "mine" ? mine : tokens;
    const dead = pool.filter((token) => !tokenState(token).live).length;
    const rows = pool.filter((token) => showDead || tokenState(token).live);
    const base = gatewayBase();
    const columns = [
      { title: "Token", class: "nowrap", cell: (token) => h("div", null, h("span", { class: "row", style: "gap:8px" }, h("span", { style: "font-weight:560" }, token.name), token.scope === "full" ? h("span", { title: "This token also signs in to the console" }, badge("accent", "Full", false)) : null), h("div", { class: "sub truncate", style: "max-width:180px", title: token.note || "" }, h("span", { class: "mono" }, token.prefix + "…"), token.note ? " · " + token.note : "")) },
      admin && scope === "all" ? { title: "Owner", class: "nowrap", cell: (token) => token.user_name || "–" } : null,
      { title: "State", cell: (token) => { const state = tokenState(token); return badge(state.kind, state.text); } },
      { title: "Last used", wide: true, cell: (token) => h("span", { class: "nowrap", title: token.last_used_ip ? "from " + token.last_used_ip : "" }, F.ago(token.last_used_ms)) },
      { title: "Today", num: true, cell: (token) => usageCell(token.used_today, token.daily_token_limit) },
      { title: "This month", num: true, cell: (token) => usageCell(token.used_month, token.monthly_token_limit) },
      { title: "All time", num: true, wide: true, cell: (token) => h("div", null, F.compact(token.tokens_total), h("div", { class: "sub" }, F.compact(token.requests_total) + " calls")) },
    ].filter(Boolean);
    put(clear(box),
      !S.me.console.gateway ? banner("warning", h("b", null, "The gateway is off. "), "Tokens are checked by the gateway; while it is off nothing here guards the model. Turn it on under Settings.") : "",
      h(
        "div",
        { class: "filters" },
        admin ? segmented([{ value: "all", label: "Everyone's" }, { value: "mine", label: "Mine" }], scope, (value) => { scope = value; draw(tokens); }, "Whose tokens") : null,
        dead ? h("label", { class: "row muted", style: "gap:8px;font-size:13px" }, h("span", { class: "switch" }, h("input", { type: "checkbox", checked: showDead, onchange: (event) => { showDead = event.target.checked; draw(tokens); } }), h("span")), `Show ${dead} revoked or expired`) : null,
        h("span", { class: "grow" }),
        h("span", { class: "row nowrap", style: "gap:10px;flex:none" }, h("span", { class: "muted", style: "font-size:13px" }, "API base URL ", h("code", null, base)), copyButton(base, "Copy"))
      ),
      h(
        "section",
        { class: "card" },
        h(
          "div",
          { class: "card-body flush" },
          table(columns, rows, {
            empty: emptyState(
              "No tokens yet",
              mayCreate ? "Create a token, give it to a program or a person, and its usage shows up here." : "An administrator creates tokens for you.",
              mayCreate ? h("button", { class: "btn primary", onclick: () => tokenForm({ users, onDone: load }) }, icon("plus"), "New token") : null
            ),
            onRow: (token) => tokenTelemetry(token, actions).catch(fail),
          })
        )
      ),
      !mayCreate ? h("p", { class: "muted", style: "margin-top:12px;font-size:13px" }, "Only administrators create and change tokens on this console.") : ""
    );
  };

  async function load() {
    const [list, people] = await Promise.all([api("/api/tokens"), admin ? api("/api/users") : Promise.resolve({ users: [] })]);
    if (!view.alive()) return;
    users = people.users;
    draw(list.tokens);
  }
  await load();
}

// ---- users ----

const ROLE_HELP = () => help("Role", "An administrator sees everyone's usage, manages users and tokens, changes settings and controls the cluster. A member sees only their own tokens and usage.", "Make people members. Keep at least two administrators so one lost token does not lock the console.");

function userForm({ user, onDone }) {
  const editing = Boolean(user);
  const name = h("input", { class: "input", id: "us-name", type: "text", maxLength: 80, value: editing ? user.name : "" });
  const email = h("input", { class: "input", id: "us-email", type: "email", value: editing ? user.email || "" : "", placeholder: "optional" });
  const note = h("input", { class: "input", id: "us-note", type: "text", value: editing ? user.note || "" : "", placeholder: "optional" });
  const role = select([{ value: "member", label: "Member" }, { value: "admin", label: "Administrator" }], editing ? user.role : "member", () => {}, "Role");
  modal(editing ? "Edit user" : "New user", (close) => ({
    body: h(
      "div",
      { class: "form-grid" },
      h("div", { class: "field" }, h("label", { for: "us-name" }, "Name"), name),
      h("div", { class: "field" }, h("label", null, "Role", ROLE_HELP()), role),
      h("div", { class: "field" }, h("label", { for: "us-email" }, "Email"), email),
      h("div", { class: "field" }, h("label", { for: "us-note" }, "Note"), note),
      editing ? null : h("div", { class: "wide hint muted" }, "A user cannot do anything until they have a token. You can make their first one right after this.")
    ),
    foot: [
      h("button", { class: "btn", onclick: close }, "Cancel"),
      h(
        "button",
        {
          class: "btn primary",
          onclick: (event) =>
            act(event.currentTarget, async () => {
              const body = { name: name.value.trim(), email: email.value.trim(), role: role.value, note: note.value.trim() };
              if (!body.name) throw new Error("Give the user a name.");
              if (editing) {
                await api("/api/users/" + user.id, { method: "PATCH", body });
                close();
                toast("User saved.");
                onDone(null);
              } else {
                const reply = await api("/api/users", { method: "POST", body });
                close();
                onDone(reply.user);
              }
            }),
        },
        editing ? "Save" : "Create user"
      ),
    ],
  }));
}

async function pageUsers(view) {
  view.title("Users", "People who hold tokens");
  const box = h("div");
  put(view.tools, h("button", { class: "btn primary", onclick: () => userForm({ onDone: created }) }, icon("plus"), "New user"));
  put(view.body, box);
  let users = [];

  const created = async (user) => {
    await load();
    if (!user) return;
    const yes = await confirmAction({ title: "User created", message: `${user.name} has no token yet, so they cannot call the model or sign in. Create their first token now?`, confirm: "Create a token" });
    if (yes) {
      go("tokens");
      setTimeout(() => tokenFormFor(user, users), 200);
    }
  };

  const userActions = (user) =>
                  h(
                    "div",
                    { class: "row wrap", style: "gap:8px" },
                    h("button", { class: "btn sm", onclick: () => { closeDrawer(); openRequestsFor({ user: user.id }); } }, "See their calls"),
                    h("button", { class: "btn sm", onclick: () => { closeDrawer(); userForm({ user, onDone: load }); } }, "Edit"),
                    h(
                      "button",
                      {
                        class: "btn sm",
                        title: user.disabled ? "Let this user's tokens work again" : "Refuse every token of this user without revoking them",
                        onclick: (event) =>
                          act(event.currentTarget, async () => {
                            if (!user.disabled) {
                              const yes = await confirmAction({ title: "Disable this user?", message: `Every token ${user.name} holds is refused until you enable them again. Nothing is deleted.`, confirm: "Disable" });
                              if (!yes) return;
                            }
                            await api("/api/users/" + user.id, { method: "PATCH", body: { disabled: !user.disabled } });
                            closeDrawer();
                            toast(user.disabled ? "User enabled." : "User disabled.");
                            load();
                          }),
                      },
                      user.disabled ? "Enable" : "Disable"
                    ),
                    h(
                      "button",
                      {
                        class: "btn sm danger",
                        onclick: async (event) => {
                          const yes = await confirmAction({ title: "Delete this user?", message: `${user.name} and every token they hold are removed for good. Their past calls stay in the usage history, without a name.`, confirm: "Delete", danger: true });
                          if (!yes) return;
                          act(event.target, async () => {
                            await api("/api/users/" + user.id, { method: "DELETE" });
                            closeDrawer();
                            toast("User deleted.");
                            load();
                          });
                        },
                      },
                      "Delete"
                    )
                  );

  // One user: who they are, what they used in the chosen period, and what can be done to them.
  const userDetail = async (user) => {
    const body = drawer(user.name, emptyState("Loading", "Reading this user's usage."));
    const fill = async () => {
      const data = await api("/api/overview" + query({ range: S.range, user: user.id }));
      const now = data.summary;
      const item = (name, value) => [h("dt", null, name), h("dd", null, value)];
      put(clear(body),
        h(
          "div",
          { class: "stack", style: "gap:16px" },
          h("div", { class: "row wrap" }, user.disabled ? badge("warning", "Disabled") : badge("good", "Active"), badge(user.role === "admin" ? "accent" : "", user.role === "admin" ? "Administrator" : "Member", false)),
          userActions(user),
          h("div", { class: "row" }, rangePicker(() => fill().catch(fail))),
          h(
            "div",
            { class: "grid", style: "grid-template-columns:repeat(2,minmax(0,1fr))" },
            kpi({ label: "Calls", value: F.compact(now.requests), foot: `${F.int(now.errors)} failed · ${F.int(now.refused)} refused` }),
            kpi({ label: "Tokens", value: F.compact((now.prompt_tokens || 0) + (now.completion_tokens || 0)), foot: `${F.compact(now.prompt_tokens)} in · ${F.compact(now.completion_tokens)} out` }),
            kpi({ label: "Prompt from cache", value: F.pct(share(now.cached_tokens, now.prompt_tokens)), foot: `${F.compact(now.cached_tokens)} tokens` }),
            kpi({ label: "First token (median)", value: F.ms(now.ttft_p50_ms), foot: `p95 ${F.ms(now.ttft_p95_ms)}` })
          ),
          h(
            "dl",
            { class: "kv" },
            user.email ? item("Email", user.email) : null,
            item("Live tokens", F.int(user.live_tokens)),
            item("Last call", user.last_used_ms ? F.ago(user.last_used_ms) : "Never"),
            item("Since", F.day(user.created_ms)),
            user.note ? item("Note", user.note) : null
          )
        )
      );
    };
    await fill();
  };

  const draw = () => {
    put(clear(box),
      h(
        "section",
        { class: "card" },
        h(
          "div",
          { class: "card-body flush" },
          table(
            [
              { title: "User", class: "nowrap", cell: (user) => h("div", { class: "row" }, h("span", { class: "avatar" }, initials(user.name)), h("div", null, h("span", { style: "font-weight:560" }, user.name), user.id === S.me.user.id ? h("span", { class: "faint" }, " (you)") : null, h("div", { class: "sub truncate", style: "max-width:260px", title: [user.email, user.note].filter(Boolean).join(" · ") }, [user.email, user.note].filter(Boolean).join(" · ")))) },
              { title: "Role", cell: (user) => badge(user.role === "admin" ? "accent" : "", user.role === "admin" ? "Administrator" : "Member", false) },
              { title: "State", cell: (user) => (user.disabled ? badge("warning", "Disabled") : badge("good", "Active")) },
              { title: "Live tokens", num: true, cell: (user) => F.int(user.live_tokens) },
              { title: "Last call", class: "nowrap", wide: true, cell: (user) => F.ago(user.last_used_ms) },
              { title: "Since", class: "nowrap", wide: true, cell: (user) => F.day(user.created_ms) },
            ],
            users,
            { empty: emptyState("No users", "Create a user, then a token for them."), onRow: (user) => userDetail(user).catch(fail) }
          )
        )
      )
    );
  };

  async function load() {
    const data = await api("/api/users");
    if (!view.alive()) return;
    users = data.users;
    draw();
  }
  await load();
}

/** Opens the new-token form with its owner already picked. */
function tokenFormFor(user, users) {
  tokenForm({ users, onDone: () => route() });
  const owner = document.querySelector('.modal select[aria-label="Owner"]');
  if (owner) owner.value = String(user.id);
}

function initials(name) {
  const parts = String(name || "?").trim().split(/\s+/);
  return (parts[0][0] + (parts.length > 1 ? parts[parts.length - 1][0] : "")).toUpperCase();
}

// ---- alerts and the audit log ----

const ALERT_NAMES = {
  serving_down: "Serving node down",
  agent_down: "Lead agent unreachable",
  pool_down: "KV pool unreadable",
  pool_full: "KV pool nearly full",
  error_rate: "Many failed calls",
  token_expiring: "Token about to expire",
  records_lost: "Call records lost",
  secret_unreadable: "A secret file cannot be read",
  serving_open: "Serving node answers without a key",
};

async function pageAlerts(view) {
  view.title("Alerts", "What the console noticed on its own");
  const box = h("div");
  put(view.body, box);
  const load = async () => {
    const data = await api("/api/alerts");
    if (!view.alive()) return;
    S.alerts = data.alerts.filter((alert) => !alert.resolved_ms);
    drawNavCounts();
    put(clear(box),
      h(
        "section",
        { class: "card" },
        h(
          "div",
          { class: "card-body flush" },
          table(
            [
              { title: "State", cell: (alert) => (alert.resolved_ms ? badge("", "Cleared") : badge(alert.severity === "critical" ? "critical" : "warning", alert.severity === "critical" ? "Critical" : "Warning")) },
              { title: "What", cell: (alert) => h("div", null, h("span", { style: "font-weight:560" }, ALERT_NAMES[alert.kind] || alert.kind), alert.subject ? h("span", { class: "faint" }, " · " + alert.subject) : null, h("div", { class: "sub", style: "max-width:70ch;white-space:normal" }, alert.message)) },
              { title: "First seen", cell: (alert) => h("span", { class: "nowrap" }, F.stamp(alert.first_seen_ms)) },
              { title: "Last seen", cell: (alert) => h("span", { class: "nowrap" }, F.ago(alert.last_seen_ms)) },
              { title: "Cleared", cell: (alert) => h("span", { class: "nowrap" }, alert.resolved_ms ? F.stamp(alert.resolved_ms) : "–") },
            ],
            data.alerts,
            { empty: emptyState("Nothing to report", "The console raises an alert when the serving node, the pool or the lead agent stops answering, when many calls fail, or when a token nears its expiry or budget. What it watches is under Settings.") }
          )
        )
      )
    );
  };
  await load();
  every(30, () => load().catch(() => {}));
}

async function pageAudit(view) {
  view.title("Audit log", "Who changed what in the console");
  const box = h("section", { class: "card" });
  put(view.body, box);
  let rows = [];
  let more = false;
  const detail = (value) => {
    if (!value || (typeof value === "object" && !Object.keys(value).length)) return "";
    const text = typeof value === "string" ? value : JSON.stringify(value);
    return h("span", { class: "mono faint truncate", style: "display:inline-block;max-width:340px;vertical-align:bottom" }, text);
  };
  // What each recorded action is, in words; an action this page does not know keeps its own name.
  const ACTIONS = {
    login: "Signed in",
    "login.failed": "Sign-in refused",
    logout: "Signed out",
    "token.create": "Created a token",
    "token.update": "Changed a token",
    "token.revoke": "Revoked a token",
    "token.rotate": "Rotated a token",
    "user.create": "Created a user",
    "user.update": "Changed a user",
    "user.delete": "Deleted a user",
    "settings.update": "Changed console settings",
    "requests.export": "Exported calls",
    cluster: "Cluster action",
  };
  const entry = (row) => {
    const item = (name, value) => [h("dt", null, name), h("dd", null, value)];
    const text = row.detail && Object.keys(row.detail).length ? JSON.stringify(row.detail, null, 2) : "";
    return h(
      "div",
      { class: "stack", style: "gap:14px" },
      h("dl", { class: "kv" }, item("When", F.stamp(row.ts_ms)), item("Who", row.user_name || "the console"), item("Action", h("code", null, row.action)), item("On", row.target || "–"), item("From", row.ip || "–")),
      text ? h("div", null, h("div", { class: "label", style: "margin-bottom:6px" }, "Detail"), h("pre", { class: "log" }, text)) : null
    );
  };
  const draw = () => {
    put(clear(box),
      h(
        "div",
        { class: "card-body flush" },
        table(
          [
            { title: "Time", cell: (row) => h("span", { class: "nowrap" }, F.stamp(row.ts_ms)) },
            { title: "Who", class: "nowrap", cell: (row) => row.user_name || h("span", { class: "faint" }, "the console") },
            { title: "Did", class: "nowrap", cell: (row) => h("span", { title: row.action }, ACTIONS[row.action] || row.action) },
            { title: "On", class: "nowrap", cell: (row) => row.target || "–" },
            { title: "Detail", wide: true, cell: (row) => detail(row.detail) },
            { title: "From", wide: true, cell: (row) => h("span", { class: "mono faint" }, row.ip || "") },
          ],
          rows,
          {
            empty: emptyState("Nothing yet", "Sign-ins, token and user changes, settings changes and cluster actions are noted here."),
            onRow: (row) => drawer(`${ACTIONS[row.action] || row.action} · ${F.time(row.ts_ms)}`, entry(row)),
          }
        )
      ),
      more ? h("div", { style: "padding:12px;text-align:center;border-top:1px solid var(--border)" }, h("button", { class: "btn", onclick: (event) => act(event.currentTarget, () => load(false)) }, "Load older entries")) : null
    );
  };
  const load = async (reset = true) => {
    const before = !reset && rows.length ? rows[rows.length - 1].id : null;
    const data = await api("/api/audit" + query({ before, limit: 100 }));
    if (!view.alive()) return;
    rows = reset ? data.rows : rows.concat(data.rows);
    more = data.rows.length >= (data.limit || 100);
    draw();
  };
  await load(true);
}
