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

"use strict";
// SparkFlash Console: helpers, the API client, overlays and the shell.
// Everything from the server is placed with textContent; nothing here builds HTML from data.

const S = {
  me: null, // the signed-in session, from /api/session
  route: { page: "overview", rest: [] },
  range: localStorage.getItem("sf.range") || "24h",
  alerts: [],
  refresh: null, // the page's periodic reload
  leave: null, // asks before leaving a page with unsaved changes
};

const SVG_NS = "http://www.w3.org/2000/svg";

/** Builds an element. `attrs` sets properties, `on*` listeners, `class`, `data-*` and `aria-*`. */
function h(tag, attrs, ...children) {
  const node = document.createElement(tag);
  setAttrs(node, attrs);
  append(node, children);
  return node;
}

function s(tag, attrs, ...children) {
  const node = document.createElementNS(SVG_NS, tag);
  for (const [key, value] of Object.entries(attrs || {})) {
    if (value === null || value === undefined || value === false) continue;
    if (key.startsWith("on")) node.addEventListener(key.slice(2), value);
    else node.setAttribute(key, value);
  }
  append(node, children);
  return node;
}

function setAttrs(node, attrs) {
  for (const [key, value] of Object.entries(attrs || {})) {
    if (value === null || value === undefined || value === false) continue;
    if (key.startsWith("on")) node.addEventListener(key.slice(2), value);
    else if (key === "class") node.className = value;
    else if (key === "style") node.style.cssText = value;
    else if (key in node && !key.startsWith("aria") && key !== "list" && key !== "form") node[key] = value;
    else node.setAttribute(key, value === true ? "" : value);
  }
}

function append(node, children) {
  for (const child of children.flat(Infinity)) {
    if (child === null || child === undefined || child === false) continue;
    node.append(child instanceof Node ? child : document.createTextNode(String(child)));
  }
}

// Appends children the way h() does: nothing for null, undefined or false, arrays flattened.
function put(node, ...children) {
  append(node, children);
  return node;
}

function clear(node) {
  node.replaceChildren();
  return node;
}

const ICONS = {
  overview: "M3 13h8V3H3zM13 21h8V11h-8zM3 21h8v-6H3zM13 3v6h8V3z",
  requests: "M4 6h16M4 12h16M4 18h10",
  menu: "M4 6h16M4 12h16M4 18h16",
  cache: "M4 7c0-1.7 3.6-3 8-3s8 1.3 8 3-3.6 3-8 3-8-1.3-8-3zM4 7v5c0 1.7 3.6 3 8 3s8-1.3 8-3V7M4 12v5c0 1.7 3.6 3 8 3s8-1.3 8-3v-5",
  tokens: "M15 7a4 4 0 1 1-3.9 5H8v3H5v3H2v-3l6.1-6.1A4 4 0 0 1 15 7zM16 9h.01",
  users: "M16 19v-1a4 4 0 0 0-4-4H6a4 4 0 0 0-4 4v1M9 10a3.5 3.5 0 1 0 0-7 3.5 3.5 0 0 0 0 7zM22 19v-1a4 4 0 0 0-3-3.9M16 3.1a3.5 3.5 0 0 1 0 6.8",
  cluster: "M4 4h16v6H4zM4 14h16v6H4zM8 7h.01M8 17h.01",
  models: "M12 2 3 7v10l9 5 9-5V7zM3 7l9 5 9-5M12 12v10",
  settings: "M4 6h10M18 6h2M4 12h4M12 12h8M4 18h12M20 18h0M16 4v4M10 10v4M18 16v4",
  audit: "M9 12l2 2 4-4M12 3l8 3v6c0 4.5-3.2 8-8 9-4.8-1-8-4.500-8-9V6z",
  play: "M21 15a2 2 0 0 1-2 2H8l-5 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z",
  alert: "M12 9v4M12 17h.01M10.3 3.9 2.5 17.5A2 2 0 0 0 4.200 20.500h15.600a2 2 0 0 0 1.700-3L13.700 3.900a2 2 0 0 0-3.400 0z",
  info: "M12 16v-4M12 8h.01M12 22a10 10 0 1 0 0-20 10 10 0 0 0 0 20z",
  check: "M5 12.5l4.500 4.500L19 7.500",
  x: "M6 6l12 12M18 6 6 18",
  plus: "M12 5v14M5 12h14",
  copy: "M9 9h10v10H9zM5 15H4V5h10v1",
  refresh: "M20 11a8 8 0 1 0-2.300 5.700M20 4v7h-7",
  sun: "M12 17a5 5 0 1 0 0-10 5 5 0 0 0 0 10zM12 1v2M12 21v2M4.200 4.200l1.400 1.400M18.400 18.400l1.400 1.400M1 12h2M21 12h2M4.200 19.800l1.400-1.400M18.400 5.600l1.400-1.400",
  out: "M9 21H5a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h4M16 17l5-5-5-5M21 12H9",
  download: "M12 3v12M7 10l5 5 5-5M4 21h16",
  table: "M3 5h18v14H3zM3 10h18M9 5v14",
  chart: "M4 20V10M10 20V4M16 20v-7M22 20H2",
  bolt: "M13 2 4 14h7l-1 8 9-12h-7z",
};

function icon(name) {
  return s("svg", { viewBox: "0 0 24 24", class: "ico", "aria-hidden": "true" }, s("path", { d: ICONS[name] || ICONS.info }));
}

// ---- formatting ----

const F = {
  int(value) {
    return value === null || value === undefined ? "–" : Math.round(Number(value)).toLocaleString("en-US");
  },
  compact(value) {
    if (value === null || value === undefined) return "–";
    const n = Number(value);
    const abs = Math.abs(n);
    if (abs < 10000) return Math.round(n).toLocaleString("en-US");
    const units = [[1e12, "T"], [1e9, "B"], [1e6, "M"], [1e3, "K"]];
    for (const [size, unit] of units) {
      if (abs >= size) {
        const scaled = n / size;
        return (Math.abs(scaled) >= 100 ? scaled.toFixed(0) : scaled.toFixed(1).replace(/\.0$/, "")) + unit;
      }
    }
    return String(n);
  },
  bytes(value) {
    if (value === null || value === undefined) return "–";
    let n = Number(value);
    const units = ["B", "KiB", "MiB", "GiB", "TiB"];
    let unit = 0;
    while (Math.abs(n) >= 1024 && unit < units.length - 1) {
      n /= 1024;
      unit += 1;
    }
    return (unit === 0 || Math.abs(n) >= 100 ? n.toFixed(0) : n.toFixed(1)) + " " + units[unit];
  },
  ms(value) {
    if (value === null || value === undefined) return "–";
    const n = Number(value);
    if (n >= 60000) return (n / 60000).toFixed(1) + " min";
    if (n >= 1000) return (n / 1000).toFixed(n >= 10000 ? 0 : 1) + " s";
    if (n > 0 && n < 10 && !Number.isInteger(n)) return n.toFixed(n < 1 ? 2 : 1) + " ms";
    return Math.round(n) + " ms";
  },
  pct(value, digits = 0) {
    return value === null || value === undefined || Number.isNaN(value) ? "–" : (Number(value) * 100).toFixed(digits) + "%";
  },
  rate(value) {
    if (value === null || value === undefined) return "–";
    const n = Number(value);
    return n >= 100 ? n.toFixed(0) : n.toFixed(1);
  },
  time(ms) {
    return new Date(ms).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" });
  },
  stamp(ms) {
    if (!ms) return "–";
    return new Date(ms).toLocaleString([], { month: "short", day: "numeric", hour: "2-digit", minute: "2-digit", second: "2-digit" });
  },
  day(ms) {
    if (!ms) return "–";
    return new Date(ms).toLocaleDateString([], { year: "numeric", month: "short", day: "numeric" });
  },
  ago(ms) {
    if (!ms) return "never";
    const secs = Math.round((Date.now() - ms) / 1000);
    if (secs < 0) return F.until(ms);
    if (secs < 45) return "just now";
    if (secs < 3600) return Math.round(secs / 60) + " min ago";
    if (secs < 86400) return Math.round(secs / 3600) + " h ago";
    return Math.round(secs / 86400) + " d ago";
  },
  until(ms) {
    const secs = Math.round((ms - Date.now()) / 1000);
    if (secs <= 0) return "expired";
    if (secs < 3600) return "in " + Math.max(1, Math.round(secs / 60)) + " min";
    if (secs < 86400) return "in " + Math.round(secs / 3600) + " h";
    return "in " + Math.round(secs / 86400) + " d";
  },
};

/** `part / whole`, or null when there is no whole. */
function share(part, whole) {
  return whole > 0 ? part / whole : null;
}

// ---- API ----

class ApiError extends Error {
  constructor(status, message) {
    super(message);
    this.status = status;
  }
}

async function api(path, options = {}) {
  const method = options.method || "GET";
  const headers = { accept: "application/json" };
  if (method !== "GET") headers["x-sparkflash-console"] = "1";
  let body;
  if (options.body !== undefined) {
    headers["content-type"] = "application/json";
    body = JSON.stringify(options.body);
  }
  let response;
  try {
    response = await fetch(path, { method, headers, body, cache: "no-store", credentials: "same-origin" });
  } catch (error) {
    throw new ApiError(0, "The console did not answer. Check that it is running and reachable.");
  }
  const text = await response.text();
  let data = null;
  try {
    data = text ? JSON.parse(text) : null;
  } catch (error) {
    data = null;
  }
  if (!response.ok) {
    const message = (data && (data.error && data.error.message ? data.error.message : data.error)) || text || response.statusText;
    if (response.status === 401 && S.me && !options.quiet401) {
      S.me = null;
      stopRefresh();
      renderLogin("Your session ended. Sign in again.");
    }
    throw new ApiError(response.status, typeof message === "string" ? message : JSON.stringify(message));
  }
  return data;
}

/** A call through the console to the lead's agent. */
function agent(path, options) {
  return api("/api/agent" + path, options);
}

function query(params) {
  const search = new URLSearchParams();
  for (const [key, value] of Object.entries(params)) {
    if (value !== null && value !== undefined && value !== "") search.set(key, value);
  }
  const text = search.toString();
  return text ? "?" + text : "";
}

// ---- overlays ----

const layer = () => document.getElementById("layer");

function toast(message, kind = "ok") {
  let box = document.querySelector(".toasts");
  if (!box) {
    box = h("div", { class: "toasts", role: "status" });
    layer().append(box);
  }
  const node = h("div", { class: "toast " + kind }, message);
  put(box, node);
  setTimeout(() => node.remove(), kind === "error" ? 9000 : 4000);
}

function fail(error) {
  if (error instanceof ApiError && error.status === 401) return;
  toast(error.message || String(error), "error");
}

/** Runs an action from a button: disables it meanwhile and reports a failure. */
async function act(button, work) {
  if (button) button.disabled = true;
  try {
    return await work();
  } catch (error) {
    fail(error);
    return undefined;
  } finally {
    if (button) button.disabled = false;
  }
}

let openModal = null;

/** Opens a dialog. `build(close)` returns `{ body, foot }`. */
function modal(title, build, options = {}) {
  closeModal();
  const previous = document.activeElement;
  const scrim = h("div", { class: "scrim" });
  const close = () => {
    scrim.remove();
    document.removeEventListener("keydown", onKey);
    openModal = null;
    if (previous && previous.focus) previous.focus();
  };
  const onKey = (event) => {
    if (event.key !== "Escape") return;
    // A tooltip that is showing takes the key first; the dialog stays.
    if (pop) return hidePop();
    if (!options.sticky) close();
  };
  const parts = build(close);
  const box = h(
    "div",
    { class: "modal" + (options.wide ? " wide" : ""), role: "dialog", "aria-modal": "true", "aria-label": title },
    h("div", { class: "modal-head" }, h("h2", { class: "grow" }, title), options.sticky ? null : h("button", { class: "btn ghost icon sm", "aria-label": "Close", onclick: close }, icon("x"))),
    h("div", { class: "modal-body" }, parts.body),
    parts.foot ? h("div", { class: "modal-foot" }, parts.foot) : null
  );
  put(scrim, box);
  scrim.addEventListener("mousedown", (event) => {
    if (event.target === scrim && !options.sticky) close();
  });
  document.addEventListener("keydown", onKey);
  layer().append(scrim);
  openModal = close;
  const first = box.querySelector("input, select, textarea, .modal-foot .btn.primary, .modal-foot .btn");
  if (first) first.focus();
  return close;
}

function closeModal() {
  if (openModal) openModal();
}

/** Asks before something that cannot be taken back. Resolves true on yes. */
function confirmAction({ title, message, confirm = "Confirm", danger = false, detail = null }) {
  return new Promise((resolve) => {
    let answered = false;
    const close = modal(title, (done) => ({
      body: h("div", { class: "stack" }, h("p", null, message), detail),
      foot: [
        h("button", { class: "btn", onclick: () => done() }, "Cancel"),
        h(
          "button",
          {
            class: "btn " + (danger ? "danger solid" : "primary"),
            onclick: () => {
              answered = true;
              done();
              resolve(true);
            },
          },
          confirm
        ),
      ],
    }));
    const watch = new MutationObserver(() => {
      if (!document.body.contains(document.querySelector(".scrim"))) {
        watch.disconnect();
        if (!answered) resolve(false);
      }
    });
    watch.observe(layer(), { childList: true });
    void close;
  });
}

let openDrawer = null;

function drawer(title, body) {
  closeDrawer();
  const scrim = h("div", { class: "drawer-scrim", onclick: () => closeDrawer() });
  const panel = h(
    "aside",
    { class: "drawer", role: "dialog", "aria-label": title },
    h("div", { class: "drawer-head" }, h("h2", { class: "grow truncate" }, title), h("button", { class: "btn ghost icon sm", "aria-label": "Close", onclick: () => closeDrawer() }, icon("x"))),
    h("div", { class: "drawer-body" }, body)
  );
  const onKey = (event) => {
    if (event.key !== "Escape" || openModal) return;
    if (pop) return hidePop();
    closeDrawer();
  };
  document.addEventListener("keydown", onKey);
  layer().append(scrim, panel);
  openDrawer = () => {
    scrim.remove();
    panel.remove();
    document.removeEventListener("keydown", onKey);
    openDrawer = null;
  };
  return panel.querySelector(".drawer-body");
}

function closeDrawer() {
  if (openDrawer) openDrawer();
}

// ---- help popovers: every setting and many figures carry one ----

let pop = null;
let popOwner = null;

function hidePop() {
  if (pop) pop.remove();
  if (popOwner) popOwner.removeAttribute("aria-describedby");
  pop = null;
  popOwner = null;
}

function showPop(owner, content) {
  hidePop();
  pop = h("div", { class: "pop", role: "tooltip", id: "pop" }, content);
  layer().append(pop);
  popOwner = owner;
  owner.setAttribute("aria-describedby", "pop");
  const at = owner.getBoundingClientRect();
  const size = pop.getBoundingClientRect();
  let left = Math.min(Math.max(8, at.left + at.width / 2 - size.width / 2), window.innerWidth - size.width - 8);
  let top = at.bottom + 8;
  if (top + size.height > window.innerHeight - 8) top = Math.max(8, at.top - size.height - 8);
  pop.style.left = left + "px";
  pop.style.top = top + "px";
}

/**
 * The "?" beside a label. Hover, focus or click shows what the thing is and, when given,
 * what to set it to.
 */
function help(title, text, advice, meta) {
  const content = () => [
    h("h5", null, title),
    h("p", null, text),
    advice ? h("div", { class: "pop-advice" }, h("b", null, "Recommendation"), advice) : null,
    meta ? h("div", { class: "pop-meta" }, meta) : null,
  ];
  let pinned = false;
  const button = h("button", { class: "help", type: "button", "aria-label": "About " + title }, "?");
  button.addEventListener("mouseenter", () => showPop(button, content()));
  button.addEventListener("mouseleave", () => {
    if (!pinned) hidePop();
  });
  button.addEventListener("focus", () => showPop(button, content()));
  button.addEventListener("blur", () => {
    pinned = false;
    hidePop();
  });
  button.addEventListener("click", (event) => {
    event.preventDefault();
    event.stopPropagation();
    pinned = !pinned;
    if (pinned) showPop(button, content());
    else hidePop();
  });
  button.addEventListener("keydown", (event) => {
    if (event.key === "Escape" && pinned) {
      // An open tooltip takes the key: the dialog behind it stays.
      event.stopPropagation();
      pinned = false;
      hidePop();
    }
  });
  return button;
}

window.addEventListener("scroll", hidePop, true);

// ---- small pieces ----

function badge(kind, text, dot = true) {
  return h("span", { class: "badge " + (kind || "") }, dot ? h("span", { class: "dot" }) : null, text);
}

function statusBadge(status) {
  if (status === null || status === undefined) return badge("", "–", false);
  if (status === 499) return badge("", "client left");
  if (status >= 500) return badge("critical", "failed " + status);
  if (status >= 400) return badge("warning", "refused " + status);
  return badge("good", "ok");
}

function banner(kind, ...content) {
  return h("div", { class: "banner " + kind, role: kind === "critical" ? "alert" : "note" }, icon(kind === "info" ? "info" : "alert"), h("div", { class: "grow" }, content));
}

function emptyState(title, text, action) {
  return h("div", { class: "empty" }, h("h4", null, title), h("p", null, text), action ? h("div", { style: "margin-top:12px" }, action) : null);
}

function card(title, sub, body, tools) {
  return h(
    "section",
    { class: "card" },
    title ? h("div", { class: "card-head" }, h("div", { class: "grow" }, h("h3", null, title), sub ? h("div", { class: "sub" }, sub) : null), tools) : null,
    h("div", { class: "card-body" }, body)
  );
}

/** A table from column definitions: `{ title, cell(row), num, width }`. */
// A column marked `wide` is left out when the table is too narrow for it; what it shows must also be reachable
// from the row (its drawer), so nothing is lost.
function table(columns, rows, options = {}) {
  if (!rows.length && options.empty) return options.empty;
  return h(
    "div",
    { class: "table-wrap" },
    h(
      "table",
      { class: "table" },
      h("thead", null, h("tr", null, columns.map((column) => h("th", { class: (column.num ? "num " : "") + (column.wide ? "col-wide" : ""), scope: "col", style: column.width ? "width:" + column.width : null }, column.title, column.help || null)))),
      h(
        "tbody",
        null,
        rows.map((row) => {
          const tr = h("tr", { class: options.onRow ? "click" : "" }, columns.map((column) => h("td", { class: (column.num ? "num " : "") + (column.wide ? "col-wide " : "") + (column.class || "") }, column.cell(row))));
          if (options.onRow) {
            tr.tabIndex = 0;
            tr.addEventListener("click", (event) => {
              if (!event.target.closest("button, a, input, select")) options.onRow(row);
            });
            tr.addEventListener("keydown", (event) => {
              if (event.key === "Enter" && event.target === tr) options.onRow(row);
            });
          }
          return tr;
        })
      )
    )
  );
}

// A model's name without its publisher: tables show this and keep the whole id in the title.
function shortModel(id) {
  const name = String(id || "");
  return name.slice(name.lastIndexOf("/") + 1);
}

function meterBar(value, max) {
  const part = max > 0 ? Math.min(1, value / max) : 0;
  const tone = part >= 0.95 ? " crit" : part >= 0.8 ? " warn" : "";
  return h("div", { class: "meter" + tone, role: "meter", "aria-valuemin": 0, "aria-valuemax": max, "aria-valuenow": value }, h("i", { style: "width:" + (part * 100).toFixed(1) + "%" }));
}

function copyButton(text, label = "Copy") {
  const button = h("button", { class: "btn sm", type: "button" }, icon("copy"), label);
  button.addEventListener("click", async () => {
    try {
      await navigator.clipboard.writeText(typeof text === "function" ? text() : text);
      toast("Copied to the clipboard.");
    } catch (error) {
      toast("The browser would not copy it. Select the text and copy it by hand.", "error");
    }
  });
  return button;
}

function segmented(options, value, onChange, label) {
  const group = h("div", { class: "seg", role: "group", "aria-label": label });
  for (const option of options) {
    put(group,
      h(
        "button",
        {
          type: "button",
          "aria-pressed": String(option.value === value),
          title: option.title || null,
          onclick: () => onChange(option.value),
        },
        option.label
      )
    );
  }
  return group;
}

function select(options, value, onChange, label) {
  const node = h("select", { class: "select", "aria-label": label, onchange: (event) => onChange(event.target.value) });
  for (const option of options) put(node, h("option", { value: option.value, selected: String(option.value) === String(value) }, option.label));
  return node;
}

const RANGES = [
  { value: "1h", label: "1 h", title: "Last hour" },
  { value: "24h", label: "24 h", title: "Last 24 hours" },
  { value: "7d", label: "7 d", title: "Last 7 days" },
  { value: "30d", label: "30 d", title: "Last 30 days" },
  { value: "90d", label: "90 d", title: "Last 90 days" },
];

function rangePicker(onChange) {
  return segmented(
    RANGES,
    S.range,
    (value) => {
      S.range = value;
      localStorage.setItem("sf.range", value);
      onChange();
    },
    "Time range"
  );
}

function stopRefresh() {
  if (S.refresh) clearInterval(S.refresh);
  S.refresh = null;
}

/** Reloads the page's data on a period while the tab is visible. */
function every(seconds, work) {
  stopRefresh();
  S.refresh = setInterval(() => {
    if (!document.hidden && !openModal) work();
  }, seconds * 1000);
}

function isAdmin() {
  return S.me && S.me.user.role === "admin";
}
