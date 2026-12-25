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

// The shell: navigation, the router and start-up.

const PAGES = {
  overview: { title: "Overview", icon: "overview", group: "Monitor", run: pageOverview },
  requests: { title: "Requests", icon: "requests", group: "Monitor", run: pageRequests },
  cache: { title: "Cache", icon: "cache", group: "Monitor", run: pageCache },
  playground: { title: "Playground", icon: "play", group: "Monitor", run: pagePlayground },
  tokens: { title: "API tokens", icon: "tokens", group: "Access", run: pageTokens },
  users: { title: "Users", icon: "users", group: "Access", admin: true, run: pageUsers },
  cluster: { title: "Cluster", icon: "cluster", group: "Cluster", admin: true, run: pageCluster },
  models: { title: "Models", icon: "models", group: "Cluster", admin: true, run: pageModels },
  settings: { title: "Settings", icon: "settings", group: "System", admin: true, run: pageSettings },
  alerts: { title: "Alerts", icon: "alert", group: "System", admin: true, run: pageAlerts },
  audit: { title: "Audit log", icon: "audit", group: "System", admin: true, run: pageAudit },
};

let generation = 0; // which page load is current; an older one must not draw
let currentHash = null;

function parseHash() {
  const parts = location.hash.replace(/^#\/?/, "").split("/").filter(Boolean);
  const page = PAGES[parts[0]] ? parts[0] : "overview";
  return { page, rest: parts.slice(1) };
}

function go(path) {
  const target = "#/" + path;
  if (location.hash === target) route();
  else location.hash = target;
}

function theme() {
  return localStorage.getItem("sf.theme") || "auto";
}

function applyTheme() {
  const choice = theme();
  if (choice === "auto") document.documentElement.removeAttribute("data-theme");
  else document.documentElement.setAttribute("data-theme", choice);
}

function cycleTheme() {
  const order = ["auto", "light", "dark"];
  const next = order[(order.indexOf(theme()) + 1) % order.length];
  localStorage.setItem("sf.theme", next);
  applyTheme();
  toast(next === "auto" ? "Theme follows the system." : next === "light" ? "Light theme." : "Dark theme.");
}

function drawNavCounts() {
  const link = document.querySelector('.nav-link[data-page="alerts"]');
  if (!link) return;
  const old = link.querySelector(".nav-count");
  if (old) old.remove();
  if (S.alerts.length) put(link, h("span", { class: "nav-count", "aria-label": S.alerts.length + " open alerts" }, String(S.alerts.length)));
}

async function refreshAlerts() {
  if (!isAdmin()) return;
  try {
    const data = await api("/api/alerts");
    S.alerts = data.alerts.filter((alert) => !alert.resolved_ms);
    drawNavCounts();
  } catch (error) {
    // The page in view reports its own failures.
  }
}

async function refreshSession() {
  try {
    S.me = await api("/api/session");
  } catch (error) {
    // A 401 has already put the sign-in page up.
  }
}

function renderShell() {
  const groups = [];
  for (const [id, page] of Object.entries(PAGES)) {
    if (page.admin && !isAdmin()) continue;
    let group = groups.find((entry) => entry.name === page.group);
    if (!group) {
      group = { name: page.group, links: [] };
      groups.push(group);
    }
    group.links.push(h("a", { class: "nav-link", href: "#/" + id, "data-page": id }, icon(page.icon), page.title));
  }
  const user = S.me.user;
  const shell = h(
    "div",
    { class: "shell" },
    h(
      "aside",
      { class: "sidebar" },
      h("div", { class: "brand" }, h("div", { class: "brand-mark" }, s("svg", { viewBox: "0 0 24 24" }, s("path", { d: ICONS.bolt }))), h("div", null, h("div", { class: "brand-name" }, "SparkFlash"), h("div", { class: "brand-sub" }, "Console " + (S.me.console.version || ""))),
        // On a narrow screen the pages fold behind this button.
        h("button", { class: "btn ghost icon menu-toggle", "aria-label": "Show or hide the pages", "aria-expanded": "false", onclick: (event) => { const open = event.currentTarget.closest(".sidebar").classList.toggle("open"); event.currentTarget.setAttribute("aria-expanded", String(open)); } }, icon("menu"))),
      h("nav", { "aria-label": "Pages", onclick: (event) => { if (event.target.closest("a")) { const bar = event.currentTarget.closest(".sidebar"); bar.classList.remove("open"); bar.querySelector(".menu-toggle").setAttribute("aria-expanded", "false"); } } }, groups.map((group) => h("div", { class: "nav-group" }, h("div", { class: "nav-title" }, group.name), group.links))),
      h(
        "div",
        { class: "sidebar-foot" },
        h(
          "div",
          { class: "who" },
          h("span", { class: "avatar" }, initials(user.name)),
          h("div", { class: "grow" }, h("div", { class: "truncate", style: "font-weight:560" }, user.name), h("div", { class: "faint truncate", style: "font-size:12px" }, (user.role === "admin" ? "Administrator" : "Member") + " · " + S.me.token.name)),
          h("button", { class: "btn ghost icon sm", "aria-label": "Change the theme", title: "Theme: system, light, dark", onclick: cycleTheme }, icon("sun")),
          h(
            "button",
            {
              class: "btn ghost icon sm",
              "aria-label": "Sign out",
              title: "Sign out",
              onclick: async () => {
                try {
                  await api("/api/logout", { method: "POST" });
                } catch (error) {
                  // Signed out either way: the page forgets the session below.
                }
                S.me = null;
                renderLogin("");
              },
            },
            icon("out")
          )
        )
      )
    ),
    h("div", { class: "main" }, h("header", { class: "topbar" }, h("div", { class: "grow" }, h("h1", { id: "page-title" }), h("div", { class: "sub", id: "page-sub" })), h("div", { class: "tools", id: "page-tools" })), h("main", { class: "content", id: "page-body" }))
  );
  clear(document.getElementById("app")).append(shell);
  drawNavCounts();
}

async function route() {
  if (!S.me) return;
  // Leaving a page with unsaved work asks first, and puts the address back on "no".
  if (S.leave && currentHash !== null && location.hash !== currentHash) {
    const warning = S.leave();
    if (warning) {
      const target = location.hash;
      history.replaceState(null, "", currentHash);
      const yes = await confirmAction({ title: "Leave this page?", message: warning + " They are lost if you leave.", confirm: "Leave", danger: true });
      if (!yes) return;
      S.leave = null;
      location.hash = target;
      return;
    }
  }
  S.leave = null;
  currentHash = location.hash;
  stopRefresh();
  closeDrawer();
  hidePop();
  hideTip();
  S.route = parseHash();
  const page = PAGES[S.route.page];
  if (page.admin && !isAdmin()) {
    go("overview");
    return;
  }
  const mine = ++generation;
  for (const link of document.querySelectorAll(".nav-link[data-page]")) {
    if (link.dataset.page === S.route.page) link.setAttribute("aria-current", "page");
    else link.removeAttribute("aria-current");
  }
  const body = clear(document.getElementById("page-body"));
  const tools = clear(document.getElementById("page-tools"));
  const view = {
    body,
    tools,
    alive: () => mine === generation,
    title(title, sub) {
      document.getElementById("page-title").textContent = title;
      document.getElementById("page-sub").textContent = sub || "";
      document.title = title + " · SparkFlash Console";
    },
  };
  view.title(page.title, "");
  window.scrollTo(0, 0);
  try {
    await page.run(view, S.route.rest);
  } catch (error) {
    if (!view.alive() || !S.me) return;
    if (error instanceof ApiError && error.status === 401) return;
    put(body, banner("critical", h("b", null, "This page could not be loaded. "), error.message || String(error)), h("button", { class: "btn", onclick: () => route() }, "Try again"));
  }
}

async function boot() {
  applyTheme();
  if (!S.me) {
    try {
      S.me = await api("/api/session", { quiet401: true });
    } catch (error) {
      if (error instanceof ApiError && error.status === 401) renderLogin("");
      else renderLogin(error.message);
      return;
    }
  }
  renderShell();
  currentHash = null;
  await route();
  refreshAlerts();
}

window.addEventListener("hashchange", () => route());
window.addEventListener("beforeunload", (event) => {
  if (S.leave && S.me) {
    const warning = S.leave();
    if (warning) {
      event.preventDefault();
      event.returnValue = "";
    }
  }
});
setInterval(() => {
  if (S.me && !document.hidden) refreshAlerts();
}, 60000);
boot();
