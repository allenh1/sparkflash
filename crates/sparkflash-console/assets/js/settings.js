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

// Settings: one form drawn from a schema. The console's own file and the cluster's
// configuration both use it. A setting is listed only while its conditions hold; what is
// left out is counted, and the count opens the reasons.

const J = (value) => JSON.stringify(value === undefined ? null : value);
const cloneOf = (value) => JSON.parse(JSON.stringify(value === undefined ? null : value));

function getAt(doc, path) {
  let at = doc;
  for (const key of path.split(".")) {
    if (at === null || typeof at !== "object" || Array.isArray(at) || !(key in at)) return undefined;
    at = at[key];
  }
  return at;
}

function setAt(doc, path, value) {
  const keys = path.split(".");
  let at = doc;
  for (const key of keys.slice(0, -1)) {
    if (at[key] === null || typeof at[key] !== "object" || Array.isArray(at[key])) at[key] = {};
    at = at[key];
  }
  at[keys[keys.length - 1]] = value;
}

function removeAt(doc, path) {
  const keys = path.split(".");
  let at = doc;
  for (const key of keys.slice(0, -1)) {
    if (at === null || typeof at !== "object" || !(key in at)) return;
    at = at[key];
  }
  if (at && typeof at === "object") delete at[keys[keys.length - 1]];
}

// The same readings the schema's owner uses for its conditions.
function textOf(value) {
  if (value === undefined || value === null) return "";
  return typeof value === "string" ? value : JSON.stringify(value);
}

function isOn(value) {
  if (value === undefined || value === null) return false;
  if (typeof value === "boolean") return value;
  if (typeof value === "number") return value !== 0;
  if (typeof value === "string") return value !== "";
  if (Array.isArray(value)) return value.length > 0;
  return Object.keys(value).length > 0;
}

function condHolds(cond, doc, facts) {
  switch (cond.test) {
    case "is":
      return textOf(getAt(doc, cond.path)) === cond.value;
    case "is_not":
      return textOf(getAt(doc, cond.path)) !== cond.value;
    case "on":
      return isOn(getAt(doc, cond.path));
    case "off":
      return !isOn(getAt(doc, cond.path));
    case "fact":
      return facts.includes(cond.name);
    case "no_fact":
      return !facts.includes(cond.name);
    default:
      return true;
  }
}

const APPLIES = {
  live: { label: "Applies at once", text: "A saved change takes effect immediately." },
  restart: { label: "Needs a restart", text: "A saved change takes effect when the process that owns this file restarts." },
  launch: { label: "Next launch", text: "A saved change takes effect the next time the model is launched." },
};

/**
 * Draws a settings form. `spec`:
 *   schema, values, defaults, facts (the names that are true)
 *   save(values) -> Promise<{ values, facts?, note? }>
 *   intro        a node shown above the sections
 */
function settingsForm(spec) {
  const root = h("div");
  const schema = spec.schema;
  const byPath = new Map(schema.settings.map((setting) => [setting.path, setting]));
  let saved = cloneOf(spec.values);
  let doc = cloneOf(spec.values);
  let facts = spec.facts || [];
  let search = "";
  const shown = new Set(); // sections whose hidden settings are listed
  const errors = new Map();
  let bar = null;
  const rows = new Map();

  const mapOf = (setting) => setting.path.slice(0, setting.path.lastIndexOf("."));
  // The entries of a map that have a control of their own are not listed in the map's editor.
  const ownKeys = (mapPath) => schema.settings.filter((other) => other.variable && mapOf(other) === mapPath).map((other) => other.path.slice(mapPath.length + 1));
  const valueOf = (from, setting) => {
    const value = getAt(from, setting.path);
    if (setting.kind.type === "map") {
      const own = ownKeys(setting.path);
      return Object.fromEntries(Object.entries(value || {}).filter(([key]) => !own.includes(key)));
    }
    return value;
  };
  const relevant = (setting) => (setting.when || []).every((cond) => condHolds(cond, doc, facts));
  const isChanged = (setting) => J(valueOf(doc, setting)) !== J(valueOf(saved, setting));
  const changedList = () => schema.settings.filter(isChanged);
  const labelOf = (path) => (byPath.get(path) ? byPath.get(path).label : path);

  const reason = (cond) => {
    const target = byPath.get(cond.path);
    const wording = (value) => {
      const option = target && target.kind.type === "choice" ? target.kind.options.find((item) => item.value === value) : null;
      return option ? option.label : value === "" ? "empty" : value;
    };
    const fact = schema.facts.find((item) => item.name === cond.name);
    switch (cond.test) {
      case "is":
        return `shown when “${labelOf(cond.path)}” is ${wording(cond.value)}`;
      case "is_not":
        return `not shown while “${labelOf(cond.path)}” is ${wording(cond.value)}`;
      case "on":
        return `shown when “${labelOf(cond.path)}” is set`;
      case "off":
        return `shown only while “${labelOf(cond.path)}” is off or empty`;
      case "fact":
        return `shown only when ${fact ? fact.meaning : cond.name}`;
      case "no_fact":
        return `not shown when ${fact ? fact.meaning : cond.name}`;
      default:
        return "does not apply";
    }
  };

  const signature = () => schema.settings.filter(relevant).map((setting) => setting.path).join("|");

  /** Stores a control's new value and brings the page up to date. */
  const commit = (setting, value, redraw) => {
    const before = signature();
    if (value === undefined) removeAt(doc, setting.path);
    else if (setting.kind.type === "map") {
      const own = ownKeys(setting.path);
      const kept = Object.fromEntries(Object.entries(getAt(doc, setting.path) || {}).filter(([key]) => own.includes(key)));
      setAt(doc, setting.path, { ...kept, ...value });
    } else setAt(doc, setting.path, value);
    if (redraw || signature() !== before) draw();
    else touch(setting);
  };

  const touch = (setting) => {
    const row = rows.get(setting.path);
    if (row) row.classList.toggle("changed", isChanged(setting));
    drawBar();
    drawNav();
  };

  // ---- controls ----

  const control = (setting) => {
    const kind = setting.kind;
    const variable = setting.variable;
    const raw = getAt(doc, setting.path);
    const key = setting.path;
    const id = "set-" + setting.path.replace(/[^a-zA-Z0-9]+/g, "-");

    if (kind.type === "toggle") {
      let on;
      let odd = null;
      if (variable) {
        if (raw === undefined || raw === null) on = variable.unset === "on";
        else if (raw === variable.on) on = true;
        else if (raw === variable.off) on = false;
        else {
          on = !["", "0", "false", "off", "no"].includes(String(raw).toLowerCase());
          odd = String(raw);
        }
      } else on = raw === true;
      const input = h("input", { type: "checkbox", id, checked: on, "data-key": key, role: "switch", "aria-label": setting.label });
      input.addEventListener("change", () => {
        if (!variable) commit(setting, input.checked, true);
        // A switch put back to what the process does on its own is no longer stored at all.
        else if (input.checked === (variable.unset === "on")) commit(setting, undefined, true);
        else commit(setting, input.checked ? variable.on : variable.off, true);
      });
      return [odd ? h("span", { class: "faint mono", title: "The stored text is neither of this switch's two values. Changing the switch replaces it." }, odd) : null, h("span", { class: "muted", style: "font-size:12.5px" }, on ? "On" : "Off"), h("label", { class: "switch" }, input, h("span"))];
    }

    if (kind.type === "integer" || kind.type === "number") {
      const text = raw === undefined || raw === null ? "" : String(raw);
      const input = h("input", {
        class: "input num",
        id,
        type: "number",
        inputMode: kind.type === "integer" ? "numeric" : "decimal",
        step: kind.type === "integer" ? "1" : "any",
        value: text,
        "data-key": key,
        "aria-label": setting.label,
        placeholder: variable ? (variable.unset ? variable.unset + " (default)" : "default") : setting.optional ? "automatic" : "",
      });
      if (kind.min !== null && kind.min !== undefined) input.min = kind.min;
      if (kind.max !== null && kind.max !== undefined) input.max = kind.max;
      const read = () => {
        const entered = input.value.trim();
        errors.delete(key);
        input.classList.remove("invalid");
        if (entered === "") {
          if (variable) return commit(setting, undefined);
          if (setting.optional) return commit(setting, null);
          errors.set(key, `${setting.label} needs a value.`);
        } else {
          const number = Number(entered);
          if (!Number.isFinite(number) || (kind.type === "integer" && !Number.isInteger(number))) errors.set(key, `${setting.label} must be a ${kind.type === "integer" ? "whole " : ""}number.`);
          else if (kind.min !== null && kind.min !== undefined && number < kind.min) errors.set(key, `${setting.label} cannot be less than ${kind.min}.`);
          else if (kind.max !== null && kind.max !== undefined && number > kind.max) errors.set(key, `${setting.label} cannot be more than ${kind.max}.`);
          else return commit(setting, variable ? entered : number);
        }
        input.classList.add("invalid");
        input.title = errors.get(key);
        drawBar();
        return undefined;
      };
      input.addEventListener("input", read);
      return h("div", { class: "with-unit" }, input, kind.unit ? h("span", { class: "unit" }, kind.unit) : null);
    }

    if (kind.type === "text" || kind.type === "path") {
      const input = h("input", {
        class: "input" + (kind.type === "path" ? " mono" : ""),
        id,
        type: "text",
        spellcheck: false,
        autocomplete: "off",
        value: raw === undefined || raw === null ? "" : String(raw),
        placeholder: variable && variable.unset ? variable.unset + " (default)" : kind.placeholder || (setting.optional ? "automatic" : ""),
        "data-key": key,
        "aria-label": setting.label,
      });
      input.addEventListener("input", () => {
        const entered = input.value;
        if (entered === "" && variable) commit(setting, undefined);
        else if (entered === "" && setting.optional) commit(setting, null);
        else commit(setting, entered);
      });
      // What is relevant may hang on this text; settle it once the field is left.
      input.addEventListener("change", () => draw());
      return input;
    }

    if (kind.type === "choice") {
      const options = kind.options.map((option) => ({ value: option.value, label: option.label }));
      let current = raw === undefined || raw === null ? "" : String(raw);
      const unsetLabel = variable ? `Default${variable.unset ? " (" + ((kind.options.find((option) => option.value === variable.unset) || {}).label || variable.unset) + ")" : ""}` : "Automatic";
      const blank = variable || setting.optional;
      if (blank) options.unshift({ value: "\u0000", label: unsetLabel });
      if (current !== "" && !kind.options.some((option) => option.value === current)) options.push({ value: current, label: current + " (not a listed value)" });
      if (current === "" && blank) current = "\u0000";
      const node = select(options, current, (value) => {
        if (value === "\u0000") commit(setting, variable ? undefined : null, true);
        else commit(setting, value, true);
      }, setting.label);
      node.id = id;
      node.dataset.key = key;
      const picked = kind.options.find((option) => option.value === current);
      return h("div", { class: "stack grow", style: "gap:4px" }, node, picked && picked.help ? h("div", { class: "faint", style: "font-size:12px" }, picked.help) : null);
    }

    if (kind.type === "list") {
      const items = Array.isArray(raw) ? raw.slice() : [];
      const input = h("input", { class: "input", type: "text", placeholder: "Add a " + (kind.item || "value"), "data-key": key, "aria-label": "Add to " + setting.label, spellcheck: false });
      const add = () => {
        const entered = input.value.trim();
        if (!entered || items.includes(entered)) return;
        commit(setting, [...items, entered], true);
        const again = root.querySelector(`[data-key="${CSS.escape(key)}"]`);
        if (again) again.focus();
      };
      input.addEventListener("keydown", (event) => {
        if (event.key === "Enter") {
          event.preventDefault();
          add();
        }
      });
      return h(
        "div",
        null,
        items.length
          ? h("div", { class: "chips" }, items.map((item, index) => h("span", { class: "chip mono" }, item, h("button", { type: "button", "aria-label": "Remove " + item, onclick: () => commit(setting, items.filter((_, at) => at !== index), true) }, "×"))))
          : h("div", { class: "faint", style: "margin-bottom:8px;font-size:12.5px" }, "None."),
        h("div", { class: "row" }, input, h("button", { class: "btn", type: "button", onclick: add }, icon("plus"), "Add"))
      );
    }

    if (kind.type === "map") {
      const entries = Object.entries(valueOf(doc, setting) || {});
      const store = (list) => commit(setting, Object.fromEntries(list.filter(([name]) => name !== "")), false);
      const own = ownKeys(setting.path);
      const box = h("div");
      const drawRows = () => {
        clear(box);
        entries.forEach((entry, index) => {
          const name = h("input", { class: "input mono", type: "text", value: entry[0], placeholder: kind.key || "name", "aria-label": (kind.key || "name") + " " + (index + 1), spellcheck: false });
          const value = h("input", { class: "input mono", type: "text", value: textOf(entry[1]), placeholder: "value", "aria-label": "Value of " + (entry[0] || "entry " + (index + 1)), spellcheck: false });
          name.addEventListener("input", () => {
            entry[0] = name.value.trim();
            const taken = own.includes(entry[0]);
            name.classList.toggle("invalid", taken);
            name.title = taken ? "This one has its own setting above; change it there." : "";
            if (taken) errors.set(key, `“${entry[0]}” has its own setting; change it there.`);
            else errors.delete(key);
            store(entries.filter(([other]) => !own.includes(other)));
          });
          value.addEventListener("input", () => {
            entry[1] = value.value;
            store(entries);
          });
          put(box,
            h(
              "div",
              { class: "kv-edit" },
              name,
              value,
              h(
                "button",
                {
                  class: "btn ghost icon",
                  type: "button",
                  "aria-label": "Remove " + (entry[0] || "entry"),
                  onclick: () => {
                    entries.splice(index, 1);
                    errors.delete(key);
                    store(entries);
                    drawRows();
                  },
                },
                icon("x")
              )
            )
          );
        });
        if (!entries.length) put(box, h("div", { class: "faint", style: "margin-bottom:8px;font-size:12.5px" }, "None."));
        put(box,
          h(
            "button",
            {
              class: "btn sm",
              type: "button",
              onclick: () => {
                entries.push(["", ""]);
                drawRows();
                const inputs = box.querySelectorAll(".kv-edit input");
                if (inputs.length) inputs[inputs.length - 2].focus();
              },
            },
            icon("plus"),
            "Add a " + (kind.key || "name")
          )
        );
      };
      drawRows();
      return box;
    }

    if (kind.type === "nodes") {
      const nodes = Array.isArray(raw) ? cloneOf(raw) : [];
      const box = h("div");
      const store = () => commit(setting, cloneOf(nodes), false);
      const drawRows = () => {
        clear(box);
        if (nodes.length)
          put(box, h("div", { class: "node-edit faint", style: "font-size:12px;margin-bottom:4px" }, h("span", null, "Rank"), h("span", null, "SSH target"), h("span", null, "Address the group uses"), h("span", null, "This machine"), h("span")));
        nodes.forEach((node, index) => {
          const ssh = h("input", { class: "input mono", type: "text", value: node.ssh || "", placeholder: "user@host", "aria-label": `Rank ${index} SSH target`, spellcheck: false });
          const peer = h("input", { class: "input mono", type: "text", value: node.peer || "", placeholder: "address", "aria-label": `Rank ${index} group address`, spellcheck: false });
          const local = h("input", { type: "checkbox", checked: node.local === true, "aria-label": `Rank ${index} is this machine` });
          ssh.addEventListener("input", () => {
            node.ssh = ssh.value.trim();
            store();
          });
          peer.addEventListener("input", () => {
            node.peer = peer.value.trim();
            store();
          });
          local.addEventListener("change", () => {
            node.local = local.checked;
            store();
          });
          put(box,
            h(
              "div",
              { class: "node-edit" },
              h("span", { class: "badge", style: "justify-content:center" }, String(index)),
              ssh,
              peer,
              h("label", { class: "switch", title: "The lead runs this rank itself, without SSH" }, local, h("span")),
              h(
                "button",
                {
                  class: "btn ghost icon",
                  type: "button",
                  "aria-label": `Remove rank ${index}`,
                  onclick: () => {
                    nodes.splice(index, 1);
                    store();
                    drawRows();
                  },
                },
                icon("x")
              )
            )
          );
        });
        if (!nodes.length) put(box, h("div", { class: "faint", style: "margin-bottom:8px;font-size:12.5px" }, "No nodes yet."));
        put(box,
          h(
            "button",
            {
              class: "btn sm",
              type: "button",
              onclick: () => {
                nodes.push({ ssh: "", peer: "", local: false });
                store();
                drawRows();
              },
            },
            icon("plus"),
            "Add a node"
          )
        );
      };
      drawRows();
      return box;
    }
    return h("span", { class: "faint" }, "No control for this kind of value.");
  };

  const defaultOf = (setting) => (setting.variable ? undefined : valueOf(spec.defaults || {}, setting));
  const offDefault = (setting) => {
    if (setting.variable) return getAt(doc, setting.path) !== undefined;
    return spec.defaults && getAt(spec.defaults, setting.path) !== undefined && J(valueOf(doc, setting)) !== J(defaultOf(setting));
  };

  const row = (setting) => {
    const wide = ["list", "map", "nodes"].includes(setting.kind.type);
    const applies = APPLIES[setting.applies] || APPLIES.live;
    const meta = [applies.text, " Stored as ", h("code", null, setting.path), "."];
    const firstSentence = setting.help.split(/(?<=\.)\s/)[0];
    const reset = offDefault(setting)
      ? h(
          "button",
          {
            class: "linkish",
            type: "button",
            style: "font-size:12px",
            title: "Put this setting back to its default",
            onclick: () => {
              errors.delete(setting.path);
              commit(setting, setting.variable ? undefined : cloneOf(defaultOf(setting)), true);
            },
          },
          "Reset"
        )
      : null;
    const node = h(
      "div",
      { class: "set-row" + (wide ? " block" : "") + (setting.kind.type === "toggle" ? " toggle" : "") + (isChanged(setting) ? " changed" : "") },
      h(
        "div",
        null,
        h("div", { class: "set-label" }, h("span", null, setting.label), help(setting.label, setting.help, setting.advice, meta), setting.applies === "live" ? null : h("span", { class: "applies " + setting.applies, title: applies.text }, applies.label), reset),
        h("div", { class: "set-brief" }, firstSentence)
      ),
      h("div", { class: "set-control" }, control(setting))
    );
    rows.set(setting.path, node);
    return node;
  };

  const matches = (setting) => {
    if (!search) return true;
    const text = (setting.label + " " + setting.path + " " + setting.help + " " + setting.advice).toLowerCase();
    return search.split(/\s+/).every((word) => text.includes(word));
  };

  // ---- layout ----

  const nav = h("nav", { class: "settings-nav", "aria-label": "Sections" });
  const body = h("div");
  const searchBox = h("input", { class: "input", type: "search", placeholder: "Search settings", "aria-label": "Search settings", style: "max-width:320px" });
  searchBox.addEventListener("input", () => {
    search = searchBox.value.trim().toLowerCase();
    draw();
  });

  const drawNav = () => {
    clear(nav);
    for (const section of schema.sections) {
      const all = schema.settings.filter((setting) => setting.section === section.id);
      const visible = all.filter((setting) => relevant(setting) && matches(setting));
      if (!visible.length) continue;
      const changed = visible.filter(isChanged).length;
      put(nav,
        h(
          "button",
          {
            class: "nav-link",
            type: "button",
            onclick: () => {
              const target = document.getElementById("sec-" + section.id);
              if (target) target.scrollIntoView({ behavior: "smooth", block: "start" });
            },
          },
          h("span", { class: "truncate" }, section.title),
          h("span", { class: "n" + (changed ? " changed" : "") }, changed ? changed + " changed" : String(visible.length))
        )
      );
    }
  };

  const drawBar = () => {
    const changed = changedList();
    if (!bar) return;
    bar.hidden = changed.length === 0 && errors.size === 0;
    clear(bar);
    if (bar.hidden) return;
    const later = changed.filter((setting) => setting.applies !== "live");
    const problem = errors.size ? [...errors.values()][0] : null;
    put(bar,
      h(
        "div",
        { class: "grow" },
        h("b", null, changed.length === 1 ? "1 unsaved change" : changed.length + " unsaved changes"),
        problem
          ? h("div", { style: "color:var(--critical-text);font-size:12.5px" }, problem)
          : later.length
            ? h("div", { class: "muted", style: "font-size:12.5px" }, later.length === changed.length ? "Takes effect at the next launch or restart, not before." : `${later.length} of them wait for the next launch or restart.`)
            : h("div", { class: "muted", style: "font-size:12.5px" }, "Takes effect as soon as it is saved.")
      ),
      h(
        "button",
        {
          class: "btn",
          type: "button",
          onclick: () => {
            doc = cloneOf(saved);
            errors.clear();
            draw();
          },
        },
        "Discard"
      ),
      h(
        "button",
        {
          class: "btn primary",
          type: "button",
          disabled: errors.size > 0 || changed.length === 0,
          onclick: (event) =>
            act(event.currentTarget, async () => {
              const waits = changedList().filter((setting) => setting.applies !== "live");
              const reply = await spec.save(cloneOf(doc));
              saved = cloneOf(reply.values);
              doc = cloneOf(reply.values);
              if (reply.facts) facts = reply.facts;
              toast(waits.length ? "Saved. " + waits.map((setting) => setting.label).slice(0, 3).join(", ") + (waits.length > 3 ? " and others" : "") + (waits.length === 1 ? " waits" : " wait") + " for the next launch or restart." : "Saved.");
              draw();
            }),
        },
        "Save changes"
      )
    );
  };

  const draw = () => {
    const focusKey = document.activeElement && root.contains(document.activeElement) ? document.activeElement.dataset.key : null;
    rows.clear();
    clear(body);
    if (spec.intro) put(body, spec.intro);
    let listed = 0;
    const elsewhere = [];
    for (const section of schema.sections) {
      const all = schema.settings.filter((setting) => setting.section === section.id);
      const visible = all.filter((setting) => relevant(setting) && matches(setting));
      const hidden = all.filter((setting) => !relevant(setting) && matches(setting));
      if (!visible.length) {
        if (hidden.length) elsewhere.push({ section, hidden });
        continue;
      }
      listed += visible.length;
      const cardNode = h("section", { class: "card set-section", id: "sec-" + section.id }, h("header", null, h("h3", null, section.title), section.blurb ? h("p", null, section.blurb) : null), visible.map(row));
      if (hidden.length) put(cardNode, hiddenNote(section.id, hidden));
      put(body, cardNode);
    }
    if (elsewhere.length) {
      const count = elsewhere.reduce((sum, entry) => sum + entry.hidden.length, 0);
      const open = shown.has("*");
      put(body,
        h(
          "section",
          { class: "card set-section" },
          h(
            "div",
            { class: "set-hidden", style: "border-top:0" },
            `${count} more ${count === 1 ? "setting" : "settings"} in ${elsewhere.length === 1 ? "one other section does" : elsewhere.length + " other sections do"} not apply to this setup. `,
            toggleLink("*", open),
            open ? elsewhere.map((entry) => h("div", { style: "margin-top:10px" }, h("b", null, entry.section.title), reasonList(entry.hidden))) : null
          )
        )
      );
    }
    if (!listed && !elsewhere.length) put(body, emptyState("No setting matches", "Try another word, or clear the search."));
    drawNav();
    drawBar();
    if (focusKey) {
      const again = root.querySelector(`[data-key="${CSS.escape(focusKey)}"]`);
      if (again) again.focus();
    }
  };

  const toggleLink = (id, open) =>
    h(
      "button",
      {
        class: "linkish",
        type: "button",
        "aria-expanded": String(open),
        onclick: () => {
          if (shown.has(id)) shown.delete(id);
          else shown.add(id);
          draw();
        },
      },
      open ? "Hide the reasons" : "Show why"
    );

  const reasonList = (hidden) =>
    h(
      "ul",
      null,
      hidden.map((setting) => {
        const failing = (setting.when || []).filter((cond) => !condHolds(cond, doc, facts));
        return h("li", null, h("b", null, setting.label), ": ", failing.map(reason).join("; "), ".");
      })
    );

  const hiddenNote = (id, hidden) => {
    const open = shown.has(id);
    return h("div", { class: "set-hidden" }, `${hidden.length} ${hidden.length === 1 ? "setting is" : "settings are"} hidden here because ${hidden.length === 1 ? "it does" : "they do"} not apply right now. `, toggleLink(id, open), open ? reasonList(hidden) : null);
  };

  bar = h("div", { class: "savebar", hidden: true, role: "region", "aria-label": "Unsaved changes" });
  put(root, h("div", { class: "filters" }, searchBox, h("span", { class: "muted", style: "font-size:13px" }, "Every setting has a “?” that says what it is and what to set it to.")), h("div", { class: "settings" }, nav, h("div", null, body, bar)));
  draw();

  root.dirty = () => changedList().length > 0;
  return root;
}

// ---- the Settings page ----

async function pageSettings(view, rest) {
  const tab = rest[0] === "cluster" ? "cluster" : "console";
  view.title("Settings", tab === "console" ? "The console, its gateway and what it records" : "The cluster's configuration, kept on the lead");
  const tabs = h(
    "div",
    { class: "tabs", role: "tablist" },
    h("button", { role: "tab", "aria-selected": String(tab === "console"), onclick: () => go("settings/console") }, "Console and gateway"),
    h("button", { role: "tab", "aria-selected": String(tab === "cluster"), onclick: () => go("settings/cluster") }, "Cluster")
  );
  const box = h("div", null, emptyState("Loading", "Reading the settings."));
  put(view.body, tabs, box);
  let form = null;
  S.leave = () => (form && form.dirty() ? "There are unsaved settings on this page." : null);

  if (tab === "console") {
    const data = await api("/api/settings");
    const intro = h(
      "div",
      null,
      (data.problems || []).map((problem) => banner("warning", problem)),
      h("div", { class: "muted", style: "margin-bottom:14px;font-size:13px" }, "Kept in ", h("code", null, data.file), " on this server. Passwords and secrets are never typed here: the file names the files that hold them.")
    );
    form = settingsForm({
      schema: data.schema,
      values: data.values,
      defaults: data.defaults,
      facts: data.facts || [],
      intro,
      save: async (values) => {
        const reply = await api("/api/settings", { method: "PUT", body: values });
        for (const problem of reply.problems || []) toast(problem, "error");
        refreshSession();
        return { values: reply.values };
      },
    });
    put(clear(box), form);
    return;
  }

  if (!S.me.console.agent) {
    put(clear(box),
      card(null, null, emptyState("No lead agent is set", "The cluster's settings live on the lead node. Give this console the agent's address and secret file under Console and gateway, then come back.", h("button", { class: "btn primary", onclick: () => go("settings/console") }, "Open the console settings")))
    );
    return;
  }
  const [described, current] = await Promise.all([agent("/api/config/schema"), agent("/api/config")]);
  const intro = h(
    "div",
    null,
    current.load_error ? banner("critical", "The lead could not read its configuration file: ", current.load_error) : null,
    !current.exists ? banner("info", "The lead has no configuration file yet. Saving here writes one.") : null,
    h("div", { class: "muted", style: "margin-bottom:14px;font-size:13px" }, "Kept in ", h("code", null, current.path), " on the lead. Most of it takes effect the next time the model is launched; the page says so beside each setting.")
  );
  form = settingsForm({
    schema: described.schema,
    values: current.config,
    defaults: described.defaults,
    facts: described.facts || [],
    intro,
    save: async (values) => {
      const reply = await agent("/api/config", { method: "PUT", body: { config: values } });
      const again = await agent("/api/config/schema");
      return { values: reply.config, facts: again.facts || [] };
    },
  });
  put(clear(box), form);
}
