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

// Charts: stacked columns, lines, sparklines, segmented bars. Plain SVG.
// Marks carry the series color; every label is in a text color. Each chart has a legend when it
// has two or more series, a hover readout that lists every series, and a table view.

const SERIES = ["var(--series-1)", "var(--series-2)", "var(--series-3)", "var(--series-4)"];
const MUTED = "var(--series-muted)";
const CRITICAL = "var(--critical)";

let tipNode = null;

function showTip(x, y, title, rows) {
  if (!tipNode) {
    tipNode = h("div", { class: "tip", role: "status" });
    layer().append(tipNode);
  }
  put(clear(tipNode),
    h("div", { class: "tip-title" }, title),
    ...rows.map((row) => h("div", { class: "tip-row" }, row.color ? h("span", { class: "tip-key", style: "background:" + row.color }) : null, h("b", null, row.value), h("span", { class: "muted" }, row.label)))
  );
  tipNode.hidden = false;
  const size = tipNode.getBoundingClientRect();
  let left = x + 14;
  if (left + size.width > window.innerWidth - 8) left = x - size.width - 14;
  let top = y - size.height / 2;
  top = Math.min(Math.max(8, top), window.innerHeight - size.height - 8);
  tipNode.style.left = Math.max(8, left) + "px";
  tipNode.style.top = top + "px";
}

function hideTip() {
  if (tipNode) tipNode.hidden = true;
}

/** Round axis steps that cover `max`. */
function niceTicks(max, count = 4, binary = false) {
  if (!(max > 0)) return [0, 1];
  if (binary && max >= 1024) {
    // Byte axes step in whole binary units (1, 2, 4, 5, 8... GiB), so their labels are round.
    const unit = Math.pow(1024, Math.min(4, Math.floor(Math.log(max) / Math.log(1024))));
    return niceTicks(max / unit, count).map((tick) => tick * unit);
  }
  const rough = max / count;
  const power = Math.pow(10, Math.floor(Math.log10(rough)));
  const step = [1, 2, 2.5, 5, 10].map((m) => m * power).find((m) => m >= rough) || 10 * power;
  const ticks = [];
  for (let value = 0; value < max + step * 0.999; value += step) ticks.push(Number(value.toPrecision(12)));
  return ticks;
}

function timeLabel(ms, spanMs) {
  const date = new Date(ms);
  if (spanMs <= 36 * 3600 * 1000) return date.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
  return date.toLocaleDateString([], { month: "short", day: "numeric" });
}

function bucketLabel(ms, bucketSecs) {
  const date = new Date(ms);
  if (bucketSecs >= 86400) return date.toLocaleDateString([], { weekday: "short", month: "short", day: "numeric" });
  return date.toLocaleString([], { month: "short", day: "numeric", hour: "2-digit", minute: "2-digit" });
}

/**
 * Fills the buckets of a range: `points` are `{ t, ... }` with `t` a bucket's start in
 * milliseconds; a bucket nothing fell in is `null`.
 */
function buckets(points, range) {
  const step = range.bucket_secs * 1000;
  const first = Math.floor(range.from_ms / step) * step;
  const byTime = new Map(points.map((point) => [point.t, point]));
  const out = [];
  for (let t = first; t < range.to_ms; t += step) out.push({ t, point: byTime.get(t) || null });
  return out;
}

/**
 * A time chart. `spec`:
 *   kind      "columns" (stacked, an empty bucket is zero) or "lines" (an empty bucket is a gap)
 *   series    [{ label, color, value(point) }]
 *   points    rows with `t`
 *   range     { from_ms, to_ms, bucket_secs }
 *   format    how a value reads in the axis, the readout and the table
 *   total     a label for the stack's sum in the readout, when it means something
 */
function timeChart(spec) {
  const root = h("div", { class: "chart" });
  const slots = buckets(spec.points, spec.range);
  const values = slots.map((slot) => spec.series.map((series) => (slot.point ? series.value(slot.point) : null)));
  const format = spec.format || F.compact;
  const span = spec.range.to_ms - spec.range.from_ms;
  const height = spec.height || 210;
  let focused = -1;

  const draw = () => {
    const width = Math.max(280, root.clientWidth || 600);
    const pad = { left: 46, right: 10, top: 8, bottom: 22 };
    const plotW = width - pad.left - pad.right;
    const plotH = height - pad.top - pad.bottom;
    let max = 0;
    for (const row of values) {
      const numbers = row.filter((value) => value !== null && value !== undefined).map(Number);
      const top = spec.kind === "columns" ? numbers.reduce((sum, value) => sum + value, 0) : Math.max(0, ...numbers);
      if (top > max) max = top;
    }
    // A chart of a quantity against its limit draws up to the limit, so the room left is visible.
    if (spec.ceiling > max) max = spec.ceiling;
    const ticks = niceTicks(max, 4, spec.binary === true);
    const top = ticks[ticks.length - 1];
    const y = (value) => pad.top + plotH - (value / top) * plotH;
    const slotW = plotW / Math.max(1, slots.length);
    const x = (index) => pad.left + slotW * (index + 0.5);

    const svg = s("svg", { viewBox: `0 0 ${width} ${height}`, height, role: "img", tabindex: 0, "aria-label": spec.label || "Chart" });
    for (const tick of ticks) {
      put(svg, s("line", { class: tick === 0 ? "baseline" : "gridline", x1: pad.left, x2: width - pad.right, y1: y(tick), y2: y(tick) }));
      put(svg, s("text", { x: pad.left - 8, y: y(tick) + 4, "text-anchor": "end" }, format(tick)));
    }
    const labels = Math.max(2, Math.min(6, Math.floor(plotW / 110)));
    for (let i = 0; i < labels; i += 1) {
      const index = Math.round(((slots.length - 1) * i) / Math.max(1, labels - 1));
      if (!slots[index]) continue;
      const anchor = i === 0 ? "start" : i === labels - 1 ? "end" : "middle";
      const at = i === 0 ? pad.left : i === labels - 1 ? width - pad.right : x(index);
      put(svg, s("text", { x: at, y: height - 5, "text-anchor": anchor }, timeLabel(slots[index].t, span)));
    }
    const band = s("rect", { class: "band", y: pad.top, height: plotH, width: Math.max(2, slotW), visibility: "hidden" });
    const cross = s("line", { class: "cross", y1: pad.top, y2: pad.top + plotH, visibility: "hidden" });
    put(svg, spec.kind === "columns" ? band : cross);

    const dots = [];
    if (spec.kind === "columns") {
      const gap = slotW >= 6 ? 2 : slotW >= 3 ? 1 : 0;
      const barW = Math.max(1, Math.min(24, slotW - gap));
      values.forEach((row, index) => {
        let base = 0;
        const present = row.map((value, order) => ({ value: Number(value) || 0, order })).filter((part) => part.value > 0);
        present.forEach((part, position) => {
          const y0 = y(base);
          const y1 = y(base + part.value);
          base += part.value;
          const last = position === present.length - 1;
          // The 2px surface gap between stacked segments, where the segment is tall enough.
          const trim = !last && y0 - y1 > 3 ? 2 : 0;
          const heightPx = Math.max(0.5, y0 - y1 - trim);
          const radius = last ? Math.min(4, barW / 2, heightPx) : 0;
          const left = x(index) - barW / 2;
          const topY = y1 + trim;
          const d = `M${left},${topY + heightPx} V${topY + radius} Q${left},${topY} ${left + radius},${topY} H${left + barW - radius} Q${left + barW},${topY} ${left + barW},${topY + radius} V${topY + heightPx} Z`;
          put(svg, s("path", { d, fill: spec.series[part.order].color }));
        });
      });
    } else {
      spec.series.forEach((series, order) => {
        let d = "";
        let pen = false;
        values.forEach((row, index) => {
          const value = row[order];
          if (value === null || value === undefined) {
            pen = false;
            return;
          }
          d += (pen ? "L" : "M") + x(index).toFixed(1) + "," + y(Number(value)).toFixed(1);
          pen = true;
        });
        if (d) put(svg, s("path", { d, fill: "none", stroke: series.color, "stroke-width": 2, "stroke-linejoin": "round", "stroke-linecap": "round" }));
        // A lone point between two gaps has no line to show it; mark every isolated point.
        values.forEach((row, index) => {
          const alone = row[order] !== null && row[order] !== undefined && (values[index - 1] || [])[order] == null && (values[index + 1] || [])[order] == null;
          if (alone) put(svg, s("circle", { cx: x(index), cy: y(Number(row[order])), r: 2.5, fill: series.color }));
        });
        const dot = s("circle", { r: 4, fill: series.color, stroke: "var(--surface)", "stroke-width": 2, visibility: "hidden" });
        dots.push(dot);
      });
      for (const dot of dots) put(svg, dot);
    }

    const point = (index, clientX, clientY) => {
      if (index < 0 || index >= slots.length) return;
      focused = index;
      const row = values[index];
      if (spec.kind === "columns") {
        band.setAttribute("x", pad.left + slotW * index);
        band.setAttribute("visibility", "visible");
      } else {
        cross.setAttribute("x1", x(index));
        cross.setAttribute("x2", x(index));
        cross.setAttribute("visibility", "visible");
        dots.forEach((dot, order) => {
          const value = row[order];
          if (value === null || value === undefined) dot.setAttribute("visibility", "hidden");
          else {
            dot.setAttribute("cx", x(index));
            dot.setAttribute("cy", y(Number(value)));
            dot.setAttribute("visibility", "visible");
          }
        });
      }
      const rows = spec.series.map((series, order) => ({ color: series.color, label: series.label, value: row[order] === null || row[order] === undefined ? "–" : format(row[order]) }));
      if (spec.total && spec.series.length > 1) rows.push({ label: spec.total, value: format(row.reduce((sum, value) => sum + (Number(value) || 0), 0)) });
      const box = svg.getBoundingClientRect();
      const px = clientX === undefined ? box.left + (x(index) / width) * box.width : clientX;
      const py = clientY === undefined ? box.top + box.height / 2 : clientY;
      showTip(px, py, bucketLabel(slots[index].t, spec.range.bucket_secs), rows);
    };
    const leave = () => {
      band.setAttribute("visibility", "hidden");
      cross.setAttribute("visibility", "hidden");
      for (const dot of dots) dot.setAttribute("visibility", "hidden");
      hideTip();
    };
    const hit = s("rect", { x: pad.left, y: pad.top, width: plotW, height: plotH, fill: "transparent" });
    hit.addEventListener("pointermove", (event) => {
      const box = svg.getBoundingClientRect();
      const inside = ((event.clientX - box.left) / box.width) * width - pad.left;
      point(Math.min(slots.length - 1, Math.max(0, Math.floor(inside / slotW))), event.clientX, event.clientY);
    });
    hit.addEventListener("pointerleave", leave);
    svg.addEventListener("keydown", (event) => {
      if (event.key === "ArrowRight" || event.key === "ArrowLeft") {
        event.preventDefault();
        const start = focused < 0 ? slots.length - 1 : focused + (event.key === "ArrowRight" ? 1 : -1);
        point(Math.min(slots.length - 1, Math.max(0, start)));
      } else if (event.key === "Escape") leave();
    });
    svg.addEventListener("blur", leave);
    put(svg, hit);
    put(clear(root), svg);
  };

  let timer = null;
  let lastWidth = 0;
  new ResizeObserver(() => {
    if (!root.isConnected || root.clientWidth === lastWidth) return;
    lastWidth = root.clientWidth;
    clearTimeout(timer);
    timer = setTimeout(draw, 60);
  }).observe(root);
  requestAnimationFrame(draw);

  root.tableView = () =>
    h(
      "div",
      { class: "table-wrap", style: "max-height:260px;overflow:auto" },
      h(
        "table",
        { class: "table" },
        h("thead", null, h("tr", null, h("th", { scope: "col" }, "Time"), spec.series.map((series) => h("th", { class: "num", scope: "col" }, series.label)))),
        h(
          "tbody",
          null,
          slots
            .map((slot, index) => ({ slot, row: values[index] }))
            .filter((entry) => entry.slot.point)
            .reverse()
            .map((entry) => h("tr", null, h("td", null, bucketLabel(entry.slot.t, spec.range.bucket_secs)), entry.row.map((value) => h("td", { class: "num" }, value === null || value === undefined ? "–" : format(value)))))
        )
      )
    );
  return root;
}

function legend(series, lines) {
  return h("div", { class: "legend" }, series.map((item) => h("span", { class: "key" }, h("span", { class: "swatch" + (lines ? " line" : ""), style: "background:" + item.color }), item.label)));
}

/** A chart in a card: its legend, the plot and a switch to the same numbers as a table. */
function chartCard(title, sub, spec, tip) {
  const hasData = spec.points.some((point) => spec.series.some((series) => series.value(point) !== null && series.value(point) !== undefined));
  const body = h("div", { class: "stack" });
  let asTable = false;
  let chart = null;
  const toggle = h("button", { class: "btn ghost icon sm", type: "button", "aria-label": "Show as a table", title: "Show as a table" }, icon("table"));
  const fill = () => {
    clear(body);
    if (!hasData) {
      put(body, emptyState("Nothing in this range", spec.empty || "No calls were recorded for this period."));
      return;
    }
    if (spec.series.length > 1) put(body, legend(spec.series, spec.kind === "lines"));
    if (!chart) chart = timeChart(spec);
    put(body, asTable ? chart.tableView() : chart);
  };
  toggle.addEventListener("click", () => {
    asTable = !asTable;
    put(clear(toggle), icon(asTable ? "chart" : "table"));
    toggle.title = asTable ? "Show as a chart" : "Show as a table";
    toggle.setAttribute("aria-label", toggle.title);
    fill();
  });
  fill();
  const titleNode = tip ? [title, " ", tip] : title;
  return h(
    "section",
    { class: "card" },
    h("div", { class: "card-head" }, h("div", { class: "grow" }, h("h3", { class: "row", style: "gap:6px" }, titleNode), sub ? h("div", { class: "sub" }, sub) : null), hasData ? toggle : null),
    h("div", { class: "card-body" }, body)
  );
}

/** A tile's trend: the recent values as a thin line, the last one marked. */
function sparkline(series, width = 84, height = 24) {
  // A tile's trend is read at a glance: at most thirty points, each the mean of its stretch.
  let numbers = series;
  if (series.length > 30) {
    const size = Math.ceil(series.length / 30);
    numbers = [];
    for (let at = 0; at < series.length; at += size) {
      const part = series.slice(at, at + size).filter((value) => value !== null && value !== undefined);
      numbers.push(part.length ? part.reduce((sum, value) => sum + value, 0) / part.length : null);
    }
  }
  const present = numbers.filter((value) => value !== null && value !== undefined);
  if (present.length < 2) return null;
  const max = Math.max(...present, 1e-9);
  const min = Math.min(...present, 0);
  const x = (index) => 2 + ((width - 4) * index) / (numbers.length - 1);
  const y = (value) => height - 3 - ((height - 6) * (value - min)) / (max - min || 1);
  let d = "";
  let pen = false;
  let last = null;
  numbers.forEach((value, index) => {
    // An interval with no calls has no rate or share. The tile's line runs on to the next reading instead of
    // breaking into specks; the full chart below it keeps the gap.
    if (value === null || value === undefined) return;
    d += (pen ? "L" : "M") + x(index).toFixed(1) + "," + y(value).toFixed(1);
    pen = true;
    last = [x(index), y(value)];
  });
  return s(
    "svg",
    { class: "spark", width, height, viewBox: `0 0 ${width} ${height}`, "aria-hidden": "true" },
    s("path", { d, fill: "none", stroke: MUTED, "stroke-width": 1.5, "stroke-linejoin": "round", "stroke-linecap": "round" }),
    last ? s("circle", { cx: last[0], cy: last[1], r: 2.5, fill: "var(--series-1)" }) : null
  );
}

/**
 * One whole split into parts, with each part's share printed on it where it fits and a legend
 * of names. `parts` are `{ label, value, color, darkInk }`.
 */
function segmentedBar(parts, format) {
  const total = parts.reduce((sum, part) => sum + (Number(part.value) || 0), 0);
  if (!(total > 0)) return null;
  const bar = h("div", { class: "segbar", role: "img", "aria-label": parts.map((part) => `${part.label}: ${format(part.value)} (${F.pct(part.value / total)})`).join(", ") });
  for (const part of parts) {
    if (!(part.value > 0)) continue;
    const text = F.pct(part.value / total);
    const node = h("div", { class: part.darkInk ? "dark-ink" : "", style: `flex:${part.value} 1 0;background:${part.color}`, tabIndex: 0 });
    const describe = (event) => {
      const box = node.getBoundingClientRect();
      showTip(event && event.clientX ? event.clientX : box.left + box.width / 2, event && event.clientY ? event.clientY : box.bottom + 20, part.label, [{ color: part.color, label: "of " + format(total), value: format(part.value) + " · " + text }]);
    };
    node.addEventListener("pointermove", describe);
    node.addEventListener("pointerleave", hideTip);
    node.addEventListener("focus", () => describe(null));
    node.addEventListener("blur", hideTip);
    put(bar, node);
    // The share is printed only where it fits with room to spare.
    requestAnimationFrame(() => {
      if (node.clientWidth >= text.length * 7.5 + 18) node.textContent = text;
    });
  }
  return h("div", { class: "stack", style: "gap:10px" }, bar, legend(parts.filter((part) => part.value > 0)));
}

/** A thin split for a table row, beside the figures it stands for. */
function thinSplit(parts) {
  const total = parts.reduce((sum, part) => sum + (Number(part.value) || 0), 0);
  if (!(total > 0)) return h("span", { class: "faint" }, "–");
  return h("div", { class: "thin-seg", title: parts.filter((part) => part.value > 0).map((part) => `${part.label} ${F.compact(part.value)}`).join(" · ") }, parts.filter((part) => part.value > 0).map((part) => h("i", { style: `flex:${part.value} 1 0;background:${part.color}` })));
}

/** A headline figure: label, value, an optional change against the period before, a trend. */
function kpi({ label, value, unit, tip, delta, foot, trend }) {
  let change = null;
  if (delta && delta.before > 0 && delta.now !== null && delta.now !== undefined) {
    const ratio = (delta.now - delta.before) / delta.before;
    if (Math.abs(ratio) >= 0.005) {
      const up = ratio > 0;
      const good = delta.neutral ? "" : up === delta.upIsGood ? " good" : " bad";
      change = h("span", { class: "delta" + good }, (up ? "▲ " : "▼ ") + Math.abs(ratio * 100).toFixed(Math.abs(ratio) < 0.1 ? 1 : 0) + "%");
    }
  }
  return h(
    "div",
    { class: "card kpi" },
    h("div", { class: "k-label" }, label, tip || null),
    h("div", { class: "row", style: "gap:8px;align-items:flex-end" }, h("div", { class: "k-value grow" }, value, unit ? h("small", null, unit) : null), trend ? sparkline(trend) : null),
    h("div", { class: "k-foot" }, change ? h("span", { class: "nowrap", title: "Against the period just before this one" }, change, " vs before") : null, foot ? h("span", { class: "truncate", title: foot }, change ? "· " + foot : foot) : null)
  );
}
