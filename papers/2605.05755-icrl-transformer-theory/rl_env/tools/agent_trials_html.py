"""Interactive page of the frontier-agent trials: every trial on one time axis, and the cost as it adds up.

    python3 -I rl_env/tools/agent_trials_html.py [--out rl_env/results/agent_trials.html]

Reads validation/agent_trials.json (from tools/agent_trials_table.py) and writes one self-contained HTML file:
no network, no external script. Top: one lane per model, one bar per trial from its start to its end (solid: the
agent working; light: container start-up and the separate verifier). Bottom: the cost of the finished trials
over the same time axis. Hover or keyboard focus gives each trial's reward, times, tokens, turns and cost; the
model buttons filter everything; a table view holds every value.
"""

import argparse
import json
from pathlib import Path

RL_ENV = Path(__file__).resolve().parents[1]
FIELDS = ("job", "model", "task", "algorithm", "normalization", "next_features", "reward", "cost_usd", "input_tokens",
          "cached_tokens", "output_tokens", "agent_seconds", "trial_seconds", "turns", "public_scorer_runs",
          "exception", "trial_started_at", "trial_finished_at", "agent_started_at", "agent_finished_at")

PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Frontier agents on the construction tasks (arXiv 2605.05755)</title>
<style>
:root { color-scheme: light; --surface:#ffffff; --card:#ffffff; --ink:#191919; --ink2:#666666; --grid:#e7e7e7;
  --axis:#c2c2c2; --wash:#f4f4f4; --s1:#257de0; --s2:#f47230; --s3:#00b894; }
@media (prefers-color-scheme: dark) { :root { color-scheme: dark; --surface:#191919; --card:#1f1f1f; --ink:#efefef;
  --ink2:#9c9c9c; --grid:#303030; --axis:#474747; --wash:#2a2a2a; --s1:#338ced; --s2:#e76624; --s3:#00a888; } }
* { box-sizing: border-box; }
body { margin:0; background:var(--surface); color:var(--ink);
  font:14px/1.45 system-ui, -apple-system, "Segoe UI", Roboto, sans-serif; }
main { max-width:1080px; margin:0 auto; padding:28px 16px 56px; }
h1 { font-size:22px; margin:0 0 4px; font-weight:600; }
h2 { font-size:15px; margin:0; font-weight:600; }
p { margin:4px 0; }
.sub, figcaption p, .note { color:var(--ink2); }
.filters { display:flex; flex-wrap:wrap; gap:8px; align-items:center; margin:18px 0 14px; }
.filters .label { color:var(--ink2); margin-right:4px; }
.chip { display:inline-flex; align-items:center; gap:8px; padding:5px 12px; border:1px solid var(--axis);
  border-radius:999px; background:var(--card); color:var(--ink); font:inherit; cursor:pointer; }
.chip[aria-pressed="false"] { color:var(--ink2); border-style:dashed; }
.chip[aria-pressed="false"] svg { opacity:.35; }
.chip:focus-visible, .hit:focus-visible, button:focus-visible { outline:2px solid var(--ink); outline-offset:2px; }
figure { margin:0 0 18px; padding:16px 16px 10px; background:var(--card); border:1px solid var(--grid); border-radius:10px; }
figcaption { margin-bottom:8px; display:flex; justify-content:space-between; gap:12px; align-items:flex-start; }
.chart { width:100%; }
svg text { fill:var(--ink2); font-size:12px; font-variant-numeric:tabular-nums; }
svg text.ink { fill:var(--ink); }
table { border-collapse:collapse; width:100%; font-size:13px; font-variant-numeric:tabular-nums; }
th, td { text-align:right; padding:5px 8px; border-bottom:1px solid var(--grid); white-space:nowrap; }
th { color:var(--ink2); font-weight:500; }
th:first-child, td:first-child, td.l, th.l { text-align:left; }
.key { display:inline-block; width:14px; height:2px; vertical-align:middle; margin-right:8px; border-radius:1px; }
.scroll { overflow-x:auto; }
button.toggle { font:inherit; color:var(--ink); background:var(--card); border:1px solid var(--axis); border-radius:6px;
  padding:4px 10px; cursor:pointer; }
#tip { position:fixed; z-index:10; pointer-events:none; background:var(--card); color:var(--ink);
  border:1px solid var(--axis); border-radius:8px; padding:8px 10px; box-shadow:0 4px 14px rgba(0,0,0,.14);
  font-size:12.5px; min-width:220px; max-width:320px; }
#tip .head { font-weight:600; margin-bottom:4px; }
#tip .row { display:flex; justify-content:space-between; gap:14px; }
#tip .row b { font-weight:600; }
#tip .row span { color:var(--ink2); }
.empty { color:var(--ink2); padding:24px 0; text-align:center; }
</style>
</head>
<body>
<main>
  <header>
    <h1>Frontier agents on the construction tasks</h1>
    <p class="sub" id="sub"></p>
  </header>
  <div class="filters" role="group" aria-label="Models shown">
    <span class="label">Models</span>
    <span id="chips"></span>
  </div>
  <figure>
    <figcaption><div><h2>Per model</h2><p>Medians are over the model's trials.</p></div></figcaption>
    <div class="scroll"><table id="summary"></table></div>
  </figure>
  <figure>
    <figcaption><div><h2>Every trial on one time axis</h2>
      <p>One lane per model, one bar per trial. Solid: the agent working. Light: container start-up and the separate
      verifier. Time is UTC on the day of the run.</p></div></figcaption>
    <div class="chart" id="timeline"></div>
  </figure>
  <figure>
    <figcaption><div><h2>Cost as it adds up</h2>
      <p>Harbor's cost per trial (LiteLLM prices), added when the trial ends. subq-savant-1.4 has no LiteLLM price (its
      API is free in preview), so it has no line.</p></div></figcaption>
    <div class="chart" id="cost"></div>
  </figure>
  <figure>
    <figcaption><div><h2>Per trial</h2><p>Every value in the charts, one row per trial.</p></div>
      <button class="toggle" id="tbl-toggle" aria-expanded="false" aria-controls="tbl">Show table</button></figcaption>
    <div class="scroll" id="tbl" hidden></div>
  </figure>
  <p class="note">Plan, settings and reading: <code>rl_env/README.md</code>, section "Frontier agents on the Harbor tasks", in
  the project repository. Generated by <code>rl_env/tools/agent_trials_html.py</code> from the saved Harbor jobs.</p>
  <div id="tip" role="tooltip" hidden></div>
</main>
<script type="application/json" id="data">__DATA__</script>
<script>
"use strict";
const DATA = JSON.parse(document.getElementById("data").textContent);
const MODELS = [
  {id: "anthropic/claude-opus-5-5", name: "claude-opus-5-5", v: "--s1", shape: "circle"},
  {id: "openai/gpt-6.2-astra", name: "gpt-6.2-astra", v: "--s2", shape: "square"},
  {id: "subq/subq-savant-1.4", name: "subq-savant-1.4", v: "--s3", shape: "triangle"},
].filter(m => DATA.some(r => r.model === m.id));
const shown = new Set(MODELS.map(m => m.id));
const NS = "http://www.w3.org/2000/svg";
const ms = s => Date.parse(s);
const T0 = Math.min(...DATA.map(r => ms(r.trial_started_at)));
const T1 = Math.max(...DATA.map(r => ms(r.trial_finished_at)));
const color = m => getComputedStyle(document.documentElement).getPropertyValue(m.v).trim();
const model = id => MODELS.find(m => m.id === id);
const fmtInt = x => x == null ? "–" : Math.round(x).toLocaleString("en-US");
const fmtUsd = x => x == null ? "–" : "$" + x.toFixed(x < 1 ? 3 : 2);
const fmtSec = x => x == null ? "–" : x < 90 ? Math.round(x) + " s" : Math.floor(x / 60) + " min " + Math.round(x % 60) + " s";
const clock = t => new Date(t).toISOString().slice(11, 16);
const median = a => { const s = a.filter(x => x != null).sort((p, q) => p - q); if (!s.length) return null;
  const k = Math.floor(s.length / 2); return s.length % 2 ? s[k] : (s[k - 1] + s[k]) / 2; };
const setting = r => `${r.algorithm}, ${r.normalization}, ${r.next_features}`;

function el(tag, attrs, parent) {
  const e = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs || {})) e.setAttribute(k, v);
  if (parent) parent.appendChild(e);
  return e;
}
function text(parent, x, y, s, attrs) { const t = el("text", Object.assign({x, y}, attrs || {}), parent); t.textContent = s; return t; }
function shapeSvg(m, size) {
  const s = document.createElementNS(NS, "svg");
  s.setAttribute("width", size); s.setAttribute("height", size); s.setAttribute("aria-hidden", "true");
  drawShape(s, m, size / 2, size / 2, size / 2 - 1);
  return s;
}
function drawShape(parent, m, cx, cy, r) {
  const fill = color(m);
  if (m.shape === "circle") return el("circle", {cx, cy, r, fill}, parent);
  if (m.shape === "square") return el("rect", {x: cx - r * .9, y: cy - r * .9, width: r * 1.8, height: r * 1.8, rx: 1.5, fill}, parent);
  return el("path", {d: `M${cx},${cy - r} L${cx + r},${cy + r * .8} L${cx - r},${cy + r * .8} Z`, fill}, parent);
}

// tooltip ---------------------------------------------------------------
const tip = document.getElementById("tip");
function showTip(rows, head, key, x, y) {
  tip.replaceChildren();
  const h = document.createElement("div"); h.className = "head";
  if (key) { const k = document.createElement("span"); k.className = "key"; k.style.background = key; h.appendChild(k); }
  h.appendChild(document.createTextNode(head)); tip.appendChild(h);
  for (const [label, value] of rows) {
    const r = document.createElement("div"); r.className = "row";
    const a = document.createElement("span"); a.textContent = label;
    const b = document.createElement("b"); b.textContent = value;
    r.append(a, b); tip.appendChild(r);
  }
  tip.hidden = false;
  const w = tip.offsetWidth, hgt = tip.offsetHeight;
  let left = x + 14, top = y + 14;
  if (left + w > window.innerWidth - 8) left = x - w - 14;
  if (top + hgt > window.innerHeight - 8) top = y - hgt - 14;
  tip.style.left = Math.max(8, left) + "px"; tip.style.top = Math.max(8, top) + "px";
}
function hideTip() { tip.hidden = true; }
function trialRows(r) {
  return [
    ["setting", setting(r)],
    ["reward", r.reward == null ? "–" : r.reward.toFixed(3)],
    ["agent time", fmtSec(r.agent_seconds)],
    ["whole trial", fmtSec(r.trial_seconds)],
    ["input tokens", fmtInt(r.input_tokens) + (r.cached_tokens ? ` (${fmtInt(r.cached_tokens)} cached)` : "")],
    ["output tokens", fmtInt(r.output_tokens)],
    ["turns", String(r.turns)],
    ["public scorer runs", String(r.public_scorer_runs)],
    ["cost", r.cost_usd == null ? "no price (free preview)" : fmtUsd(r.cost_usd)],
    ["ran", clock(ms(r.trial_started_at)) + "–" + clock(ms(r.trial_finished_at)) + " UTC"],
  ].concat(r.exception ? [["error", r.exception]] : []);
}

// axis helpers ----------------------------------------------------------
function timeTicks(t0, t1, px) {
  const steps = [1, 2, 5, 10, 15, 20, 30, 60, 120].map(x => x * 60000);
  const want = Math.max(3, Math.floor(px / 90));
  const step = steps.find(s => (t1 - t0) / s <= want) || steps[steps.length - 1];
  const out = []; for (let t = Math.ceil(t0 / step) * step; t <= t1; t += step) out.push(t);
  return out;
}
function niceMax(v) {
  if (v <= 0) return 1;
  const p = Math.pow(10, Math.floor(Math.log10(v))), n = v / p;
  return (n <= 1 ? 1 : n <= 2 ? 2 : n <= 2.5 ? 2.5 : n <= 5 ? 5 : 10) * p;
}

// filters, summary, table -----------------------------------------------
function renderChips() {
  const box = document.getElementById("chips"); box.replaceChildren();
  for (const m of MODELS) {
    const b = document.createElement("button"); b.className = "chip"; b.type = "button";
    b.setAttribute("aria-pressed", shown.has(m.id) ? "true" : "false");
    b.appendChild(shapeSvg(m, 12));
    const n = DATA.filter(r => r.model === m.id).length;
    b.appendChild(document.createTextNode(`${m.name} (${n})`));
    b.addEventListener("click", () => {
      if (shown.has(m.id) && shown.size === 1) return;   // keep at least one model
      shown.has(m.id) ? shown.delete(m.id) : shown.add(m.id);
      renderAll();
    });
    box.appendChild(b); box.appendChild(document.createTextNode(" "));
  }
}
function cell(tr, s, cls, tag) { const c = document.createElement(tag || "td"); c.textContent = s; if (cls) c.className = cls; tr.appendChild(c); return c; }
function renderSummary() {
  const t = document.getElementById("summary"); t.replaceChildren();
  const hr = document.createElement("tr");
  ["model", "trials", "reward 1.0", "mean reward", "total cost", "median agent time", "median input tokens",
   "median output tokens", "median turns"].forEach(h => cell(hr, h, null, "th"));
  t.appendChild(hr);
  for (const m of MODELS.filter(m => shown.has(m.id))) {
    const rs = DATA.filter(r => r.model === m.id), tr = document.createElement("tr");
    const c = cell(tr, ""); const k = document.createElement("span"); k.className = "key"; k.style.background = color(m);
    c.append(k, document.createTextNode(m.name));
    const costs = rs.map(r => r.cost_usd).filter(x => x != null);
    cell(tr, String(rs.length));
    cell(tr, `${rs.filter(r => r.reward === 1).length} of ${rs.length}`);
    cell(tr, (rs.reduce((a, r) => a + (r.reward || 0), 0) / rs.length).toFixed(3));
    cell(tr, costs.length ? fmtUsd(costs.reduce((a, b) => a + b, 0)) : "no price");
    cell(tr, fmtSec(median(rs.map(r => r.agent_seconds))));
    cell(tr, fmtInt(median(rs.map(r => r.input_tokens))));
    cell(tr, fmtInt(median(rs.map(r => r.output_tokens))));
    cell(tr, String(median(rs.map(r => r.turns))));
    t.appendChild(tr);
  }
}
function renderTable() {
  const box = document.getElementById("tbl"); box.replaceChildren();
  const t = document.createElement("table"), hr = document.createElement("tr");
  ["model", "task", "setting", "reward", "agent time (s)", "trial (s)", "input tokens", "cached", "output tokens",
   "turns", "scorer runs", "cost (USD)", "start (UTC)"].forEach((h, i) => cell(hr, h, i < 3 ? "l" : null, "th"));
  t.appendChild(hr);
  for (const r of DATA.filter(r => shown.has(r.model))) {
    const tr = document.createElement("tr");
    cell(tr, model(r.model).name, "l"); cell(tr, r.task, "l"); cell(tr, setting(r), "l");
    cell(tr, r.reward == null ? "–" : r.reward.toFixed(3));
    cell(tr, r.agent_seconds == null ? "–" : r.agent_seconds.toFixed(0));
    cell(tr, r.trial_seconds == null ? "–" : r.trial_seconds.toFixed(0));
    cell(tr, fmtInt(r.input_tokens)); cell(tr, fmtInt(r.cached_tokens)); cell(tr, fmtInt(r.output_tokens));
    cell(tr, String(r.turns)); cell(tr, String(r.public_scorer_runs));
    cell(tr, r.cost_usd == null ? "–" : r.cost_usd.toFixed(3));
    cell(tr, new Date(ms(r.trial_started_at)).toISOString().slice(11, 19));
    t.appendChild(tr);
  }
  box.appendChild(t);
}

// timeline ----------------------------------------------------------------
function renderTimeline() {
  const box = document.getElementById("timeline"); box.replaceChildren();
  const W = box.clientWidth, narrow = W < 560;
  const L = narrow ? 104 : 150, R = 12, laneH = 40, top = 6, bottom = 26;
  const ms_ = MODELS.filter(m => shown.has(m.id));
  const H = top + laneH * ms_.length + bottom;
  const svg = el("svg", {width: W, height: H, viewBox: `0 0 ${W} ${H}`, role: "img",
    "aria-label": "Timeline of every trial, one lane per model"}, box);
  const x = t => L + (t - T0) / (T1 - T0) * (W - L - R);
  for (const t of timeTicks(T0, T1, W - L - R)) {
    el("line", {x1: x(t), x2: x(t), y1: top, y2: H - bottom, stroke: "var(--grid)", "stroke-width": 1}, svg);
    if (x(t) <= W - 20) text(svg, x(t), H - bottom + 17, clock(t), {"text-anchor": "middle"});
  }
  el("line", {x1: L, x2: W - R, y1: H - bottom, y2: H - bottom, stroke: "var(--axis)", "stroke-width": 1}, svg);
  ms_.forEach((m, i) => {
    const cy = top + laneH * i + laneH / 2;
    drawShape(svg, m, 9, cy, 5);
    text(svg, 20, cy + 4, narrow ? m.name.replace(/^claude-|^subq-/, "") : m.name, {class: "ink"});
    for (const r of DATA.filter(r => r.model === m.id)) {
      const a = x(ms(r.trial_started_at)), b = x(ms(r.trial_finished_at));
      el("rect", {x: a, y: cy - 7, width: Math.max(2, b - a - 2), height: 14, rx: 3, fill: color(m), "fill-opacity": .25}, svg);
      if (r.agent_started_at && r.agent_finished_at) {
        const a2 = x(ms(r.agent_started_at)), b2 = x(ms(r.agent_finished_at));
        el("rect", {x: a2, y: cy - 7, width: Math.max(2, b2 - a2), height: 14, rx: 3, fill: color(m)}, svg);
      }
      if (r.reward !== 1) text(svg, (a + b) / 2, cy - 11, r.reward == null ? "error" : r.reward.toFixed(2), {"text-anchor": "middle", class: "ink"});
      const hit = el("rect", {x: a - 2, y: cy - 14, width: Math.max(10, b - a + 2), height: 28, fill: "transparent",
        class: "hit", tabindex: 0, "aria-label": `${m.name}, ${r.task}: reward ${r.reward}, agent ${Math.round(r.agent_seconds || 0)} s, cost ${r.cost_usd == null ? "none" : r.cost_usd.toFixed(3)}`}, svg);
      const show = (px, py) => showTip(trialRows(r), `${r.task} · ${m.name}`, color(m), px, py);
      hit.addEventListener("pointermove", e => show(e.clientX, e.clientY));
      hit.addEventListener("pointerleave", hideTip);
      hit.addEventListener("focus", () => { const bb = hit.getBoundingClientRect(); show(bb.right, bb.top); });
      hit.addEventListener("blur", hideTip);
    }
  });
}

// cumulative cost -----------------------------------------------------------
function renderCost() {
  const box = document.getElementById("cost"); box.replaceChildren();
  const W = box.clientWidth, narrow = W < 560;
  const L = narrow ? 50 : 60, R = narrow ? 64 : 96, top = 12, bottom = 26, H = 220;
  const series = MODELS.filter(m => shown.has(m.id)).map(m => {
    const rs = DATA.filter(r => r.model === m.id && r.cost_usd != null).sort((p, q) => ms(p.trial_finished_at) - ms(q.trial_finished_at));
    let c = 0; const pts = [[T0, 0, 0]];
    rs.forEach((r, i) => { c += r.cost_usd; pts.push([ms(r.trial_finished_at), c, i + 1]); });
    return {m, pts, n: rs.length};
  }).filter(s => s.n > 0);
  if (!series.length) { const d = document.createElement("div"); d.className = "empty";
    d.textContent = "No priced model selected."; box.appendChild(d); return; }
  const ymax = niceMax(Math.max(...series.map(s => s.pts[s.pts.length - 1][1])));
  const svg = el("svg", {width: W, height: H, viewBox: `0 0 ${W} ${H}`, role: "img",
    "aria-label": "Cumulative cost per model over time"}, box);
  const x = t => L + (t - T0) / (T1 - T0) * (W - L - R), y = v => H - bottom - v / ymax * (H - top - bottom);
  for (let k = 0; k <= 4; k++) {
    const v = ymax * k / 4;
    el("line", {x1: L, x2: W - R, y1: y(v), y2: y(v), stroke: k ? "var(--grid)" : "var(--axis)", "stroke-width": 1}, svg);
    text(svg, L - 8, y(v) + 4, "$" + v.toFixed(ymax < 2 ? 2 : 1), {"text-anchor": "end"});
  }
  for (const t of timeTicks(T0, T1, W - L - R)) if (x(t) <= W - 20) text(svg, x(t), H - bottom + 17, clock(t), {"text-anchor": "middle"});
  for (const s of series) {
    let d = `M${x(s.pts[0][0])},${y(0)}`;
    for (let i = 1; i < s.pts.length; i++) d += ` H${x(s.pts[i][0])} V${y(s.pts[i][1])}`;
    d += ` H${x(T1)}`;
    el("path", {d, fill: "none", stroke: color(s.m), "stroke-width": 2, "stroke-linejoin": "round", "stroke-linecap": "round"}, svg);
    const last = s.pts[s.pts.length - 1];
    el("circle", {cx: x(T1), cy: y(last[1]), r: 4, fill: color(s.m), stroke: "var(--card)", "stroke-width": 2}, svg);
  }
  // end labels only when they do not collide; otherwise the legend chips and the tooltip carry them
  const ends = series.map(s => ({s, yy: y(s.pts[s.pts.length - 1][1])})).sort((a, b) => a.yy - b.yy);
  const apart = ends.every((e, i) => i === 0 || e.yy - ends[i - 1].yy >= 15);
  if (apart) for (const e of ends) text(svg, x(T1) + 8, e.yy + 4, fmtUsd(e.s.pts[e.s.pts.length - 1][1]), {class: "ink"});
  // crosshair with one readout for every series
  const cross = el("line", {y1: top, y2: H - bottom, stroke: "var(--ink2)", "stroke-width": 1, visibility: "hidden"}, svg);
  const times = [...new Set(series.flatMap(s => s.pts.map(p => p[0])))].sort((a, b) => a - b);
  const zone = el("rect", {x: L, y: top, width: W - L - R, height: H - top - bottom, fill: "transparent", tabindex: 0,
    class: "hit", "aria-label": "Cumulative cost readout; move the pointer along the time axis"}, svg);
  const readout = (t, px, py) => {
    let best = times[0]; for (const u of times) if (Math.abs(u - t) < Math.abs(best - t)) best = u;
    cross.setAttribute("x1", x(best)); cross.setAttribute("x2", x(best)); cross.setAttribute("visibility", "visible");
    const rows = series.map(s => { let p = s.pts[0]; for (const q of s.pts) if (q[0] <= best) p = q;
      return [`${s.m.name} (${p[2]} trials)`, fmtUsd(p[1])]; });
    showTip(rows, `cost so far at ${new Date(best).toISOString().slice(11, 19)} UTC`, null, px, py);
  };
  zone.addEventListener("pointermove", e => { const bb = svg.getBoundingClientRect();
    readout(T0 + (e.clientX - bb.left - L) / (W - L - R) * (T1 - T0), e.clientX, e.clientY); });
  zone.addEventListener("pointerleave", () => { cross.setAttribute("visibility", "hidden"); hideTip(); });
  zone.addEventListener("focus", () => { const bb = zone.getBoundingClientRect(); readout(T1, bb.right, bb.top); });
  zone.addEventListener("blur", () => { cross.setAttribute("visibility", "hidden"); hideTip(); });
}

function renderAll() {
  const n = DATA.length, solved = DATA.filter(r => r.reward === 1).length;
  document.getElementById("sub").textContent =
    `arXiv 2605.05755 construction environment, Harbor tasks at level L0. terminus-2 (Harbor 0.27.0), one trial per ` +
    `model and task, ${new Set(DATA.map(r => r.task)).size} held-out tasks. ${solved} of ${n} trials reached reward 1.0.`;
  renderChips(); renderSummary(); renderTimeline(); renderCost(); renderTable();
}
document.getElementById("tbl-toggle").addEventListener("click", e => {
  const box = document.getElementById("tbl"), open = box.hidden;
  box.hidden = !open; e.currentTarget.setAttribute("aria-expanded", String(open));
  e.currentTarget.textContent = open ? "Hide table" : "Show table";
});
let pending; window.addEventListener("resize", () => { clearTimeout(pending); pending = setTimeout(renderAll, 120); });
matchMedia("(prefers-color-scheme: dark)").addEventListener("change", renderAll);
renderAll();
</script>
</body>
</html>
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=RL_ENV / "results" / "agent_trials.html")
    args = ap.parse_args()
    recs = json.loads((RL_ENV / "validation" / "agent_trials.json").read_text())
    data = json.dumps([{k: r.get(k) for k in FIELDS} for r in recs], separators=(",", ":"))
    data = data.replace("<", "\\u003c")  # nothing in the data can close the script element
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(PAGE.replace("__DATA__", data))
    print(f"wrote {args.out.name} ({len(recs)} trials)")


if __name__ == "__main__":
    main()
