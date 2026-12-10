"""Interactive page of the agent trials: response time against cost per model, every trial per model, and a timeline.

    python3 -I rl_env/tools/agent_trials_html.py [--out rl_env/results/agent_trials.html]

Reads validation/agent_trials.json (from tools/agent_trials_table.py) and writes one self-contained HTML file: no
network, no external script. Sections: a per-model table; response time (x) against cost per trial (y), one
labelled point per model over its trials; every trial's agent time, input and output tokens and cost, one row per
model; every trial on one wall-clock axis; and a table with every value. Colour marks the provider group (three
groups: more hues would not stay distinguishable); a model is identified by its label and row. Hover or keyboard focus
gives the details; the group buttons filter every section.
"""

import argparse
import json
from pathlib import Path

RL_ENV = Path(__file__).resolve().parents[1]
FIELDS = ("job", "model", "task", "algorithm", "normalization", "next_features", "reward", "cost_usd", "input_tokens",
          "cached_tokens", "output_tokens", "agent_seconds", "trial_seconds", "turns", "empty_replies", "refused_replies", "public_scorer_runs",
          "exception", "trial_started_at", "trial_finished_at", "agent_started_at", "agent_finished_at")

PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Construction-task agent trials</title>
<meta name="claude:search" content="An interactive results page comparing AI agents on the construction tasks of a reinforcement-learning environment: reward, agent time, tokens and API cost of every trial. Readers filter by provider and hover points for per-trial details. It shows a time-against-cost scatter plot, per-model strip charts, a timeline and per-model and per-trial tables, like a benchmark leaderboard or an evaluation dashboard.">
<style>
/* VOICE work: a results page for colleagues
   IDEA a newspaper graphics desk: the finding as the title, the key figures, then the main chart
   PICTURE response time against cost per trial, one labelled point per model over its trials
   COLOUR white ground, near-black ink, three validated provider-group hues for the marks only
   TYPE system sans in four sizes (no web fonts: the page makes no network requests)
   LAYOUT laptop: title, a row of figures, the chart full width under them; phone: the same, stacked */
:root { color-scheme: light; --surface:#ffffff; --card:#ffffff; --ink:#191919; --ink2:#666666; --grid:#e7e7e7;
  --axis:#c2c2c2; --band:#f6f6f6; --g1:#257de0; --g2:#f47230; --g3:#00b894; }
:root[data-theme=dark] { color-scheme: dark; --surface:#191919; --card:#1f1f1f; --ink:#efefef; --ink2:#9c9c9c; --grid:#303030; --axis:#474747; --band:#262626; --g1:#338ced; --g2:#e76624; --g3:#00a888; }
@media (prefers-color-scheme: dark) { :root:not([data-theme=light]) { color-scheme: dark; --surface:#191919; --card:#1f1f1f; --ink:#efefef; --ink2:#9c9c9c; --grid:#303030; --axis:#474747; --band:#262626; --g1:#338ced; --g2:#e76624; --g3:#00a888; } }
* { box-sizing: border-box; min-width: 0; }
body { margin:0; background:var(--surface); color:var(--ink); overflow-x:clip;
  font:16px/1.5 system-ui, -apple-system, "Segoe UI", Roboto, sans-serif; }
main { max-width:1180px; margin:0 auto; padding:36px 16px 56px; }
h1 { font-size:clamp(28px, 3.4vw, 40px); line-height:1.1; letter-spacing:-0.02em; margin:0 0 12px; font-weight:650;
  max-width:26em; }
h2 { font-size:18px; line-height:1.3; margin:0; font-weight:600; }
p { margin:4px 0; }
code { font-size:.92em; }
.sub, figcaption p, .note { color:var(--ink2); }
.sub { max-width:72ch; }
.tiles { display:flex; flex-wrap:wrap; gap:18px 32px; margin:26px 0 8px; padding-top:14px; border-top:2px solid var(--ink); }
.tile { flex:1 1 9em; min-width:auto; }
.tile b { display:block; font-size:clamp(22px, 2.2vw, 28px); line-height:1.15; font-weight:650; letter-spacing:-0.01em;
  font-variant-numeric:tabular-nums; white-space:nowrap; }
.tile span { display:block; color:var(--ink2); font-size:14px; line-height:1.35; margin-top:4px; }
.filters { display:flex; flex-wrap:wrap; gap:8px; align-items:center; margin:22px 0 14px; }
.filters .label { color:var(--ink2); margin-right:4px; }
.chip { display:inline-flex; align-items:center; gap:8px; min-height:36px; padding:5px 14px; border:1px solid var(--axis);
  border-radius:999px; background:var(--card); color:var(--ink); font:inherit; font-size:15px; cursor:pointer; }
.chip:hover { border-color:var(--ink2); }
.chip .sw { width:10px; height:10px; border-radius:50%; display:inline-block; }
.chip[aria-pressed="false"] { color:var(--ink2); border-style:dashed; }
.chip[aria-pressed="false"] .sw { opacity:.3; }
.chip:focus-visible, .hit:focus-visible, button:focus-visible { outline:2px solid var(--ink); outline-offset:2px; }
figure { margin:0 0 18px; padding:18px 18px 12px; background:var(--card); border:1px solid var(--grid); border-radius:8px; }
figcaption { margin-bottom:10px; display:flex; justify-content:space-between; gap:12px; align-items:flex-start; }
figcaption p { font-size:15px; max-width:80ch; }
.chart { width:100%; }
.strips { display:grid; gap:4px 16px; }
svg { display:block; overflow:visible; }
svg text { fill:var(--ink2); font-size:13px; font-variant-numeric:tabular-nums; }
svg text.ink { fill:var(--ink); }
svg text.lbl { fill:var(--ink); font-size:13px; paint-order:stroke; stroke:var(--card); stroke-width:4px; stroke-linejoin:round; }
table { border-collapse:collapse; width:100%; font-size:14px; font-variant-numeric:tabular-nums; }
th, td { text-align:right; padding:6px 8px; border-bottom:1px solid var(--grid); white-space:nowrap; }
th { color:var(--ink2); font-weight:500; white-space:normal; vertical-align:bottom; }
th.l, td.l { text-align:left; }
.key { display:inline-block; width:14px; height:2px; vertical-align:middle; margin-right:8px; border-radius:1px; }
.scroll { overflow-x:auto; }
button.toggle { font:inherit; font-size:15px; color:var(--ink); background:var(--card); border:1px solid var(--axis);
  border-radius:6px; padding:6px 12px; cursor:pointer; white-space:nowrap; }
#tip { position:fixed; z-index:10; pointer-events:none; background:var(--card); color:var(--ink);
  border:1px solid var(--axis); border-radius:8px; padding:8px 10px; box-shadow:0 4px 14px rgba(0,0,0,.14);
  font-size:13px; min-width:230px; max-width:340px; }
#tip .head { font-weight:600; margin-bottom:4px; }
#tip .row { display:flex; justify-content:space-between; gap:14px; }
#tip .row b { font-weight:600; text-align:right; }
#tip .row span { color:var(--ink2); }
@media (max-width:600px) { main { padding-top:24px; } figure { padding:14px 12px 8px; } table { font-size:13px; }
  th, td { padding:6px 5px; }
  .stack thead { display:none; } .stack tr { display:grid; padding-block:8px; border-bottom:1px solid var(--grid); }
  .stack td { display:flex; justify-content:space-between; gap:12px; border:none; padding:2px 0; }
  .stack td.l { font-weight:600; padding-bottom:4px; justify-content:flex-start; gap:0; }
  .stack td::before { content:attr(data-l); color:var(--ink2); } .stack td.l::before { content:none; }
  .tile span { font-size:13px; } }
</style>
</head>
<body>
<main>
  <header>
    <h1 id="h1">Agents on the construction tasks</h1>
    <p class="sub" id="sub"></p>
    <div class="tiles" id="tiles"></div>
  </header>
  <div class="filters" role="group" aria-label="Provider groups shown">
    <span class="label">Show</span><span id="chips"></span>
  </div>
  <figure>
    <figcaption><div><h2 id="scatter-h">Response time and cost</h2>
      <p>One labelled point per model: its median agent time and its mean cost per trial. The faint dots are its
      trials. Both axes are logarithmic. SubQ (free in preview) and the local models have no API price and sit in the
      band below the plot. Output tokens include reasoning.</p></div></figcaption>
    <div class="chart" id="scatter"></div>
  </figure>
  <figure>
    <figcaption><div><h2>Per model</h2><p>Means and medians over each model's trials. Cost is Harbor's
      <code>cost_usd</code> (LiteLLM prices). An empty reply has no text and no command, and terminus-2 asks again, up
      to its 100-turn limit. "Refused" counts trials with empty replies of 0 output tokens: re-sent, such requests came
      back as API refusals (stop reason <code>refusal</code>), which LiteLLM passes on as empty text. "Thinking only"
      counts trials with empty replies that did use output tokens, most likely adaptive thinking without text.</p></div></figcaption>
    <div class="scroll"><table id="summary"></table></div>
  </figure>
  <figure>
    <figcaption><div><h2>Every trial, model by model</h2>
      <p>One row per model, one dot per trial (filled: reward 1.0; hollow: below 1.0). The black tick is the median.
      Logarithmic axes.</p></div></figcaption>
    <div class="strips" id="strips"></div>
  </figure>
  <figure>
    <figcaption><div><h2>Every trial on one time axis</h2>
      <p>One lane per model, one bar per trial, as the trials ran. Solid: the agent working. Light: container
      start-up and the separate verifier. UTC.</p></div></figcaption>
    <div class="chart" id="timeline"></div>
  </figure>
  <figure>
    <figcaption><div><h2>Per trial</h2><p>Every value in the charts, one row per trial.</p></div>
      <button class="toggle" id="tbl-toggle" aria-expanded="false" aria-controls="tbl">Show table</button></figcaption>
    <div class="scroll" id="tbl" hidden></div>
  </figure>
  <p class="note">Plan, settings and reading: <code>rl_env/README.md</code>, section "Frontier agents on the Harbor
  tasks", in the project repository. Generated by <code>rl_env/tools/agent_trials_html.py</code> from the saved Harbor
  jobs.</p>
  <div id="tip" role="tooltip" hidden></div>
</main>
<script type="application/json" id="data">__DATA__</script>
<script>
"use strict";
const DATA = JSON.parse(document.getElementById("data").textContent);
const GROUPS = {anthropic: {label: "Anthropic", v: "--g1"}, openai: {label: "OpenAI", v: "--g2"},
                other: {label: "SubQ and local Qwen", v: "--g3"}};
const ORDER = [
  ["anthropic/claude-fable-5-2", "claude-fable-5-2", "anthropic"],
  ["anthropic/claude-opus-5-5", "claude-opus-5-5", "anthropic"],
  ["anthropic/claude-sonnet-5-5", "claude-sonnet-5-5", "anthropic"],
  ["anthropic/claude-sonnet-5", "claude-sonnet-5", "anthropic"],
  ["anthropic/claude-sonnet-4-6", "claude-sonnet-4-6", "anthropic"],
  ["anthropic/claude-haiku-5-5", "claude-haiku-5-5", "anthropic"],
  ["openai/gpt-6.2-astra", "gpt-6.2-astra", "openai"],
  ["openai/gpt-6.2-sol", "gpt-6.2-sol", "openai"],
  ["openai/gpt-6-luna", "gpt-6-luna", "openai"],
  ["subq/subq-savant-1.4", "subq-savant-1.4", "other"],
  ["local/qwen3-4b-base", "qwen3-4b-base (local)", "other"],
  ["local/qwen3-4b-trained", "qwen3-4b-trained (local)", "other"],
];
const STOPPED = {"anthropic/claude-sonnet-5-5": "stopped by the user once the API refused every request (from 21:22 UTC)"};
const NO_PRICE = {"subq/subq-savant-1.4": "free preview", "local/qwen3-4b-base": "local GPU", "local/qwen3-4b-trained": "local GPU"};
const ALL = ORDER.filter(([id]) => DATA.some(r => r.model === id)).map(([id, name, g]) => ({id, name, g}));
const shownGroups = new Set(ALL.map(m => m.g));
const NS = "http://www.w3.org/2000/svg";
const ms = s => Date.parse(s);
const css = v => getComputedStyle(document.documentElement).getPropertyValue(v).trim();
const gcolor = g => css(GROUPS[g].v);
const fmtInt = x => x == null ? "–" : Math.round(x).toLocaleString("en-US");
const fmtUsd = x => x == null ? "–" : "$" + (x < 0.01 ? x.toFixed(4) : x < 1 ? x.toFixed(3) : x.toFixed(2));
const fmtSec = x => x == null ? "–" : x < 90 ? Math.round(x) + " s" : Math.floor(x / 60) + " min " + String(Math.round(x % 60)).padStart(2, "0") + " s";
const clock = t => new Date(t).toISOString().slice(11, 16);
const median = a => { const s = a.filter(x => x != null).sort((p, q) => p - q); if (!s.length) return null;
  const k = Math.floor(s.length / 2); return s.length % 2 ? s[k] : (s[k - 1] + s[k]) / 2; };
const mean = a => { const s = a.filter(x => x != null); return s.length ? s.reduce((p, q) => p + q, 0) / s.length : null; };
const setting = r => `${r.algorithm}, ${r.normalization}, ${r.next_features}`;
const models = () => ALL.filter(m => shownGroups.has(m.g));
const trialsOf = m => DATA.filter(r => r.model === m.id);

function stats(m) {
  const rs = trialsOf(m), costs = rs.map(r => r.cost_usd).filter(x => x != null);
  return {rs, n: rs.length, solved: rs.filter(r => r.reward === 1).length, reward: mean(rs.map(r => r.reward || 0)),
    costMean: costs.length ? mean(costs) : null, costTotal: costs.length ? costs.reduce((a, b) => a + b, 0) : null,
    time: median(rs.map(r => r.agent_seconds)), inTok: median(rs.map(r => r.input_tokens)),
    outTok: median(rs.map(r => r.output_tokens)), turns: median(rs.map(r => r.turns))};
}
function el(tag, attrs, parent) {
  const e = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs || {})) e.setAttribute(k, v);
  if (parent) parent.appendChild(e);
  return e;
}
function text(parent, x, y, s, attrs) { const t = el("text", Object.assign({x, y}, attrs || {}), parent); t.textContent = s; return t; }
function svgBox(box, W, H, label) { return el("svg", {width: W, height: H, viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": label}, box); }

// scales ---------------------------------------------------------------------------
function logScale(d0, d1, r0, r1) { const a = Math.log10(d0), b = Math.log10(d1); return v => r0 + (Math.log10(v) - a) / (b - a) * (r1 - r0); }
function extent(vals) {
  const v = vals.filter(x => x != null && x > 0); if (!v.length) return [1, 10];
  let lo = Math.min(...v) / 1.35, hi = Math.max(...v) * 1.35; if (hi / lo < 4) { const c = Math.sqrt(lo * hi); lo = c / 2; hi = c * 2; }
  return [lo, hi];
}
function logTicks(d0, d1) {
  let out = [];
  for (let e = Math.floor(Math.log10(d0)); e <= Math.ceil(Math.log10(d1)); e++)
    for (const k of [1, 2, 5]) { const v = k * Math.pow(10, e); if (v >= d0 && v <= d1) out.push(v); }
  if (out.length > 6) out = out.filter(v => Math.abs(Math.log10(v) - Math.round(Math.log10(v))) < 1e-9);
  return out;
}
const FMT = {
  sec: (v, d) => (v >= 1000 ? v.toLocaleString("en-US") : String(v)) + " s",
  tok: (v, d) => d[1] >= 10000 ? (v >= 1e6 ? v / 1e6 + "M" : v >= 1000 ? v / 1000 + "K" : String(v)) : v.toLocaleString("en-US"),
  usd: (v, d) => "$" + (v < 0.01 ? v.toFixed(3) : v < 1 ? String(+v.toFixed(2)) : String(v)),
};

// tooltip ----------------------------------------------------------------------------
const tip = document.getElementById("tip");
function showTip(head, key, rows, x, y) {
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
function trialTip(r, x, y) {
  const m = ALL.find(m => m.id === r.model);
  showTip(`${r.task} · ${m.name}`, gcolor(m.g), [
    ["setting", setting(r)],
    ["reward", r.reward == null ? "–" : r.reward.toFixed(3)],
    ["agent time", fmtSec(r.agent_seconds)],
    ["whole trial", fmtSec(r.trial_seconds)],
    ["input tokens", fmtInt(r.input_tokens) + (r.cached_tokens ? ` (${fmtInt(r.cached_tokens)} cached)` : "")],
    ["output tokens", fmtInt(r.output_tokens)],
    ["turns", String(r.turns)],
    ["empty replies", r.empty_replies ? `${r.refused_replies} refused, ${r.empty_replies - r.refused_replies} thinking only` : "none"],
    ["public scorer runs", String(r.public_scorer_runs)],
    ["cost", r.cost_usd == null ? (NO_PRICE[r.model] || "no price") : fmtUsd(r.cost_usd)],
    ["ran (UTC)", clock(ms(r.trial_started_at)) + "–" + clock(ms(r.trial_finished_at))],
  ].concat(r.exception ? [["error", r.exception]] : []), x, y);
}
function modelTip(m, x, y) {
  const s = stats(m);
  showTip(m.name, gcolor(m.g), [
    ["trials at reward 1.0", `${s.solved} of ${s.n}`],
    ["mean reward", s.reward.toFixed(3)],
    ["median agent time", fmtSec(s.time)],
    ["mean cost per trial", s.costMean == null ? (NO_PRICE[m.id] || "no price") : fmtUsd(s.costMean)],
    ["total cost", s.costTotal == null ? "–" : fmtUsd(s.costTotal)],
    ["median input / output tokens", `${fmtInt(s.inTok)} / ${fmtInt(s.outTok)}`],
    ["median turns", String(s.turns)],
  ], x, y);
}
// nearest-point hover over a whole plot area (dots are small; the pointer only has to be closest)
function hoverLayer(svg, x0, y0, w, h, points, radius) {
  const zone = el("rect", {x: x0, y: y0, width: w, height: h, fill: "transparent"}, svg);
  const ring = el("circle", {r: 7, fill: "none", stroke: "var(--ink)", "stroke-width": 1.5, visibility: "hidden"}, svg);
  zone.addEventListener("pointermove", e => {
    const bb = svg.getBoundingClientRect(), px = e.clientX - bb.left, py = e.clientY - bb.top;
    let best = null, bd = radius * radius;
    for (const p of points) { const d = (p.x - px) ** 2 + (p.y - py) ** 2 - (p.prio || 0); if (d < bd) { bd = d; best = p; } }
    if (!best) { ring.setAttribute("visibility", "hidden"); hideTip(); return; }
    ring.setAttribute("cx", best.x); ring.setAttribute("cy", best.y); ring.setAttribute("visibility", "visible");
    best.show(e.clientX, e.clientY);
  });
  zone.addEventListener("pointerleave", () => { ring.setAttribute("visibility", "hidden"); hideTip(); });
}

// filters, summary, table -------------------------------------------------------------------
function renderChips() {
  const box = document.getElementById("chips"); box.replaceChildren();
  for (const [g, info] of Object.entries(GROUPS)) {
    const ms_ = ALL.filter(m => m.g === g); if (!ms_.length) continue;
    const b = document.createElement("button"); b.className = "chip"; b.type = "button";
    b.setAttribute("aria-pressed", shownGroups.has(g) ? "true" : "false");
    const sw = document.createElement("span"); sw.className = "sw"; sw.style.background = gcolor(g); b.appendChild(sw);
    b.appendChild(document.createTextNode(`${info.label} (${ms_.length} model${ms_.length > 1 ? "s" : ""})`));
    b.addEventListener("click", () => {
      if (shownGroups.has(g) && shownGroups.size === 1) return;
      shownGroups.has(g) ? shownGroups.delete(g) : shownGroups.add(g);
      renderAll();
    });
    box.appendChild(b); box.appendChild(document.createTextNode(" "));
  }
}
function cell(tr, s, cls, tag) { const c = document.createElement(tag || "td"); c.textContent = s; if (cls) c.className = cls; tr.appendChild(c); return c; }
function renderSummary() {
  const t = document.getElementById("summary"); t.replaceChildren(); t.className = "stack";
  const heads = ["model", "reward 1.0", "mean reward", "cost per trial", "total cost", "median agent time",
                 "median tokens in / out", "median turns", "refused", "thinking only"];
  const thead = document.createElement("thead"), hr = document.createElement("tr"), body = document.createElement("tbody");
  heads.forEach((h, i) => cell(hr, h, i ? null : "l", "th"));
  thead.appendChild(hr); t.append(thead, body);
  for (const m of models()) {
    const s = stats(m), tr = document.createElement("tr");
    const c = cell(tr, "", "l"); const k = document.createElement("span"); k.className = "key"; k.style.background = gcolor(m.g);
    c.append(k, document.createTextNode(m.name));
    cell(tr, `${s.solved} of ${s.n}`); cell(tr, s.reward.toFixed(3));
    cell(tr, s.costMean == null ? NO_PRICE[m.id] || "no price" : fmtUsd(s.costMean));
    cell(tr, s.costTotal == null ? "–" : fmtUsd(s.costTotal));
    cell(tr, fmtSec(s.time)); cell(tr, `${fmtInt(s.inTok)} / ${fmtInt(s.outTok)}`); cell(tr, String(s.turns));
    cell(tr, String(s.rs.filter(r => r.refused_replies > 0).length));
    cell(tr, String(s.rs.filter(r => r.empty_replies > r.refused_replies).length));
    [...tr.children].forEach((td, i) => { if (i) td.dataset.l = heads[i]; });
    body.appendChild(tr);
  }
}
function renderTable() {
  const box = document.getElementById("tbl"); box.replaceChildren();
  const t = document.createElement("table"), hr = document.createElement("tr");
  ["model", "task", "setting", "reward", "agent time (s)", "trial (s)", "input tokens", "cached", "output tokens",
   "turns", "empty replies", "refused", "scorer runs", "cost (USD)", "start (UTC)"].forEach((h, i) => cell(hr, h, i < 3 ? "l" : null, "th"));
  t.appendChild(hr);
  for (const m of models()) for (const r of trialsOf(m)) {
    const tr = document.createElement("tr");
    cell(tr, m.name, "l"); cell(tr, r.task, "l"); cell(tr, setting(r), "l");
    cell(tr, r.reward == null ? "–" : r.reward.toFixed(3));
    cell(tr, r.agent_seconds == null ? "–" : r.agent_seconds.toFixed(0));
    cell(tr, r.trial_seconds == null ? "–" : r.trial_seconds.toFixed(0));
    cell(tr, fmtInt(r.input_tokens)); cell(tr, fmtInt(r.cached_tokens)); cell(tr, fmtInt(r.output_tokens));
    cell(tr, String(r.turns)); cell(tr, String(r.empty_replies)); cell(tr, String(r.refused_replies)); cell(tr, String(r.public_scorer_runs));
    cell(tr, r.cost_usd == null ? "–" : r.cost_usd.toFixed(4));
    cell(tr, new Date(ms(r.trial_started_at)).toISOString().slice(11, 19));
    t.appendChild(tr);
  }
  box.appendChild(t);
}

// response time against cost ------------------------------------------------------------------
function renderScatter() {
  const box = document.getElementById("scatter"); box.replaceChildren();
  const W = box.clientWidth, narrow = W < 600;
  const L = 62, R = narrow ? 16 : 150, top = 12, plotH = narrow ? 260 : 330, bandH = 44, axisH = 34;
  const H = top + plotH + 10 + bandH + axisH;
  const ms_ = models(), rs = ms_.flatMap(trialsOf);
  const [x0, x1] = extent(rs.map(r => r.agent_seconds));
  const [y0, y1] = extent(rs.map(r => r.cost_usd));
  const svg = svgBox(box, W, H, "Median agent time against mean cost per trial, one point per model");
  const st = ms_.map(stats), costs = st.map(s => s.costMean).filter(v => v), times = st.map(s => s.time).filter(v => v);
  document.getElementById("scatter-h").textContent = costs.length > 1
    ? `Mean cost per trial differs ${Math.round(Math.max(...costs) / Math.min(...costs))}-fold between models; ` +
      `median agent time ${Math.round(Math.max(...times) / Math.min(...times))}-fold`
    : "Response time and cost";
  const x = logScale(x0, x1, L, W - R), y = logScale(y0, y1, top + plotH, top);
  const bandTop = top + plotH + 10, bandMid = bandTop + bandH / 2, axisY = bandTop + bandH;
  let lastRight = -1e9;
  for (const v of logTicks(x0, x1)) {
    el("line", {x1: x(v), x2: x(v), y1: top, y2: axisY, stroke: "var(--grid)", "stroke-width": 1}, svg);
    const s = FMT.sec(v, [x0, x1]), half = s.length * 3.4;
    if (x(v) - half > lastRight + 6) { text(svg, x(v), axisY + 16, s, {"text-anchor": "middle"}); lastRight = x(v) + half; }
  }
  text(svg, (L + W - R) / 2, axisY + 31, "agent time per trial (log scale)", {"text-anchor": "middle"});
  for (const v of logTicks(y0, y1)) {
    el("line", {x1: L, x2: W - R, y1: y(v), y2: y(v), stroke: "var(--grid)", "stroke-width": 1}, svg);
    text(svg, L - 8, y(v) + 4, FMT.usd(v, [y0, y1]), {"text-anchor": "end"});
  }
  el("rect", {x: L, y: bandTop, width: W - R - L, height: bandH, fill: "var(--band)", rx: 4}, svg);
  text(svg, L - 8, bandMid - 3, "no API", {"text-anchor": "end"}); text(svg, L - 8, bandMid + 12, "price", {"text-anchor": "end"});
  el("line", {x1: L, x2: W - R, y1: axisY, y2: axisY, stroke: "var(--axis)", "stroke-width": 1}, svg);
  const pts = [];
  for (const m of ms_) for (const r of trialsOf(m)) {
    if (r.agent_seconds == null) continue;
    const px = x(r.agent_seconds), py = r.cost_usd == null ? bandMid + (((r.task.charCodeAt(r.task.length - 1) % 5) - 2) * 3) : y(r.cost_usd);
    el("circle", {cx: px, cy: py, r: 3, fill: gcolor(m.g), "fill-opacity": .28}, svg);
    pts.push({x: px, y: py, show: (cx, cy) => trialTip(r, cx, cy)});
  }
  const placed = [];
  const collide = b => placed.some(p => b.x < p.x + p.w && b.x + b.w > p.x && b.y < p.y + p.h && b.y + b.h > p.y);
  // every model point first, then the labels, so that no label covers a point placed after it
  const spots = ms_.map(m => [m, stats(m)]).filter(([, s]) => s.time != null)
    .map(([m, s]) => ({m, s, px: x(s.time), py: s.costMean == null ? bandMid : y(s.costMean)}));
  for (const {px, py} of spots) placed.push({x: px - 7, y: py - 7, w: 14, h: 14});
  placed.push({x: 0, y: 0, w: L - 2, h: H});  // keep labels off the axis labels
  for (const {m, s, px, py} of spots) {
    el("circle", {cx: px, cy: py, r: 5.5, fill: gcolor(m.g), stroke: "var(--card)", "stroke-width": 2}, svg);
    pts.push({x: px, y: py, prio: 40, show: (cx, cy) => modelTip(m, cx, cy)});
    const hit = el("circle", {cx: px, cy: py, r: 12, fill: "transparent", class: "hit", tabindex: 0,
      "aria-label": `${m.name}: median agent time ${Math.round(s.time)} s, cost per trial ${s.costMean == null ? "no price" : s.costMean.toFixed(4)}`}, svg);
    hit.addEventListener("focus", () => { const bb = hit.getBoundingClientRect(); modelTip(m, bb.right, bb.top); });
    hit.addEventListener("blur", hideTip);
    hit.addEventListener("pointermove", e => modelTip(m, e.clientX, e.clientY));
    hit.addEventListener("pointerleave", hideTip);
  }
  // labels in two passes: every model tries the spots next to its point first; only then do the labels that found
  // none go further up or down, with a leader line, so that every model keeps its label
  const near = [[9, 4, "start"], [-9, 4, "end"], [0, -11, "middle"], [0, 19, "middle"], [9, -9, "start"],
                [9, 15, "start"], [-9, -9, "end"], [-9, 15, "end"], [0, -24, "middle"], [0, 32, "middle"]];
  const far = [];
  for (const k of [1, 2, 3, 4, 5]) for (const s of [-1, 1])
    far.push([12, 4 + s * (14 + 14 * k), "start"], [-12, 4 + s * (14 + 14 * k), "end"], [0, 4 + s * (20 + 14 * k), "middle"]);
  const tryPlace = ({px, py, name}, cands) => {
    const wTxt = name.length * 7.2 + 4;
    for (const [dx, dy, anchor] of cands) {
      const bx = anchor === "start" ? px + dx : anchor === "end" ? px + dx - wTxt : px - wTxt / 2;
      const b = {x: bx, y: py + dy - 11, w: wTxt, h: 14};
      if (bx < 2 || bx + wTxt > W - 2 || b.y < 0 || b.y + b.h > axisY || collide(b)) continue;
      if (Math.abs(dy) > 33) el("line", {x1: px, y1: py + Math.sign(dy) * 6, x2: px + dx * .7, y2: py + dy - 4 - Math.sign(dy) * 2,
                                         stroke: "var(--ink2)", "stroke-width": 1}, svg);
      placed.push(b); text(svg, px + dx, py + dy, name, {"text-anchor": anchor, class: "lbl"}); return true;
    }
    return false;
  };
  const labels = spots.map(({m, px, py}) => ({px, py, name: narrow ? m.name.replace(" (local)", "") : m.name}));
  labels.filter(l => !tryPlace(l, near)).forEach(l => tryPlace(l, far));
  hoverLayer(svg, L, top, W - R - L, axisY - top, pts, 14);
  svg.querySelectorAll(".hit").forEach(h => svg.appendChild(h));
}

// every trial, model by model -------------------------------------------------------------------
const METRICS = [
  ["agent_seconds", "agent time", "sec"], ["input_tokens", "input tokens", "tok"],
  ["output_tokens", "output tokens", "tok"], ["cost_usd", "cost per trial", "usd"],
];
function renderStrips() {
  const box = document.getElementById("strips"); box.replaceChildren();
  const W = box.clientWidth, ms_ = models(), wide = W >= 860;
  const rowH = 26, top = 24, bottom = 26, labelW = wide ? 190 : 132;
  const label = m => wide ? m.name : m.name.replace(" (local)", "");
  box.style.gridTemplateColumns = wide ? `${labelW}px repeat(4, 1fr)` : "1fr";
  if (wide) {
    const lab = document.createElement("div"); box.appendChild(lab);
    const svg = svgBox(lab, labelW, top + rowH * ms_.length + bottom, "Model names");
    ms_.forEach((m, i) => text(svg, 0, top + rowH * i + rowH / 2 + 4, label(m), {class: "ink"}));
  }
  const colW = wide ? Math.floor((W - labelW - 16 * 4) / 4) : W;
  for (const [key, title, kind] of METRICS) {
    const cellBox = document.createElement("div"); box.appendChild(cellBox);
    const L = wide ? 4 : labelW, R = 12, H = top + rowH * ms_.length + bottom;
    const svg = svgBox(cellBox, colW, H, `${title} of every trial, one row per model`);
    text(svg, L, 14, title, {class: "ink"});
    const vals = ms_.flatMap(m => trialsOf(m).map(r => r[key]));
    // a log axis has no 0: zeros (refused replies give 0 output tokens) get their own slot left of the axis
    const zero = vals.some(v => v === 0), [d0, d1] = extent(vals), xl = logScale(d0, d1, L + (zero ? 34 : 6), colW - R);
    const x = v => v <= 0 ? L + 10 : xl(v);
    if (zero) {
      el("line", {x1: L + 10, x2: L + 10, y1: top, y2: H - bottom, stroke: "var(--grid)", "stroke-width": 1}, svg);
      el("line", {x1: L + 22, x2: L + 22, y1: H - bottom - 4, y2: H - bottom + 4, stroke: "var(--axis)", "stroke-width": 1}, svg);
      text(svg, L + 10, H - bottom + 16, "0", {"text-anchor": "middle"});
    }
    let lastRight = zero ? L + 16 : -1e9;
    for (const v of logTicks(d0, d1)) {
      el("line", {x1: x(v), x2: x(v), y1: top, y2: H - bottom, stroke: "var(--grid)", "stroke-width": 1}, svg);
      const s = FMT[kind](v, [d0, d1]), half = s.length * 3.7;
      if (x(v) - half > lastRight + 6) { text(svg, x(v), H - bottom + 16, s, {"text-anchor": "middle"}); lastRight = x(v) + half; }
    }
    const pts = [];
    ms_.forEach((m, i) => {
      const cy = top + rowH * i + rowH / 2;
      if (!wide) text(svg, 0, cy + 4, label(m), {class: "ink"});
      el("line", {x1: L, x2: colW - R, y1: cy, y2: cy, stroke: "var(--grid)", "stroke-width": 1, "stroke-dasharray": "0"}, svg);
      const rs = trialsOf(m);
      if (rs.every(r => r[key] == null)) { text(svg, L + 8, cy + 4, NO_PRICE[m.id] || "no value"); return; }
      rs.forEach((r, j) => {
        if (r[key] == null) return;
        const px = x(r[key]), py = cy + ((j % 5) - 2) * 2.2, solved = r.reward === 1;
        el("circle", {cx: px, cy: py, r: 3.6, fill: solved ? gcolor(m.g) : "var(--card)", "fill-opacity": solved ? .7 : 1,
          stroke: solved ? "none" : gcolor(m.g), "stroke-width": 1.6}, svg);
        pts.push({x: px, y: py, show: (a, b) => trialTip(r, a, b)});
      });
      const med = median(rs.map(r => r[key]));
      if (med != null) el("line", {x1: x(med), x2: x(med), y1: cy - 8, y2: cy + 8, stroke: "var(--ink)", "stroke-width": 2, "stroke-linecap": "round"}, svg);
    });
    el("line", {x1: L, x2: colW - R, y1: H - bottom, y2: H - bottom, stroke: "var(--axis)", "stroke-width": 1}, svg);
    hoverLayer(svg, L, top, colW - R - L, H - bottom - top, pts, 10);
  }
}

// timeline ---------------------------------------------------------------------------------
function renderTimeline() {
  const box = document.getElementById("timeline"); box.replaceChildren();
  const W = box.clientWidth, narrow = W < 600, ms_ = models();
  const rs = ms_.flatMap(trialsOf);
  const T0 = Math.min(...rs.map(r => ms(r.trial_started_at))), T1 = Math.max(...rs.map(r => ms(r.trial_finished_at)));
  const L = narrow ? 132 : 186, R = 14, laneH = 28, top = 4, bottom = 26;
  const H = top + laneH * ms_.length + bottom;
  const svg = svgBox(box, W, H, "Timeline of every trial, one lane per model");
  const x = t => L + (t - T0) / Math.max(1, T1 - T0) * (W - L - R);
  const steps = [1, 2, 5, 10, 15, 20, 30, 60, 120, 240].map(v => v * 60000);
  const step = steps.find(s => (T1 - T0) / s <= Math.max(3, Math.floor((W - L - R) / 80))) || steps[steps.length - 1];
  for (let t = Math.ceil(T0 / step) * step; t <= T1; t += step) {
    el("line", {x1: x(t), x2: x(t), y1: top, y2: H - bottom, stroke: "var(--grid)", "stroke-width": 1}, svg);
    if (x(t) <= W - 20) text(svg, x(t), H - bottom + 17, clock(t), {"text-anchor": "middle"});
  }
  el("line", {x1: L, x2: W - R, y1: H - bottom, y2: H - bottom, stroke: "var(--axis)", "stroke-width": 1}, svg);
  ms_.forEach((m, i) => {
    const cy = top + laneH * i + laneH / 2, c = gcolor(m.g);
    text(svg, 0, cy + 4, m.name, {class: "ink"});
    for (const r of trialsOf(m)) {
      const a = x(ms(r.trial_started_at)), b = x(ms(r.trial_finished_at));
      el("rect", {x: a, y: cy - 6, width: Math.max(2, b - a - 2), height: 12, rx: 3, fill: c, "fill-opacity": .25}, svg);
      if (r.agent_started_at && r.agent_finished_at) {
        const a2 = x(ms(r.agent_started_at)), b2 = x(ms(r.agent_finished_at));
        el("rect", {x: a2, y: cy - 6, width: Math.max(2, b2 - a2), height: 12, rx: 3,
          fill: r.reward === 1 ? c : "var(--card)", stroke: r.reward === 1 ? "none" : c, "stroke-width": 1.5}, svg);
      }
      const hit = el("rect", {x: a - 2, y: cy - 12, width: Math.max(10, b - a + 2), height: 24, fill: "transparent",
        class: "hit", tabindex: 0, "aria-label": `${m.name}, ${r.task}: reward ${r.reward}, agent ${Math.round(r.agent_seconds || 0)} s`}, svg);
      hit.addEventListener("pointermove", e => trialTip(r, e.clientX, e.clientY));
      hit.addEventListener("pointerleave", hideTip);
      hit.addEventListener("focus", () => { const bb = hit.getBoundingClientRect(); trialTip(r, bb.right, bb.top); });
      hit.addEventListener("blur", hideTip);
    }
  });
}

const isLocal = m => m.id.startsWith("local/");
function tile(box, value, label) {
  const d = document.createElement("div"); d.className = "tile";
  const b = document.createElement("b"); b.textContent = value;
  const s = document.createElement("span"); s.textContent = label;
  d.append(b, s); box.appendChild(d);
}
function renderHead() {
  // the title and the figures describe every trial, whatever the filter shows
  const tasks = new Set(DATA.map(r => r.task)).size, api = ALL.filter(m => !isLocal(m)), loc = ALL.filter(isLocal);
  const apiRs = api.flatMap(trialsOf), fails = apiRs.filter(r => r.reward !== 1);
  const full = api.filter(m => { const rs = trialsOf(m); return rs.length === tasks && rs.every(r => r.reward === 1); });
  let h = `${full.length} of ${api.length} API models solved all ${tasks} tasks`;
  if (fails.length && fails.every(r => r.empty_replies >= r.turns / 2)) h += "; every API trial below 1.0 ended in empty replies";
  document.getElementById("h1").textContent = h;
  const box = document.getElementById("tiles"); box.replaceChildren();
  tile(box, `${apiRs.length - fails.length} of ${apiRs.length}`, "API-model trials at reward 1.0");
  const priced = api.map(m => [m, stats(m)]).filter(([, s]) => s.costMean != null).sort((a, b) => a[1].costMean - b[1].costMean);
  if (priced.length > 1) { const [lo, hi] = [priced[0], priced[priced.length - 1]];
    const hiUsd = hi[1].costMean >= 0.1 ? hi[1].costMean.toFixed(2) : fmtUsd(hi[1].costMean).slice(1);
    tile(box, `${fmtUsd(lo[1].costMean)}–${hiUsd}`, `mean cost per trial, ${lo[0].name} to ${hi[0].name}`); }
  const timed = api.map(m => [m, stats(m)]).filter(([, s]) => s.time != null).sort((a, b) => a[1].time - b[1].time);
  if (timed.length > 1) { const [lo, hi] = [timed[0], timed[timed.length - 1]];
    tile(box, `${Math.round(lo[1].time)}–${Math.round(hi[1].time)} s`, `median agent time per trial, ${lo[0].name} to ${hi[0].name}`); }
  // a trial below 1.0 counts as refused when most of its empty replies had 0 output tokens, else as thinking only
  const refusedFails = fails.filter(r => r.empty_replies && 2 * r.refused_replies > r.empty_replies).length;
  const thinkingFails = fails.filter(r => r.empty_replies && 2 * r.refused_replies <= r.empty_replies).length;
  if (fails.length) tile(box, String(fails.length), `API trials below 1.0: ${refusedFails} ended in replies refused by the API, ` +
    `${thinkingFails} in thinking-only replies` + (refusedFails + thinkingFails < fails.length ? `, ${fails.length - refusedFails - thinkingFails} otherwise` : ""));
  if (loc.length) { const rs = loc.flatMap(trialsOf);
    tile(box, `${rs.filter(r => r.reward === 1).length} of ${rs.length}`, `local Qwen3-4B trials at 1.0` +
      (rs.length < tasks * loc.length ? ` (${rs.length} of ${tasks * loc.length} run so far)` : "")); }
}
function renderAll() {
  const tasks = new Set(DATA.map(r => r.task)).size;
  const short = ALL.filter(m => !isLocal(m) && trialsOf(m).length < tasks)
    .map(m => `${m.name} ran ${trialsOf(m).length} of ${tasks}` + (STOPPED[m.id] ? `, ${STOPPED[m.id]}` : ""));
  document.getElementById("sub").textContent =
    `The construction environment's Harbor tasks (arXiv 2605.05755) at instruction level L0, run by the terminus-2 ` +
    `agent of Harbor 0.27.0: one trial per model and task, ${tasks} held-out tasks, ${ALL.length} models, 30 minutes ` +
    `per trial.` + (short.length ? ` ${short.join("; ")}.` : "");
  renderHead(); renderChips(); renderSummary(); renderScatter(); renderStrips(); renderTimeline(); renderTable();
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
