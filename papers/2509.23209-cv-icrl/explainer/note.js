// The one-screen CV-ICRL explainer. Plain SVG, no libraries, no outside requests.
// Data: note_sc.json and note_bup.json, built by scripts/build_explainer.py from our evaluation traces and result
// files and re-derived by scripts/check_explainer.py. Values the page prints are stored ready to print: scores as
// strings, everything else in thousandths (integers). Nothing here rounds a result.
"use strict";

const SVGNS = "http://www.w3.org/2000/svg";
const FILES = { sc: "note_sc.json", bup: "note_bup.json" };
const ARMS = ["normal", "zero", "frozen", "frozen_final"];
const NAME = { normal: "normal", zero: "zero", frozen: "frozen", frozen_final: "held high" };
// What the selected way of writing does to the note (card 1) and what to look for in the scores (card 2).
// Every statement here is asserted against the data by scripts/check_explainer.py (claims).
const RULE = {
  normal: "<b>normal</b>: after every move the note becomes the critic's <b>highest guess so far</b>. When a guess beats the note, the note jumps up to it; it never goes down.",
  zero: "<b>zero</b>: the note is overwritten with 0 after every move, whatever the critic guesses. It says <i>you can't do this</i>.",
  frozen: "<b>frozen</b>: the note keeps the critic's very first guess for the whole run, whatever it guesses later.",
  frozen_final: "<b>held high</b> (our extra test, not in the paper): the note is fixed from the first move at the level the normal run ended on, and never updated.",
};
const SAY = {
  normal: "Nearly every episode succeeds.",
  zero: "Most episodes run out of time.",
  frozen: "Some runs do well, others score close to 0.",
  frozen_final: "High from the first episodes; overall as high as normal.",
};
// The guide: each step sets the controls (SimpleCrossing, the run nearest the 20-run averages, all moves) and rings
// the card that answers it. A step stays pressed until the reader changes the task or the way of writing the note.
// Its sentences are in index.html (numbers filled by the build); scripts/check_explainer.py asserts them.
const GUIDE = {
  1: { arm: "zero", card: "c-result" },
  2: { arm: "frozen_final", card: "c-result" },
  3: { arm: "frozen", card: "c-level" },
};
const state = { task: "sc", arm: "normal", run: 0, zoom: "all", step: null, guide: null };
const DATA = {};

// ---------- helpers ----------
function sv(tag, attrs, parent) {
  const e = document.createElementNS(SVGNS, tag);
  for (const k in attrs) e.setAttribute(k, attrs[k]);
  if (parent) parent.appendChild(e);
  return e;
}
function ht(tag, attrs, text, parent) {
  const e = document.createElement(tag);
  if (attrs) for (const k in attrs) e.setAttribute(k, attrs[k]);
  if (text !== undefined && text !== null) e.textContent = text;
  if (parent) parent.appendChild(e);
  return e;
}
const minus = (s) => (s.startsWith("-") ? "−" + s.slice(1) : s);
const milli = (v) => minus((v / 1000).toFixed(3));
const int = (n) => n.toLocaleString("en-US");
const tickText = (v) => (Number.isInteger(v) ? int(v) : String(v));
const $ = (id) => document.getElementById(id);
const narrow = () => document.querySelector("main").clientWidth < 520;

function frame(plot, o) {
  plot.replaceChildren();
  const W = Math.max(240, Math.floor(plot.clientWidth));
  const m = { l: 40, r: 10, t: 8, b: o.xlabel ? 32 : 20 };
  const H = o.height;
  const svg = sv("svg", { width: W, height: H, viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": o.aria }, plot);
  const x = (v) => m.l + ((v - o.x0) / (o.x1 - o.x0)) * (W - m.l - m.r);
  const y = (v) => m.t + (1 - (v - o.y0) / (o.y1 - o.y0)) * (H - m.t - m.b);
  for (const t of o.yticks) {
    sv("line", { x1: m.l, x2: W - m.r, y1: y(t), y2: y(t), class: t === 0 ? "axis" : "grid" }, svg);
    sv("text", { x: m.l - 6, y: y(t) + 4, "text-anchor": "end", class: "tick" }, svg).textContent = tickText(t);
  }
  for (const t of o.xticks) {
    sv("text", { x: x(t), y: H - m.b + 14, "text-anchor": "middle", class: "tick" }, svg).textContent = tickText(t);
  }
  if (o.xlabel) sv("text", { x: (m.l + W - m.r) / 2, y: H - 4, "text-anchor": "middle", class: "alabel" }, svg).textContent = o.xlabel;
  const yc = (m.t + H - m.b) / 2;
  sv("text", { x: 11, y: yc, "text-anchor": "middle", class: "alabel", transform: `rotate(-90 11 ${yc})` }, svg).textContent = o.ylabel;
  return { svg, x, y, W, H, m, o };
}
function moveTicks(x1, W) {
  const step = x1 <= 1000 ? 250 : W < 420 ? 4000 : 2000;
  const out = [];
  for (let t = 0; t <= x1; t += step) out.push(t);
  return out;
}
function noteAt(tok, s) {
  let v = tok[0][1];
  for (const [k, val] of tok) { if (k > s) break; v = val; }
  return v;
}
const cur = () => DATA[state.task];
const arm = () => cur().arms[state.arm];
const run = () => arm().runs[state.run];
const xEnd = () => (state.zoom === "first" ? cur().window : cur().n_steps);

// ---------- card 1: the note and the critic's guesses ----------
let F1 = null, F2 = null;
function drawNote() {
  const D = cur(), R = run(), B = D.block, X1 = xEnd();
  const p = $("p-note");
  const f = frame(p, { x0: 0, x1: X1, y0: -0.1, y1: 1.1, height: narrow() ? 135 : 176, yticks: [0, 0.5, 1],
    xticks: moveTicks(X1, p.clientWidth), xlabel: narrow() ? null : "move", ylabel: "expected score",
    aria: `The note and the critic's guesses, ${D.name}, ${NAME[state.arm]}, run ${state.run + 1}` });
  const nb = Math.ceil(X1 / B);
  const top = [], bot = [];
  for (let j = 0; j < nb; j++) {
    const a = f.x(j * B), b = f.x(Math.min(X1, (j + 1) * B));
    top.push(`${a.toFixed(1)},${f.y(R.hi[j] / 1000).toFixed(1)}`, `${b.toFixed(1)},${f.y(R.hi[j] / 1000).toFixed(1)}`);
    bot.push(`${a.toFixed(1)},${f.y(R.lo[j] / 1000).toFixed(1)}`, `${b.toFixed(1)},${f.y(R.lo[j] / 1000).toFixed(1)}`);
  }
  sv("polygon", { class: "band", points: top.concat(bot.reverse()).join(" ") }, f.svg);
  const ym = f.y(D.train_max / 1000);
  sv("line", { class: "trainmax", x1: f.m.l, x2: f.W - f.m.r, y1: ym, y2: ym }, f.svg);
  let d = "";
  const cps = R.tok.filter((c) => c[0] < X1);
  cps.forEach(([s, v], i) => { d += (i === 0 ? "M" : "H") + f.x(s).toFixed(1) + (i === 0 ? "," : "V") + f.y(v / 1000).toFixed(1); });
  d += "H" + f.x(X1).toFixed(1);
  sv("path", { class: "note", d }, f.svg);
  F1 = f;
  attachCross(f, $("c-note"));
}

// ---------- card 2: the score of each finished episode ----------
function drawScore() {
  const D = cur(), R = run(), X1 = xEnd();
  const p = $("p-score");
  const f = frame(p, { x0: 0, x1: X1, y0: 0, y1: 1, height: narrow() ? 95 : 120, yticks: [0, 0.5, 1],
    xticks: moveTicks(X1, p.clientWidth), xlabel: narrow() ? "move" : "move (episodes are drawn where they end)",
    ylabel: "score", aria: `Score of each finished episode, ${D.name}, ${NAME[state.arm]}, run ${state.run + 1}` });
  const g = sv("g", {}, f.svg);
  for (let i = 0; i < R.ep.length; i += 2) {
    if (R.ep[i] >= X1) break;
    sv("circle", { class: "ep", cx: f.x(R.ep[i]).toFixed(1), cy: f.y(R.ep[i + 1] / 1000).toFixed(1), r: 2.4 }, g);
  }
  const ya = f.y(parseFloat(R.aer));
  sv("line", { class: "avg", x1: f.m.l, x2: f.W - f.m.r, y1: ya, y2: ya }, f.svg);
  f.mark = sv("circle", { class: "ring", r: 5, visibility: "hidden" }, f.svg);
  F2 = f;
  attachCross(f, $("c-score"));
}

// ---------- the shared move position (cards 1 and 2) ----------
function defaultReadouts() {
  const R = run();
  $("r-note").textContent = "Point at or drag on a chart to read one move.";
  $("r-score").replaceChildren();
  const r = $("r-score");
  r.append(`run ${state.run + 1}: ${int(R.eps)} episodes, average `);
  ht("b", null, R.aer, r);
}
function showStep(s) {
  const D = cur(), R = run(), B = D.block, X1 = xEnd();
  s = Math.max(0, Math.min(X1 - 1, s));
  state.step = s;
  for (const f of [F1, F2]) {
    if (!f) continue;
    const x = f.x(s);
    f.cross.setAttribute("x1", x); f.cross.setAttribute("x2", x); f.cross.setAttribute("visibility", "visible");
  }
  const j = Math.floor(s / B);
  const r1 = $("r-note");
  r1.replaceChildren();
  r1.append(`Move ${int(s)}: note `);
  ht("b", null, milli(noteAt(R.tok, s)), r1);
  r1.append(`; the critic's guesses in moves ${int(j * B)} to ${int(j * B + B - 1)}: ${milli(R.lo[j])} to ${milli(R.hi[j])}`);
  // the last episode that ended at or before this move
  let k = -1;
  for (let i = 0; i < R.ep.length; i += 2) { if (R.ep[i] > s) break; k = i; }
  const r2 = $("r-score");
  r2.replaceChildren();
  if (k < 0) {
    r2.textContent = "no episode has ended yet";
    F2.mark.setAttribute("visibility", "hidden");
  } else {
    r2.append(`episode ended at move ${int(R.ep[k])}: score `);
    ht("b", null, milli(R.ep[k + 1]), r2);
    F2.mark.setAttribute("cx", F2.x(R.ep[k])); F2.mark.setAttribute("cy", F2.y(R.ep[k + 1] / 1000));
    F2.mark.setAttribute("visibility", "visible");
  }
}
function hideStep() {
  state.step = null;
  for (const f of [F1, F2]) if (f && f.cross) f.cross.setAttribute("visibility", "hidden");
  if (F2 && F2.mark) F2.mark.setAttribute("visibility", "hidden");
  defaultReadouts();
}
function attachCross(f, card) {
  f.cross = sv("line", { class: "cross", y1: f.m.t, y2: f.H - f.m.b, visibility: "hidden" }, f.svg);
  const ov = sv("rect", { x: f.m.l, y: 0, width: f.W - f.m.l - f.m.r, height: f.H, fill: "transparent" }, f.svg);
  f.svg.setAttribute("tabindex", "0");
  f.svg.setAttribute("aria-label", f.svg.getAttribute("aria-label") + ". Arrow keys move along the moves, Shift for 100.");
  const stepOf = (e) => {
    const b = f.svg.getBoundingClientRect();
    const v = f.o.x0 + ((e.clientX - b.left - f.m.l) / (f.W - f.m.l - f.m.r)) * (f.o.x1 - f.o.x0);
    return Math.round(v);
  };
  ov.addEventListener("pointermove", (e) => showStep(stepOf(e)));
  ov.addEventListener("pointerdown", (e) => showStep(stepOf(e)));
  ov.addEventListener("pointerleave", (e) => { if (e.pointerType === "mouse") hideStep(); });
  f.svg.addEventListener("keydown", (e) => {
    const B = cur().block, s = state.step === null ? 0 : state.step;
    const big = e.shiftKey ? 10 * B : B;
    let n = null;
    if (e.key === "ArrowRight") n = s + big;
    else if (e.key === "ArrowLeft") n = s - big;
    else if (e.key === "Home") n = 0;
    else if (e.key === "End") n = xEnd() - 1;
    else if (e.key === "Escape") { hideStep(); return; }
    if (n === null) return;
    e.preventDefault();
    showStep(n);
  });
  f.svg.addEventListener("blur", () => hideStep());
}

// ---------- card 3: every run's average note against its average score ----------
function drawLevel() {
  const D = cur();
  const p = $("p-level");
  const f = frame(p, { x0: -0.05, x1: 1.12, y0: 0, y1: 1, height: narrow() ? 145 : 196, yticks: [0, 0.5, 1],
    xticks: [0, 0.5, 1], xlabel: "average note over the run", ylabel: "average score",
    aria: `Every run's average note against its average score, ${D.name}; ${NAME[state.arm]} highlighted` });
  const tip = $("c-level").querySelector(".tip") || ht("div", { class: "tip", role: "status" }, null, $("c-level"));
  const order = ARMS.filter((a) => a !== state.arm).concat([state.arm]);  // the selected way on top
  const pts = [];
  for (const a of order) {
    const on = a === state.arm;
    D.arms[a].runs.forEach((R, i) => {
      const cx = f.x(R.level / 1000), cy = f.y(parseFloat(R.aer));
      sv("circle", { class: on ? "pt on" : "pt", cx, cy, r: on ? 4.5 : 3.5, "data-arm": a, "data-run": i }, f.svg);
      pts.push({ a, i, R, cx, cy });
    });
  }
  const R = run();
  sv("circle", { class: "ring", cx: f.x(R.level / 1000), cy: f.y(parseFloat(R.aer)), r: 7.5 }, f.svg);
  // one overlay picks the nearest dot (within 14 px), so dots in a dense cloud can all be reached
  const hov = sv("circle", { class: "ring", r: 6, visibility: "hidden" }, f.svg);
  const ov = sv("rect", { class: "hit", x: 0, y: 0, width: f.W, height: f.H }, f.svg);
  const nearest = (e) => {
    const b = f.svg.getBoundingClientRect(), px = e.clientX - b.left, py = e.clientY - b.top;
    let best = null, bd = 14 * 14;
    for (const q of pts) {
      const d = (q.cx - px) ** 2 + (q.cy - py) ** 2;
      if (d <= bd) { bd = d; best = q; }  // ties go to the later dot: the one drawn on top
    }
    return best;
  };
  const off = () => { tip.style.display = "none"; hov.setAttribute("visibility", "hidden"); ov.style.cursor = "default"; };
  ov.addEventListener("pointermove", (e) => {
    const q = nearest(e);
    if (!q) { off(); return; }
    hov.setAttribute("cx", q.cx); hov.setAttribute("cy", q.cy); hov.setAttribute("visibility", "visible");
    ov.style.cursor = "pointer";
    tip.textContent = `${NAME[q.a]}, run ${q.i + 1}: average note ${milli(q.R.level)}, score ${q.R.aer}`;
    tip.style.display = "block";
    const pb = f.svg.getBoundingClientRect(), cb = $("c-level").getBoundingClientRect();
    let left = pb.left - cb.left + q.cx + 10;
    if (left + tip.offsetWidth > cb.width - 4) left = pb.left - cb.left + q.cx - tip.offsetWidth - 10;
    tip.style.left = left + "px";
    tip.style.top = (pb.top - cb.top + q.cy - 30) + "px";
  });
  ov.addEventListener("pointerleave", off);
  ov.addEventListener("click", (e) => { const q = nearest(e); off(); if (q) select({ arm: q.a, run: q.i }); });
  // direct labels at each cloud: left of the leftmost run, at the mean height (zero: right of its column)
  for (const a of ARMS) {
    const runs = D.arms[a].runs;
    const xs = runs.map((r) => r.level / 1000), ys = runs.map((r) => parseFloat(r.aer));
    const ym = ys.reduce((s, v) => s + v, 0) / ys.length;
    let x, anchor, yy = f.y(ym) + 4;
    if (a === "zero") { x = f.x(Math.max(...xs)) + 10; anchor = "start"; }
    else if (a === "frozen") { x = f.x(Math.min(...xs)) - 8; anchor = "end"; }
    else if (a === "normal") { x = f.x(Math.min(...xs)) - 10; anchor = "end"; }
    else { x = f.x(Math.max(...xs)); anchor = "end"; yy = f.y(Math.min(...ys)) + 16; }
    sv("text", { class: "dlabel", x, y: yy, "text-anchor": anchor }, f.svg).textContent = NAME[a];
  }
  $("lv-on").textContent = NAME[state.arm];
}

// ---------- the result tiles ----------
function drawTiles() {
  const A = arm(), R = run(), t = $("tiles");
  t.replaceChildren();
  const tile = (label, value, sub) => {
    const d = ht("div", { class: "tile" }, null, t);
    ht("div", { class: "label" }, label, d);
    ht("div", { class: "value" }, value, d);
    ht("div", { class: "sub" }, sub, d);
  };
  tile(`ours, ${NAME[state.arm]}`, A.mean, state.arm === "normal" ? "the reference" : `normal: ${cur().arms.normal.mean}`);
  tile("paper, Table 11", A.paper ? A.paper[0] : "–", A.paper ? `spread ± ${A.paper[1]}` : "not in the paper");
  tile(`run ${state.run + 1}`, R.aer, `${int(R.eps)} episodes`);
  const s = $("say-score");
  s.replaceChildren();
  s.append(SAY[state.arm] + ` Average of the 20 runs in the first and last ${int(cur().window)} moves: `);
  ht("b", null, milli(A.first_win), s);
  s.append(" and ");
  ht("b", null, milli(A.last_win), s);
  s.append(".");
}

function renderAll() {
  if (!cur()) return;
  $("rule").innerHTML = RULE[state.arm];
  drawNote();
  drawScore();
  drawTiles();
  drawLevel();
  if (state.step !== null && state.step < xEnd()) showStep(state.step); else hideStep();
}

// ---------- controls ----------
async function load(task) {
  if (!DATA[task]) DATA[task] = await (await fetch(FILES[task])).json();
  return DATA[task];
}
function drawGuide() {
  const g = state.guide;
  for (const b of $("guide").querySelectorAll("button[data-step]"))
    b.setAttribute("aria-pressed", String(Number(b.dataset.step) === g));
  for (const s of $("g-say").querySelectorAll("span[data-say]")) s.hidden = Number(s.dataset.say) !== (g || 0);
  for (const c of document.querySelectorAll(".card")) c.classList.toggle("lit", g !== null && c.id === GUIDE[g].card);
}
async function guide(n) {
  try {
    const D = await load("sc");
    await select({ task: "sc", arm: GUIDE[n].arm, run: D.typical_run, zoom: "all", guide: n });
  } catch (err) {
    for (const p of document.querySelectorAll(".plot")) p.textContent = "The chart data could not be loaded.";
  }
}
async function select(change) {
  // a change of task or of the way of writing ends the guide step; run, zoom and dot clicks on the same way keep it
  if (!("guide" in change) && ((change.task && change.task !== state.task) || (change.arm && change.arm !== state.arm)))
    change.guide = null;
  Object.assign(state, change);
  for (const [id, key] of [["seg-task", "task"], ["seg-arm", "arm"], ["seg-zoom", "zoom"]])
    for (const b of $(id).querySelectorAll("button")) b.setAttribute("aria-pressed", String(b.dataset.v === state[key]));
  drawGuide();
  $("run").value = state.run + 1;
  $("run-out").textContent = `run ${state.run + 1} of 20`;
  try {
    await load(state.task);
  } catch (err) {
    for (const p of document.querySelectorAll(".plot")) p.textContent = "The chart data could not be loaded.";
    return;
  }
  renderAll();
}
function wire() {
  for (const [id, key] of [["seg-task", "task"], ["seg-arm", "arm"], ["seg-zoom", "zoom"]])
    for (const b of $(id).querySelectorAll("button")) b.addEventListener("click", () => select({ [key]: b.dataset.v }));
  for (const b of $("guide").querySelectorAll("button[data-step]"))
    b.addEventListener("click", () => guide(Number(b.dataset.step)));
  const setRun = (v) => select({ run: Math.max(0, Math.min(19, v)) });
  $("run").addEventListener("input", () => setRun(parseInt($("run").value, 10) - 1));
  $("prev").addEventListener("click", () => setRun(state.run - 1));
  $("next").addEventListener("click", () => setRun(state.run + 1));
  const btn = $("theme"), modes = ["auto", "light", "dark"];
  let mode = 0;
  btn.addEventListener("click", () => {
    mode = (mode + 1) % 3;
    if (modes[mode] === "auto") delete document.documentElement.dataset.theme;
    else document.documentElement.dataset.theme = modes[mode];
    btn.textContent = `Theme: ${modes[mode]}`;
    btn.setAttribute("aria-label", modes[mode] === "auto" ? "Colour theme: follows your system" : `Colour theme: ${modes[mode]}`);
  });
}

(function main() {
  wire();
  select({});
  let last = document.querySelector("main").clientWidth, timer = null;
  new ResizeObserver(() => {
    const w = document.querySelector("main").clientWidth;
    if (w === last) return;
    last = w;
    clearTimeout(timer);
    timer = setTimeout(renderAll, 120);
  }).observe(document.querySelector("main"));
})();
