"use strict";
/* ShapeVision — dependency-free SVG charts + DOM helpers.
   CSP-safe: no inline style attributes are ever written (only CSSOM and SVG presentation attributes). */
const $ = (s, r = document) => r.querySelector(s);
const $$ = (s, r = document) => [...r.querySelectorAll(s)];
const SVGNS = "http://www.w3.org/2000/svg";
const fmt = (v, d = 3) => (v === null || v === undefined || Number.isNaN(v)) ? "—" : Number(v).toFixed(d);

function el(tag, attrs = {}, ...kids) {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (k === "class") e.className = v;
    else if (k === "text") e.textContent = v;
    else if (k.startsWith("on")) e.addEventListener(k.slice(2), v);
    else if (v !== false && v != null) e.setAttribute(k, v);
  }
  for (const c of kids.flat()) if (c != null && c !== false) e.append(c.nodeType ? c : document.createTextNode(c));
  return e;
}
function svg(tag, attrs = {}, ...kids) {
  const e = document.createElementNS(SVGNS, tag);
  for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
  for (const c of kids.flat()) if (c != null && c !== false) e.append(c.nodeType ? c : document.createTextNode(c));
  return e;
}
function icon(id, cls = "") {
  const s = svg("svg", {class: "ico " + cls, "aria-hidden": "true"});
  s.append(svg("use", {href: "#i-" + id}));
  return s;
}

/* ---------- tooltip ---------- */
const Tip = (() => {
  let node = null;
  const get = () => node || (node = $("#tip"));
  return {
    show(evt, title, rows = []) {
      const t = get(); if (!t) return;
      t.replaceChildren(el("b", {text: title}), ...rows.map(r => el("div", {class: "t-row"},
        el("span", {}, r.color ? el("i", {style: null}) : null, r.label), el("b", {text: r.value}))));
      $$("i", t).forEach((i, k) => { const r = rows.filter(x => x.color)[k]; if (r) i.style.setProperty("--bar", r.color); });
      t.hidden = false; this.move(evt);
    },
    move(evt) {
      const t = get(); if (!t || t.hidden) return;
      const pad = 14, w = t.offsetWidth, h = t.offsetHeight;
      let x = evt.clientX + pad, y = evt.clientY + pad;
      if (x + w > innerWidth - 8) x = evt.clientX - w - pad;
      if (y + h > innerHeight - 8) y = evt.clientY - h - pad;
      t.style.left = Math.max(8, x) + "px"; t.style.top = Math.max(8, y) + "px";
    },
    hide() { const t = get(); if (t) t.hidden = true; },
  };
})();
function hover(node, title, rows) {
  node.addEventListener("mouseenter", e => Tip.show(e, title, rows));
  node.addEventListener("mousemove", e => Tip.move(e));
  node.addEventListener("mouseleave", () => Tip.hide());
  node.addEventListener("focus", () => { const r = node.getBoundingClientRect(); Tip.show({clientX: r.left + r.width / 2, clientY: r.top}, title, rows); });
  node.addEventListener("blur", () => Tip.hide());
}

/* ---------- responsive mount: re-render at the real pixel width ---------- */
function mount(host, render) {
  let last = -1;
  const draw = () => {
    const w = Math.floor(host.clientWidth);
    if (w < 10 || w === last) return;
    last = w; host.replaceChildren(render(w));
  };
  host.replaceChildren();
  if (host._ro) host._ro.disconnect();
  if ("ResizeObserver" in window) { host._ro = new ResizeObserver(draw); host._ro.observe(host); }
  draw();
}
function niceMax(v) {
  if (v <= 0) return 1;
  const p = Math.pow(10, Math.floor(Math.log10(v))), n = v / p;
  return (n <= 1 ? 1 : n <= 2 ? 2 : n <= 2.5 ? 2.5 : n <= 5 ? 5 : 10) * p;
}
function ticks(min, max, n = 4) { const out = []; for (let i = 0; i <= n; i++) out.push(min + (max - min) * i / n); return out; }
const trunc = (s, n) => s.length > n ? s.slice(0, n - 1) + "…" : s;

/* ---------- horizontal bars (optionally with ± error and negative values) ---------- */
function hbar(host, items, o = {}) {
  const fmtv = o.fmtv || (v => fmt(v, 2)), rowH = o.rowH || 28, barH = o.barH || 14;
  mount(host, W => {
    const narrow = W < 420;
    const labelW = Math.min(narrow ? 96 : 150, Math.max(50, Math.max(...items.map(i => i.label.length)) * 6.4));
    const valW = o.err ? 78 : 46, H = items.length * rowH + 6;
    const lo = Math.min(0, ...items.map(i => i.value - (o.err ? (i.err || 0) : 0)));
    const hi = Math.max(o.max || 0, ...items.map(i => i.value + (o.err ? (i.err || 0) : 0)), 1e-9);
    const x0 = labelW + 10, x1 = W - valW, sx = v => x0 + ((v - lo) / (hi - lo)) * (x1 - x0);
    const s = svg("svg", {viewBox: `0 0 ${W} ${H}`, width: W, height: H, role: "img", "aria-label": o.aria || "Diagramme à barres"});
    if (lo < 0) s.append(svg("line", {class: "c-axis", x1: sx(0), x2: sx(0), y1: 0, y2: H}));
    items.forEach((it, i) => {
      const y = i * rowH + 3, cy = y + rowH / 2, a = sx(0), b = sx(it.value);
      const g = svg("g", {class: "c-row", tabindex: "0"});
      g.append(svg("rect", {class: "c-hover", x: 0, y, width: W, height: rowH, rx: 6}));
      g.append(svg("text", {class: "c-lab", x: labelW, y: cy + 4, "text-anchor": "end"}, trunc(it.label, narrow ? 14 : 22)));
      g.append(svg("rect", {x: Math.min(a, b), y: cy - barH / 2, width: Math.max(2, Math.abs(b - a)), height: barH, rx: 4, fill: it.color || o.color || "#365CF5"}));
      let tail = Math.max(a, b);
      if (o.err && it.err) {
        const e0 = sx(it.value - it.err), e1 = sx(it.value + it.err);
        g.append(svg("line", {x1: e0, x2: e1, y1: cy, y2: cy, stroke: "#17191F", "stroke-width": 1.5, "stroke-linecap": "round", opacity: .55}));
        g.append(svg("line", {x1: e0, x2: e0, y1: cy - 3.5, y2: cy + 3.5, stroke: "#17191F", "stroke-width": 1.5, opacity: .55}));
        g.append(svg("line", {x1: e1, x2: e1, y1: cy - 3.5, y2: cy + 3.5, stroke: "#17191F", "stroke-width": 1.5, opacity: .55}));
        tail = Math.max(tail, e1);
      }
      g.append(svg("text", {class: "c-val", x: tail + 7, y: cy + 4}, fmtv(it.value)));
      const rows = it.tip || [{label: o.valueLabel || "Valeur", value: fmtv(it.value)}];
      hover(g, it.label, rows);
      s.append(g);
    });
    return s;
  });
}

/* ---------- vertical grouped bars ---------- */
function groupedBars(host, groups, o = {}) {
  const fmtv = o.fmtv || (v => fmt(v, 3)), H = o.height || 260, minGW = o.minGroupW || 0;
  mount(host, hostW => {
    const m = {l: 40, r: 8, t: 14, b: 34}, W = Math.max(hostW, m.l + m.r + groups.length * minGW);
    const all = groups.flatMap(g => g.bars.map(b => b.value).filter(v => v != null));
    const max = o.max ?? niceMax(Math.max(...all, 1e-9) * 1.06);
    const pw = W - m.l - m.r, ph = H - m.t - m.b, sy = v => m.t + ph - (v / max) * ph;
    const s = svg("svg", {viewBox: `0 0 ${W} ${H}`, width: W, height: H, role: "img", "aria-label": o.aria || "Barres groupées"});
    ticks(0, max, 4).forEach(t => {
      s.append(svg("line", {class: "c-grid", x1: m.l, x2: W - m.r, y1: sy(t), y2: sy(t)}));
      s.append(svg("text", {class: "c-lab", x: m.l - 8, y: sy(t) + 4, "text-anchor": "end"}, fmt(t, max <= 1 ? 2 : 1)));
    });
    const gw = pw / groups.length, inner = Math.min(gw * .78, 40 * groups[0].bars.length);
    groups.forEach((g, gi) => {
      const gx = m.l + gi * gw + (gw - inner) / 2, n = g.bars.length, bw = (inner - 2 * (n - 1)) / n;
      g.bars.forEach((b, bi) => {
        if (b.value == null) return;
        const x = gx + bi * (bw + 2), y = sy(b.value), h = Math.max(1, m.t + ph - y);
        const grp = svg("g", {class: "c-row", tabindex: "0"});
        grp.append(svg("rect", {class: "c-hover", x: m.l + gi * gw, y: m.t, width: gw, height: ph, rx: 6}));
        // 4px rounded data end, square on the baseline
        const r = Math.min(4, bw / 2, h);
        grp.append(svg("path", {d: `M${x},${y + h}V${y + r}Q${x},${y} ${x + r},${y}H${x + bw - r}Q${x + bw},${y} ${x + bw},${y + r}V${y + h}Z`, fill: b.color, class: "c-bar"}));
        if (bw >= 30) grp.append(svg("text", {class: "c-val", x: x + bw / 2, y: y - 6, "text-anchor": "middle"}, fmtv(b.value)));
        hover(grp, g.label, g.bars.map(q => ({label: q.label, value: fmtv(q.value), color: q.color})));
        s.append(grp);
      });
      s.append(svg("text", {class: "c-lab strong", x: m.l + gi * gw + gw / 2, y: H - 12, "text-anchor": "middle"}, trunc(g.label, Math.max(8, Math.floor(gw / 6.8)))));
    });
    s.append(svg("line", {class: "c-axis", x1: m.l, x2: W - m.r, y1: sy(0), y2: sy(0)}));
    return s;
  });
}

/* ---------- lines with shared crosshair tooltip ---------- */
function lines(host, xs, series, o = {}) {
  const fmtv = o.fmtv || (v => fmt(v, 3)), H = o.height || 240;
  mount(host, W => {
    const m = {l: 40, r: 18, t: 16, b: 32};
    const all = series.flatMap(s => s.values.filter(v => v != null));
    const max = o.max ?? niceMax(Math.max(...all, 1e-9) * 1.06);
    const pw = W - m.l - m.r, ph = H - m.t - m.b, sy = v => m.t + ph - (v / max) * ph;
    const sx = i => m.l + (xs.length === 1 ? pw / 2 : 24 + (i / (xs.length - 1)) * (pw - 48));
    const s = svg("svg", {viewBox: `0 0 ${W} ${H}`, width: W, height: H, role: "img", "aria-label": o.aria || "Courbes"});
    ticks(0, max, 4).forEach(t => {
      s.append(svg("line", {class: "c-grid", x1: m.l, x2: W - m.r, y1: sy(t), y2: sy(t)}));
      s.append(svg("text", {class: "c-lab", x: m.l - 8, y: sy(t) + 4, "text-anchor": "end"}, fmt(t, max <= 1 ? 2 : 1)));
    });
    xs.forEach((x, i) => s.append(svg("text", {class: "c-lab strong", x: sx(i), y: H - 10, "text-anchor": "middle"}, x)));
    const cross = svg("line", {class: "c-axis", y1: m.t, y2: m.t + ph, opacity: 0});
    s.append(cross);
    series.forEach(sr => {
      const pts = sr.values.map((v, i) => v == null ? null : [sx(i), sy(v)]).filter(Boolean);
      s.append(svg("path", {d: pts.map((p, i) => (i ? "L" : "M") + p[0] + "," + p[1]).join(""), fill: "none", stroke: sr.color, "stroke-width": 2.25, "stroke-linejoin": "round", "stroke-linecap": "round"}));
      pts.forEach(p => s.append(svg("circle", {cx: p[0], cy: p[1], r: 4.5, fill: sr.color, stroke: "#fff", "stroke-width": 2})));
    });
    const colW = pw / xs.length;
    xs.forEach((x, i) => {
      const hit = svg("rect", {class: "c-hit", x: sx(i) - colW / 2, y: m.t, width: colW, height: ph, tabindex: "0"});
      const show = e => { cross.setAttribute("x1", sx(i)); cross.setAttribute("x2", sx(i)); cross.setAttribute("opacity", 1); Tip.show(e, (o.xTitle || "K = ") + x, series.map(sr => ({label: sr.name, value: fmtv(sr.values[i]), color: sr.color}))); };
      hit.addEventListener("mouseenter", show); hit.addEventListener("mousemove", e => Tip.move(e));
      hit.addEventListener("mouseleave", () => { cross.setAttribute("opacity", 0); Tip.hide(); });
      hit.addEventListener("focus", () => { const r = hit.getBoundingClientRect(); show({clientX: r.left + r.width / 2, clientY: r.top + 20}); });
      hit.addEventListener("blur", () => { cross.setAttribute("opacity", 0); Tip.hide(); });
      s.append(hit);
    });
    return s;
  });
}

/* ---------- correlation heatmap (diverging, neutral midpoint) ---------- */
function heatColor(v) {
  const neg = [217, 83, 79], mid = [243, 245, 249], pos = [54, 92, 245], a = Math.min(1, Math.abs(v));
  const to = v < 0 ? neg : pos, c = mid.map((m, i) => Math.round(m + (to[i] - m) * a));
  return `rgb(${c[0]},${c[1]},${c[2]})`;
}
function heatmap(host, labels, matrix, o = {}) {
  const n = labels.length, split = o.split ?? -1;
  mount(host, hostW => {
    const maxLab = Math.max(...labels.map(l => l.length)), labW = Math.min(120, maxLab * 6.4 + 6);
    const top = Math.round(maxLab * 6.4 * 0.78) + 12;
    const cell = Math.max(17, Math.min(30, Math.floor((hostW - labW - 4) / n)));
    const W = labW + n * cell + 44, H = top + n * cell + 4;
    const s = svg("svg", {viewBox: `0 0 ${W} ${H}`, width: W, height: H, role: "img", "aria-label": "Matrice de corrélation entre descripteurs"});
    labels.forEach((l, i) => {
      s.append(svg("text", {class: "c-lab", x: labW - 6, y: top + i * cell + cell / 2 + 4, "text-anchor": "end"}, l));
      s.append(svg("text", {class: "c-lab", x: labW + i * cell + cell / 2 + 3, y: top - 6, "text-anchor": "start", transform: `rotate(-50 ${labW + i * cell + cell / 2 + 3} ${top - 6})`}, l));
    });
    matrix.forEach((row, i) => row.forEach((v, j) => {
      const r = svg("rect", {x: labW + j * cell + 1, y: top + i * cell + 1, width: cell - 2, height: cell - 2, rx: 3, fill: heatColor(v), tabindex: "-1"});
      hover(r, `${labels[i]} × ${labels[j]}`, [{label: "Corrélation r", value: fmt(v, 2)}]);
      s.append(r);
    }));
    if (split > 0) {
      const p = labW + split * cell, q = top + split * cell;
      s.append(svg("line", {x1: p, x2: p, y1: top, y2: H - 4, stroke: "#17191F", "stroke-opacity": .35, "stroke-width": 1.5, "stroke-dasharray": "3 3"}));
      s.append(svg("line", {x1: labW, x2: W - 4, y1: q, y2: q, stroke: "#17191F", "stroke-opacity": .35, "stroke-width": 1.5, "stroke-dasharray": "3 3"}));
    }
    return s;
  });
}
