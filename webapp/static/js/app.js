"use strict";
/* ShapeVision front-end. Nothing is hard-coded: every number comes from the Flask API (Python CBIR engine).
   Helpers ($, el, svg, fmt, charts…) live in charts.js. */
const KIND_LABEL = {shape: "Forme / contour", skeleton: "Squelette", combined: "Combiné"};
const KIND_SHORT = {shape: "Forme", skeleton: "Squelette", combined: "Combiné"};
const KIND_COLOR = {shape: "#F47230", skeleton: "#00B894", combined: "#365CF5"};
const KIND_TAG = {shape: "shape", skeleton: "skel", combined: "accent"};
const METRIC_LABEL = {euclidean: "Euclidienne", manhattan: "Manhattan", cosine: "Cosinus"};
const VIEW_LABEL = {original: "Image", contour: "Contour", skeleton: "Squelette"};
const kindLabel = k => KIND_LABEL[k] || k;
const metricLabel = m => METRIC_LABEL[m] || m;
const media = (view, name) => `/media/${view}/${encodeURIComponent(name)}`;
const lab = d => d || "?";

async function api(url, opts) {
  let r;
  try { r = await fetch(url, opts); } catch (e) { throw new Error("Serveur injoignable."); }
  let data = null;
  try { data = await r.json(); } catch (e) { /* non JSON */ }
  if (!r.ok) throw new Error((data && data.error) || `Erreur HTTP ${r.status}`);
  return data;
}
let _meta = null;
const getMeta = () => (_meta ||= api("/api/meta"));

function showAlert(msg, info = false) {
  const a = $("#alert"); if (!a) return;
  a.className = "alert" + (info ? " info" : ""); a.hidden = !msg;
  a.replaceChildren(...(msg ? [icon("alert"), el("span", {class: "a-text", text: msg})] : []));
  if (msg) a.scrollIntoView({block: "nearest", behavior: "smooth"});
}
function table(headers, rows, opts = {}) {
  const t = el("table");
  t.append(el("thead", {}, el("tr", {}, headers.map((h, i) => el("th", {class: i === 0 ? "l" : ""}, h)))));
  const tb = el("tbody");
  rows.forEach((r, ri) => tb.append(el("tr", {class: opts.best === ri ? "best" : ""},
    r.map((c, i) => el("td", {class: i === 0 ? "l" : ""}, c)))));
  t.append(tb); return t;
}
function kindTag(k) { return el("span", {class: "tag " + (KIND_TAG[k] || "")}, kindLabel(k)); }
function miniBar(value, max, color, label) {
  const bar = el("span", {class: "bar"}, el("i"));
  bar.firstChild.style.setProperty("--v", Math.max(0, Math.min(100, (max > 0 ? value / max : 0) * 100)));
  if (color) bar.firstChild.style.setProperty("--bar", color);
  return el("div", {class: "mini"}, bar, el("b", {text: label}));
}
function fname(f) { const g = f.startsWith("skel.") ? "skel" : "shape"; return {g, s: f.replace(/^(shape|skel)\./, "")}; }
const groupColor = g => g === "skel" ? KIND_COLOR.skeleton : KIND_COLOR.shape;
function kpi({ico, label, value, sub, cls = ""}) {
  return el("div", {class: "card kpi " + cls}, el("div", {class: "k-top"}, el("span", {class: "k-ico"}, icon(ico)), label),
    el("div", {class: "k-val", text: value}), sub ? el("div", {class: "k-sub", text: sub}) : null);
}
function setSeg(seg, onChange) {
  $$("button", seg).forEach(b => b.addEventListener("click", () => {
    $$("button", seg).forEach(x => x.classList.toggle("active", x === b)); onChange(b);
  }));
}
const emptyState = (ico, title, text) => el("div", {class: "empty"}, el("span", {class: "e-ico"}, icon(ico)), el("h3", {text: title}), text ? el("p", {text}) : null);

/* ---------------- shell: mobile drawer + engine status ---------------- */
(function shell() {
  const btn = $("#menuBtn"), side = $("#sidebar"), scrim = $("#scrim");
  const set = open => {
    side.classList.toggle("open", open); btn.setAttribute("aria-expanded", open);
    if (open) { scrim.hidden = false; requestAnimationFrame(() => scrim.classList.add("show")); }
    else { scrim.classList.remove("show"); setTimeout(() => { if (!side.classList.contains("open")) scrim.hidden = true; }, 200); }
  };
  btn?.addEventListener("click", () => set(!side.classList.contains("open")));
  scrim?.addEventListener("click", () => set(false));
  document.addEventListener("keydown", e => { if (e.key === "Escape") set(false); });
  $$(".nav-item").forEach(a => a.addEventListener("click", () => set(false)));
  getMeta().then(m => {
    $("#engineState").textContent = "Moteur Python actif";
    $("#engineMeta").textContent = `${m.n_images} images · ${m.dims.combined} descripteurs · index ${m.dataset_sha1}`;
  }).catch(() => { $(".live-dot")?.classList.add("off"); $("#engineState").textContent = "Moteur injoignable"; $("#engineMeta").textContent = "Vérifiez le serveur Flask."; });
})();

/* ---------------- shared: image detail dialog ---------------- */
function openDetail(name, o = {}) {
  const dlg = $("#dlg"), body = $("#dlgBody"); if (!dlg) return;
  const list = o.list || null, idx = list ? list.indexOf(name) : -1;
  body.replaceChildren(el("div", {class: "dlg-body"}, el("div", {class: "view-triple"}, [1, 2, 3].map(() => el("div", {class: "shimmer sk-sq"})))));
  if (!dlg.open) dlg.showModal();
  api(`/api/image/${encodeURIComponent(name)}`).then(d => {
    const nav = list ? [
      el("button", {class: "icon-btn", type: "button", "aria-label": "Image précédente", disabled: idx <= 0 ? "" : false, onclick: () => openDetail(list[idx - 1], o)}, icon("arrow", "flip")),
      el("button", {class: "icon-btn", type: "button", "aria-label": "Image suivante", disabled: idx >= list.length - 1 ? "" : false, onclick: () => openDetail(list[idx + 1], o)}, icon("arrow")),
    ] : [];
    const act = o.onQuery
      ? el("button", {class: "btn btn-primary", type: "button", onclick: () => { dlg.close(); o.onQuery(name); }}, icon("search"), "Utiliser comme requête")
      : el("a", {class: "btn btn-primary", href: `/search?image=${encodeURIComponent(name)}`}, icon("search"), "Rechercher des images similaires");
    const stat = (l, v) => el("div", {class: "stat"}, el("small", {text: l}), el("b", {text: v}));
    const feats = (title, obj) => el("div", {}, el("h3", {text: title}), el("div", {class: "table-wrap section-gap"}, table(["Descripteur", "Valeur"], Object.entries(obj).map(([k, v]) => [k.replace(/^(shape|skel)\./, ""), fmt(v, 4)]))));
    body.replaceChildren(
      el("div", {class: "dlg-head"},
        el("div", {}, el("h2", {id: "dlgTitle", text: d.name}), el("div", {class: "sub"}, el("span", {class: "tag accent", text: `Classe ${lab(d.label)}`}), el("span", {class: "tag", text: `${d.size[0]}×${d.size[1]} px`}))),
        el("form", {method: "dialog"}, el("button", {class: "icon-btn", "aria-label": "Fermer"}, icon("close")))),
      el("div", {class: "dlg-body"},
        el("div", {class: "triptych"}, ["original", "contour", "skeleton"].map(v => el("figure", {},
          el("div", {class: "frame"}, el("img", {src: media(v, name), alt: `${d.name} — ${VIEW_LABEL[v].toLowerCase()}`})), el("figcaption", {text: VIEW_LABEL[v]})))),
        el("div", {class: "stat-row"}, stat("Taille d'origine", `${d.size[0]}×${d.size[1]}`), stat("Image inversée", d.inverted ? "oui" : "non"),
          stat("Composantes retirées", d.removed_components), stat("Trous comblés", d.filled_holes)),
        el("div", {class: "dlg-cols"}, feats("Forme (descripteurs)", d.shape), feats("Squelette (descripteurs)", d.skeleton))),
      el("div", {class: "dlg-foot"}, el("div", {class: "card-tools"}, nav, list ? el("span", {class: "muted num", text: `${idx + 1} / ${list.length}`}) : null), act));
  }).catch(e => body.replaceChildren(el("div", {class: "dlg-head"}, el("h2", {text: "Image indisponible"}), el("form", {method: "dialog"}, el("button", {class: "icon-btn", "aria-label": "Fermer"}, icon("close")))),
    el("div", {class: "dlg-body"}, el("p", {class: "alert"}, e.message))));
}
$("#dlg")?.addEventListener("click", e => { if (e.target === e.currentTarget) e.currentTarget.close(); });
$("#pickDlg")?.addEventListener("click", e => { if (e.target === e.currentTarget) e.currentTarget.close(); });

/* ---------------- Dashboard ---------------- */
async function pageDashboard() {
  const [metaR, evalR, dsR] = await Promise.allSettled([api("/api/meta"), api("/api/evaluation"), api("/api/dataset")]);
  if (metaR.status === "rejected") { showAlert(metaR.reason.message); $("#stats").replaceChildren(); return; }
  const m = metaR.value, nCls = Object.keys(m.classes).length;
  const ev = evalR.status === "fulfilled" ? evalR.value : null;
  const ranked = ev ? [...ev.summary].sort((a, b) => b.MAP - a.MAP) : [];
  const top = ranked[0];

  const feat = kpi({ico: "trophy", label: "Meilleure MAP", cls: "featured", value: top ? fmt(top.MAP) : "—",
    sub: top ? `${kindLabel(top.kind)} · ${metricLabel(top.metric)}` : "Évaluation indisponible"});
  feat.append(el("a", {class: "btn btn-white btn-sm k-cta", href: "/search"}, icon("search", "sm"), "Lancer une recherche"));
  $("#stats").replaceChildren(feat,
    kpi({ico: "dataset", label: "Images indexées", value: m.n_images, sub: m.n_errors ? `${m.n_errors} image(s) ignorée(s)` : "Aucune image ignorée"}),
    kpi({ico: "layers", label: "Classes", value: nCls, sub: "Catégories du jeu de données"}),
    kpi({ico: "shape", label: "Descripteurs forme", value: m.dims.shape, cls: "shape", sub: "Contour et géométrie"}),
    kpi({ico: "skeleton", label: "Descripteurs squelette", value: m.dims.skeleton, cls: "skel", sub: "Structure topologique"}));

  const counts = Object.entries(m.classes).sort((a, b) => b[1] - a[1] || a[0].localeCompare(b[0]));
  $("#classSub").textContent = `${m.n_images} images réparties en ${nCls} classes.`;
  hbar($("#classChart"), counts.map(([k, v]) => ({label: k, value: v, color: "#365CF5", tip: [{label: "Images", value: String(v)}, {label: "Part du jeu", value: fmt(100 * v / m.n_images, 1) + " %"}]})),
    {fmtv: v => String(v), valueLabel: "Images", aria: "Nombre d'images par classe"});

  if (ev) {
    const metrics = [...new Set(ev.summary.map(r => r.metric))], kinds = ["shape", "skeleton", "combined"].filter(k => ev.summary.some(r => r.kind === k));
    $("#perfChart").before(el("div", {class: "legend"}, kinds.map(k => { const s = el("span", {}, el("i"), KIND_SHORT[k]); s.firstChild.style.setProperty("--bar", KIND_COLOR[k]); return s; })));
    groupedBars($("#perfChart"), metrics.map(mt => ({label: metricLabel(mt), bars: kinds.map(k => {
      const r = ev.summary.find(x => x.kind === k && x.metric === mt); return {label: KIND_SHORT[k], value: r ? r.MAP : null, color: KIND_COLOR[k]};
    })})), {fmtv: v => fmt(v, 3), aria: "MAP par distance et par vecteur", max: 1});
    $("#bestTable").replaceChildren(table(["Vecteur", "Distance", "MAP", "P@10", "R@10"],
      ranked.slice(0, 5).map(r => [kindTag(r.kind), metricLabel(r.metric), fmt(r.MAP), fmt(r["P@10"]), fmt(r["R@10"])]), {best: 0}));
  } else {
    const msg = evalR.reason.message;
    $("#perfChart").replaceChildren(emptyState("evaluation", "Pas de résultats d'évaluation", msg));
    $("#bestTable").replaceChildren(emptyState("evaluation", "Pas de résultats d'évaluation", msg));
  }

  if (dsR.status === "fulfilled") {
    const seen = new Map(); dsR.value.forEach(d => { if (!seen.has(lab(d.label))) seen.set(lab(d.label), d.name); });
    $("#quick").replaceChildren(...[...seen.entries()].sort().map(([c, n]) => el("a", {class: "tile", href: `/search?image=${encodeURIComponent(n)}`, title: `Chercher des images proches de ${n}`},
      el("img", {class: "thumb-img", src: media("original", n), alt: n, loading: "lazy"}), el("span", {class: "t-meta"}, el("span", {class: "t-name", text: c})))));
  } else $("#quick").replaceChildren(emptyState("image", "Images indisponibles", dsR.reason.message));

  const rows = [];
  for (const [g, d] of Object.entries(m.params)) for (const [k, v] of Object.entries(d)) rows.push([g + "." + k, String(v)]);
  $("#params").replaceChildren(table(["Paramètre", "Valeur"], rows), el("p", {class: "muted section-gap", text: `Empreinte du jeu de données (SHA-1) : ${m.dataset_sha1}`}));
}

/* ---------------- Image Search ---------------- */
let currentView = "original", lastResp = null;
async function pageSearch() {
  const form = $("#searchForm"), file = $("#file"), drop = $("#drop"), sel = $("#imageName");
  const EXT = [".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".gif", ".webp"];
  let maxMb = 5, dataset = [];
  try {
    const m = await getMeta(); maxMb = m.max_upload_mb || 5;
    $$("[data-dim]").forEach(n => n.textContent = `${m.dims[n.dataset.dim]} desc.`);
    $$("#kSeg label").forEach(l => { if (+l.querySelector("input").value > m.max_k) l.remove(); });
  } catch (e) { showAlert(e.message); }
  try {
    dataset = await api("/api/dataset"); const groups = {};
    dataset.forEach(d => (groups[lab(d.label)] ||= []).push(d.name));
    Object.entries(groups).sort().forEach(([l, names]) => sel.append(el("optgroup", {label: `${l} (${names.length})`}, names.map(n => el("option", {value: n, text: n})))));
  } catch (e) { showAlert(e.message); }

  /* --- query source (upload or dataset image) with live preview --- */
  const empty = $(".d-empty", drop);
  const setDrop = (src, caption) => {
    $(".d-filled", drop)?.remove();
    drop.classList.toggle("filled", !!src); empty.hidden = !!src;
    $("#fileName").textContent = caption || "";
    if (!src) return;
    const clear = el("button", {type: "button", class: "clear", "aria-label": "Retirer l'image", onclick: e => { e.stopPropagation(); clearQuery(); }}, icon("close", "sm"));
    drop.append(el("div", {class: "d-filled"}, el("img", {class: "prev", src, alt: "Aperçu de la requête"}), clear));
  };
  const clearQuery = () => { file.value = ""; sel.value = ""; setDrop(null); };
  const setBase = name => { file.value = ""; sel.value = name; setDrop(media("original", name), name); };
  const setFile = f => {
    if (!f) return;
    const ext = "." + (f.name.split(".").pop() || "").toLowerCase();
    if (!EXT.includes(ext)) { clearQuery(); showAlert(`Format non autorisé (${ext}). Autorisés : ${EXT.join(", ")}.`); return; }
    if (f.size > maxMb * 1048576) { clearQuery(); showAlert(`Fichier trop volumineux (max ${maxMb} Mo).`); return; }
    showAlert(""); sel.value = "";
    const rd = new FileReader();
    rd.onload = () => setDrop(rd.result, `${f.name} · ${(f.size / 1024).toFixed(0)} Ko`);
    rd.readAsDataURL(f);
  };
  drop.addEventListener("click", () => file.click());
  drop.addEventListener("keydown", e => { if (e.target === drop && (e.key === "Enter" || e.key === " ")) { e.preventDefault(); file.click(); } });
  file.addEventListener("change", () => setFile(file.files[0]));
  sel.addEventListener("change", () => sel.value ? setBase(sel.value) : clearQuery());
  ["dragover", "dragenter"].forEach(ev => drop.addEventListener(ev, e => { e.preventDefault(); drop.classList.add("over"); }));
  ["dragleave", "drop"].forEach(ev => drop.addEventListener(ev, e => { e.preventDefault(); drop.classList.remove("over"); }));
  drop.addEventListener("drop", e => { if (e.dataTransfer.files.length) { file.files = e.dataTransfer.files; setFile(file.files[0]); } });

  /* --- dataset picker --- */
  const pick = $("#pickDlg"); let pickCls = "toutes";
  const drawPick = () => {
    const classes = ["toutes", ...[...new Set(dataset.map(d => lab(d.label)))].sort()];
    $("#pickChips").replaceChildren(...classes.map(c => el("button", {type: "button", class: "chip" + (c === pickCls ? " active" : ""), onclick: () => { pickCls = c; drawPick(); }}, c)));
    $("#pickGrid").replaceChildren(...dataset.filter(d => pickCls === "toutes" || lab(d.label) === pickCls).map(d =>
      el("button", {type: "button", class: "pick", title: d.name, onclick: () => { setBase(d.name); pick.close(); }},
        el("img", {class: "thumb-img", src: media("original", d.name), alt: d.name, loading: "lazy"}), el("span", {text: d.name}))));
  };
  $("#browseBtn").addEventListener("click", () => { if (!dataset.length) return; drawPick(); pick.showModal(); });

  /* --- search --- */
  const go = $("#go"), idle = $("#idle"), loading = $("#loading"), out = $("#out");
  const goHTML = [icon("search"), "Rechercher"];
  form.addEventListener("submit", async e => {
    e.preventDefault(); showAlert("");
    if (!file.files[0] && !sel.value) { showAlert("Choisissez une image (upload) ou une image de la base."); return; }
    if (file.files[0] && file.files[0].size > maxMb * 1048576) { showAlert(`Fichier trop volumineux (max ${maxMb} Mo).`); return; }
    go.disabled = true; go.replaceChildren(el("span", {class: "spinner"}), "Recherche…");
    idle.hidden = true; out.hidden = true; loading.hidden = false;
    try {
      const fd = new FormData(form); if (!file.files[0]) fd.delete("image");
      lastResp = await api("/api/search", {method: "POST", body: fd}); renderSearch();
    } catch (err) {
      showAlert(err.message); loading.hidden = true; out.hidden = true; idle.hidden = false;
    } finally { go.disabled = false; go.replaceChildren(...goHTML); }
  });
  setSeg($("#viewTabs"), b => { currentView = b.dataset.view; if (lastResp) renderResults(); });
  setSeg($("#qTabs"), b => { if (lastResp) $("#qImg").src = lastResp.query.views[b.dataset.view]; });
  window._useAsQuery = name => { setBase(name); form.requestSubmit(); };
  const pre = new URLSearchParams(location.search).get("image");
  if (pre && [...sel.options].some(o => o.value === pre)) { setBase(pre); form.requestSubmit(); }
}
function renderSearch() {
  const r = lastResp, q = r.query;
  $("#loading").hidden = true; $("#out").hidden = false;
  $$("#qTabs button").forEach(b => b.classList.toggle("active", b.dataset.view === "original"));
  $("#qImg").src = q.views.original; $("#qImg").alt = `Requête ${q.name}`;
  const qm = r.query_metrics, stat = (l, v, s) => el("div", {class: "stat"}, el("small", {text: l}), el("b", {text: v}), s ? el("span", {text: s}) : null);
  const stats = [stat("Temps", String(r.elapsed_ms), "ms"), stat("Résultats", String(r.hits.length), `/ K=${r.k}`)];
  if (qm) {
    stats.push(stat(`Precision@${r.k}`, fmt(qm.precision_at_k, 2)));
    stats.push(stat(`Recall@${r.k}`, qm.recall_at_k == null ? "—" : fmt(qm.recall_at_k, 2), qm.recall_at_k == null ? "indéfini" : `${qm.n_relevant_in_base} pertinentes`));
  }
  $("#qInfo").replaceChildren(
    el("div", {class: "q-title"}, el("h2", {text: q.name}), el("div", {class: "tags"},
      q.label ? el("span", {class: "tag accent", text: `Classe ${q.label}`}) : el("span", {class: "tag", text: "Image externe"}),
      kindTag(r.kind), el("span", {class: "tag", text: metricLabel(r.metric)}))),
    el("div", {class: "stat-row"}, stats),
    el("p", {class: "muted", text: q.in_index ? "Cette image appartient à la base : elle est exclue des résultats." : "Image externe : aucune exclusion nécessaire, la pertinence par classe n'est pas évaluée."}));
  $("#resSub").textContent = `${r.hits.length} images les plus proches · ${kindLabel(r.kind)} · distance ${metricLabel(r.metric).toLowerCase()}`;
  $("#relNote").hidden = !q.label;
  renderResults();
  if (innerWidth < 1024) $("#out").scrollIntoView({behavior: "smooth", block: "start"});
}
function renderResults() {
  const hits = lastResp.hits, dmax = Math.max(...hits.map(h => h.distance), 1e-12), names = hits.map(h => h.name);
  $("#results").replaceChildren(...hits.map((h, i) => {
    const sim = el("span", {class: "sim", title: "Proximité relative au sein de ce classement"}, el("i"));
    sim.firstChild.style.setProperty("--v", Math.max(4, (1 - h.distance / dmax) * 100));
    return el("button", {type: "button", class: "res" + (i === 0 ? " top" : ""), title: `Détails de ${h.name}`, onclick: () => openDetail(h.name, {list: names, onQuery: window._useAsQuery})},
      el("img", {class: "thumb-img", src: media(currentView, h.name), alt: `${h.name} (${VIEW_LABEL[currentView].toLowerCase()})`, loading: "lazy"}),
      el("span", {class: "rank", text: `#${h.rank}`}),
      h.relevant === true ? el("span", {class: "flag ok", title: "Même classe"}, icon("check")) : h.relevant === false ? el("span", {class: "flag ko", title: "Autre classe"}, icon("x")) : null,
      el("span", {class: "meta"}, el("span", {class: "name", text: h.name}),
        el("span", {class: "line"}, el("span", {class: "tag", text: lab(h.label)}), el("span", {class: "dist", text: `d = ${h.distance.toFixed(4)}`})), sim));
  }));
}

/* ---------------- Dataset Explorer ---------------- */
async function pageDataset() {
  let ds; const st = {view: "original", cls: "toutes", q: ""};
  try { ds = await api("/api/dataset"); } catch (e) { showAlert(e.message); $("#grid").replaceChildren(); return; }
  const classes = [...new Set(ds.map(d => lab(d.label)))].sort();
  const count = c => c === "toutes" ? ds.length : ds.filter(d => lab(d.label) === c).length;
  const drawChips = () => $("#chips").replaceChildren(...["toutes", ...classes].map(c =>
    el("button", {type: "button", class: "chip" + (c === st.cls ? " active" : ""), onclick: () => { st.cls = c; drawChips(); drawGrid(); }}, c === "toutes" ? "Toutes" : c, el("em", {text: count(c)}))));
  const drawGrid = () => {
    const q = st.q.trim().toLowerCase();
    const items = ds.filter(d => (st.cls === "toutes" || lab(d.label) === st.cls) && (!q || d.name.toLowerCase().includes(q)));
    const names = items.map(d => d.name);
    $("#countLine").textContent = `${items.length} image${items.length > 1 ? "s" : ""}${st.cls !== "toutes" ? ` · classe ${st.cls}` : ""}${q ? ` · « ${st.q.trim()} »` : ""}`;
    $("#noMatch").hidden = items.length > 0; $("#grid").hidden = items.length === 0;
    $("#grid").replaceChildren(...items.map(d => el("button", {type: "button", class: "tile", onclick: () => openDetail(d.name, {list: names})},
      el("img", {class: "thumb-img", src: media(st.view, d.name), alt: `${d.name} (${VIEW_LABEL[st.view].toLowerCase()})`, loading: "lazy"}),
      el("span", {class: "t-meta"}, el("span", {class: "t-name", text: d.name}), el("span", {class: "t-cls", text: lab(d.label)})))));
  };
  setSeg($("#viewTabs"), b => { st.view = b.dataset.view; drawGrid(); });
  let timer; $("#q").addEventListener("input", e => { clearTimeout(timer); timer = setTimeout(() => { st.q = e.target.value; drawGrid(); }, 120); });
  $("#resetFilters").addEventListener("click", () => { st.cls = "toutes"; st.q = ""; $("#q").value = ""; drawChips(); drawGrid(); });
  drawChips(); drawGrid();
}

/* ---------------- Descriptor Analysis ---------------- */
async function pageDescriptors() {
  let D, ds = [];
  try { [D, ds] = await Promise.all([api("/api/descriptors"), api("/api/dataset").catch(() => [])]); } catch (e) { showAlert(e.message); $("#featList").replaceChildren(); return; }
  const classes = Object.keys(D.per_class), sel = $("#feat");
  const fisherMax = Math.max(...Object.values(D.fisher), 1e-9);
  const ranked = Object.entries(D.fisher).sort((a, b) => b[1] - a[1]), rankOf = Object.fromEntries(ranked.map(([k], i) => [k, i + 1]));
  let cur = ranked[0][0], group = "all";
  D.features.forEach(f => sel.append(el("option", {value: f, text: f.replace(/^(shape|skel)\./, "") + (f.startsWith("skel.") ? "  (squelette)" : "  (forme)")})));

  const drawList = () => $("#featList").replaceChildren(...ranked.filter(([f]) => group === "all" || fname(f).g === group).map(([f, v]) => {
    const n = fname(f), row = el("button", {type: "button", class: "feat" + (f === cur ? " active" : ""), role: "option", "aria-selected": f === cur, onclick: () => select(f)},
      el("span", {class: "f-name"}, el("i"), el("span", {text: n.s})), miniBar(v, fisherMax, groupColor(n.g), fmt(v, 2)));
    row.querySelector("i").style.setProperty("--bar", groupColor(n.g)); return row;
  }));
  const drawMeans = () => {
    const n = fname(cur); sel.value = cur;
    $("#featTitle").textContent = `Moyenne par classe · ${n.s}`;
    const data = classes.map(c => ({c, m: D.per_class[c][cur][0], s: D.per_class[c][cur][1]})).sort((a, b) => b.m - a.m);
    const hi = data[0], lo = data[data.length - 1];
    const stat = (l, v, s) => el("div", {class: "stat"}, el("small", {text: l}), el("b", {text: v}), s ? el("span", {text: s}) : null);
    $("#featInsight").replaceChildren(stat("Rapport de Fisher", fmt(D.fisher[cur], 2)), stat("Rang", String(rankOf[cur]), `sur ${ranked.length}`),
      stat("Moyenne la plus haute", hi.c, fmt(hi.m, 2)), stat("Moyenne la plus basse", lo.c, fmt(lo.m, 2)));
    hbar($("#classMeans"), data.map(d => ({label: d.c, value: d.m, err: d.s, color: groupColor(n.g), tip: [{label: "Moyenne", value: fmt(d.m, 3)}, {label: "Écart-type", value: fmt(d.s, 3)}]})),
      {err: true, fmtv: v => fmt(v, 2), aria: `Moyenne de ${n.s} par classe`});
  };
  const select = f => { cur = f; drawList(); drawMeans(); };
  sel.addEventListener("change", () => select(sel.value));
  setSeg($("#groupTabs"), b => { group = b.dataset.g; drawList(); });
  drawList(); drawMeans();

  /* image preview */
  const pv = $("#prevImg");
  if (ds.length) {
    const groups = {}; ds.forEach(d => (groups[lab(d.label)] ||= []).push(d.name));
    Object.entries(groups).sort().forEach(([l, ns]) => pv.append(el("optgroup", {label: l}, ns.map(n => el("option", {value: n, text: n})))));
    const showImg = async () => {
      const name = pv.value;
      $("#prevViews").replaceChildren(...["original", "contour", "skeleton"].map(v => el("figure", {}, el("img", {src: media(v, name), alt: `${name} — ${VIEW_LABEL[v].toLowerCase()}`}), el("figcaption", {text: VIEW_LABEL[v]}))));
      try {
        const d = await api(`/api/image/${encodeURIComponent(name)}`);
        const dl = obj => el("dl", {class: "kv"}, Object.entries(obj).flatMap(([k, v]) => [el("dt", {text: k.replace(/^(shape|skel)\./, "")}), el("dd", {text: fmt(v, 3)})]));
        $("#prevVals").replaceChildren(el("div", {}, el("h3", {text: "Forme"}), el("div", {class: "section-gap"}, dl(d.shape))), el("div", {}, el("h3", {text: "Squelette"}), el("div", {class: "section-gap"}, dl(d.skeleton))));
      } catch (e) { $("#prevVals").replaceChildren(el("p", {class: "muted", text: e.message})); }
    };
    pv.addEventListener("change", showImg); showImg();
  } else $("#prevViews").replaceChildren(emptyState("image", "Aucune image", "Le jeu de données n'a pas pu être chargé."));

  /* class comparison */
  const A = $("#clsA"), B = $("#clsB");
  classes.forEach(c => { A.append(el("option", {value: c, text: c})); B.append(el("option", {value: c, text: c})); });
  A.value = classes[0]; B.value = classes[Math.min(1, classes.length - 1)];
  const drawCmp = () => {
    if (A.value === B.value) { $("#compare").replaceChildren(emptyState("descriptors", "Choisissez deux classes différentes", "La comparaison nécessite deux classes distinctes.")); return; }
    const items = D.features.map(f => {
      const [ma, sa] = D.per_class[A.value][f], [mb, sb] = D.per_class[B.value][f], p = Math.sqrt((sa * sa + sb * sb) / 2);
      const d = p > 1e-12 ? (ma - mb) / p : 0, n = fname(f);
      return {label: n.s, value: d, color: groupColor(n.g), tip: [{label: `Moyenne ${A.value}`, value: fmt(ma, 3)}, {label: `Moyenne ${B.value}`, value: fmt(mb, 3)}, {label: "Écart standardisé", value: fmt(d, 2)}]};
    }).sort((a, b) => Math.abs(b.value) - Math.abs(a.value));
    $("#compare").replaceChildren(); hbar($("#compare"), items, {fmtv: v => (v > 0 ? "+" : "") + fmt(v, 2), aria: `Écart standardisé entre ${A.value} et ${B.value}`, rowH: 24, barH: 12});
  };
  A.addEventListener("change", drawCmp); B.addEventListener("change", drawCmp); drawCmp();

  /* correlation */
  heatmap($("#heat"), D.features.map(f => fname(f).s), D.corr, {split: D.n_shape});
  const red = [];
  D.corr.forEach((row, i) => row.forEach((v, j) => { if (j > i && Math.abs(v) >= 0.9) red.push([D.features[i], D.features[j], v]); }));
  red.sort((a, b) => Math.abs(b[2]) - Math.abs(a[2]));
  $("#redundant").replaceChildren(...(red.length ? red.map(([a, b, v]) => el("div", {class: "pair"}, el("span", {text: `${fname(a).s} ↔ ${fname(b).s}`}), el("span", {class: "tag " + (v < 0 ? "bad" : "accent"), text: (v > 0 ? "+" : "") + fmt(v, 2)})))
    : [el("p", {class: "muted", text: "Aucune paire avec |r| ≥ 0,9 : les descripteurs sont peu redondants."})]));
}

/* ---------------- Evaluation ---------------- */
async function pageEvaluation() {
  let E;
  try { E = await api("/api/evaluation"); } catch (e) { $("#evalLoading").hidden = true; showAlert(e.message); return; }
  $("#evalLoading").hidden = true; $("#content").hidden = false;
  const S = E.summary, kinds = ["shape", "skeleton", "combined"].filter(k => S.some(r => r.kind === k));
  const metrics = [...new Set(S.map(r => r.metric))];
  const best = [...S].sort((a, b) => b.MAP - a.MAP)[0], bl = E.baseline && E.baseline[0];
  const cfg = `${kindLabel(best.kind)} · ${metricLabel(best.metric)}`;

  $("#evalKpis").replaceChildren(
    kpi({ico: "trophy", label: "Meilleure MAP", cls: "featured", value: fmt(best.MAP), sub: cfg}),
    kpi({ico: "evaluation", label: "Precision@10", value: fmt(best["P@10"]), sub: `P@5 ${fmt(best["P@5"])} · P@20 ${fmt(best["P@20"])}`}),
    kpi({ico: "layers", label: "Recall@10", value: fmt(best["R@10"]), sub: `R@5 ${fmt(best["R@5"])} · R@20 ${fmt(best["R@20"])}`}),
    kpi({ico: "dataset", label: "Plancher aléatoire (MAP)", value: bl ? fmt(bl.MAP) : "—", sub: bl ? `P@10 ${fmt(bl["P@10"])} · classement aléatoire` : "Non disponible"}));
  if (bl) $("#baseline").textContent = `Plancher aléatoire (classement aléatoire, graine fixe) : MAP ${fmt(bl.MAP)} · P@5 ${fmt(bl["P@5"])} · P@10 ${fmt(bl["P@10"])} · P@20 ${fmt(bl["P@20"])}.`;

  /* comparison: x = distance, bars = vector kind (colour = kind everywhere in the app) */
  $("#kindLegend").replaceChildren(...kinds.map(k => { const s = el("span", {}, el("i"), KIND_SHORT[k]); s.firstChild.style.setProperty("--bar", KIND_COLOR[k]); return s; }));
  const measures = [["MAP", "MAP"], ["P@5", "P@5"], ["P@10", "P@10"], ["P@20", "P@20"], ["R@10", "R@10"], ["top1", "Top-1"]].filter(([k]) => S.some(r => r[k] != null));
  $("#measureSeg").replaceChildren(...measures.map(([k, l], i) => el("button", {type: "button", class: i === 0 ? "active" : "", "data-m": k}, l)));
  const drawCmp = key => {
    const lbl = measures.find(m => m[0] === key)[1];
    groupedBars($("#cmpChart"), metrics.map(mt => ({label: metricLabel(mt), bars: kinds.map(k => {
      const r = S.find(x => x.kind === k && x.metric === mt); return {label: KIND_SHORT[k], value: r ? r[key] : null, color: KIND_COLOR[k]};
    })})), {max: 1, aria: `${lbl} par distance et par vecteur`});
  };
  setSeg($("#measureSeg"), b => drawCmp(b.dataset.m)); drawCmp(measures[0][0]);

  /* P@K / R@K curves for the chosen distance */
  const cm = $("#curveMetric"); metrics.forEach(m => cm.append(el("option", {value: m, text: metricLabel(m)})));
  cm.value = best.metric;
  const drawCurves = () => {
    const Ks = [5, 10, 20].filter(k => S.some(r => r[`P@${k}`] != null));
    const mk = pre => kinds.map(k => { const r = S.find(x => x.kind === k && x.metric === cm.value); return {name: KIND_SHORT[k], color: KIND_COLOR[k], values: Ks.map(q => r ? r[`${pre}@${q}`] : null)}; });
    $("#precChart").replaceChildren(); $("#recChart").replaceChildren();
    lines($("#precChart"), Ks.map(String), mk("P"), {max: 1, aria: "Precision@K"});
    lines($("#recChart"), Ks.map(String), mk("R"), {max: 1, aria: "Recall@K"});
  };
  cm.addEventListener("change", drawCurves); drawCurves();
  $("#precChart").before(el("div", {class: "legend"}, kinds.map(k => { const s = el("span", {}, el("i"), KIND_SHORT[k]); s.firstChild.style.setProperty("--bar", KIND_COLOR[k]); return s; })));

  /* full table */
  const bestMAP = Math.max(...S.map(r => r.MAP));
  $("#summary").replaceChildren(table(["Vecteur", "Distance", "P@5", "P@10", "P@20", "R@5", "R@10", "R@20", "MAP", "MAP macro", "Top-1", "Requêtes"],
    S.map(r => [kindTag(r.kind), metricLabel(r.metric), fmt(r["P@5"]), fmt(r["P@10"]), fmt(r["P@20"]), fmt(r["R@5"]), fmt(r["R@10"]), fmt(r["R@20"]), fmt(r.MAP), fmt(r.macro_MAP), fmt(r.top1), r.n_queries])));
  $$("#summary tbody tr").forEach((tr, i) => { if (S[i].MAP === bestMAP) tr.classList.add("best"); });

  /* per class */
  const pcK = $("#pcKind"), pcM = $("#pcMetric");
  [...new Set(E.per_class.map(r => r.kind))].forEach(k => pcK.append(el("option", {value: k, text: kindLabel(k)})));
  [...new Set(E.per_class.map(r => r.metric))].forEach(m => pcM.append(el("option", {value: m, text: metricLabel(m)})));
  pcK.value = best.kind; pcM.value = best.metric;
  const drawPc = () => {
    const rows = E.per_class.filter(r => r.kind === pcK.value && r.metric === pcM.value), col = KIND_COLOR[pcK.value] || "#365CF5";
    if (!rows.length) { $("#perClass").replaceChildren(emptyState("evaluation", "Pas de résultat pour cette combinaison")); return; }
    const t = table(["Classe", "AP", "P@5", "P@10", "P@20", "R@5", "R@10", "R@20"], rows.map(r => [r.class, miniBar(r.AP, 1, col, fmt(r.AP)), fmt(r["P@5"]), fmt(r["P@10"]), fmt(r["P@20"]), fmt(r["R@5"]), fmt(r["R@10"]), fmt(r["R@20"])]));
    $$("tbody tr td:nth-child(2)", t).forEach(td => td.classList.add("cell-bar")); $("#perClass").replaceChildren(t);
  };
  pcK.addEventListener("change", drawPc); pcM.addEventListener("change", drawPc); drawPc();

  /* ablation */
  if (E.ablation && E.ablation.length) {
    const A = E.ablation, top = Math.max(...A.map(r => r.MAP));
    hbar($("#ablChart"), A.map(r => ({label: r.variant, value: r.MAP, color: r.MAP === top ? "#365CF5" : "#C9CFDB",
      tip: [{label: "MAP", value: fmt(r.MAP)}, {label: "Descripteurs", value: String(r.n_features)}, {label: "Écart au meilleur", value: fmt(r.MAP - top)}]})), {max: 1, fmtv: v => fmt(v, 3), aria: "MAP par variante d'ablation"});
    const t = table(["Variante", "Nb desc.", "P@10", "R@10", "MAP", "Écart au meilleur"], A.map(r => [r.variant, r.n_features, fmt(r["P@10"]), fmt(r["R@10"]), fmt(r.MAP), r.MAP === top ? "—" : fmt(r.MAP - top)]));
    $$("tbody tr", t).forEach((tr, i) => { if (A[i].MAP === top) tr.classList.add("best"); }); $("#ablation").replaceChildren(t);
  } else $("#ablationCard").hidden = true;

  /* preprocessing */
  if (E.preprocessing && E.preprocessing.length) {
    const P = E.preprocessing, series = [["MAP_shape", "shape"], ["MAP_skeleton", "skeleton"], ["MAP_combined", "combined"]];
    $("#prepLegend").replaceChildren(...series.map(([, k]) => { const s = el("span", {}, el("i"), KIND_SHORT[k]); s.firstChild.style.setProperty("--bar", KIND_COLOR[k]); return s; }));
    $("#prepChart").classList.add("scroll");
    groupedBars($("#prepChart"), P.map(r => ({label: r.variante, bars: series.map(([c, k]) => ({label: KIND_SHORT[k], value: r[c], color: KIND_COLOR[k]}))})), {max: 1, minGroupW: 92, aria: "MAP selon le prétraitement"});
    $("#prep").replaceChildren(table(["Variante", "MAP forme", "MAP squelette", "MAP combiné", "Images"], P.map(r => [r.variante, fmt(r.MAP_shape), fmt(r.MAP_skeleton), fmt(r.MAP_combined), r.n_indexees])));
  } else $("#prepCard").hidden = true;
  if ($("#ablationCard").hidden && $("#prepCard").hidden) $("#abPrepRow").hidden = true;

  /* figures from the evaluation script (kept as-is) */
  const fig = f => el("figure", {class: "fig"}, el("img", {src: `/results/figures/${f}`, alt: f.replace(/_/g, " ").replace(".png", ""), loading: "lazy"}));
  const main = E.figures.filter(f => f !== "preprocessing_comparison.png");
  $("#figs").replaceChildren(...main.map(fig));
  if (E.figures.includes("preprocessing_comparison.png")) $("#prepFig").replaceChildren(fig("preprocessing_comparison.png"));
  if (!E.figures.length) $("#figsCard").hidden = true;
}

const PAGE = document.body.dataset.page;
({dashboard: pageDashboard, search: pageSearch, dataset: pageDataset, descriptors: pageDescriptors, evaluation: pageEvaluation})[PAGE]?.();
