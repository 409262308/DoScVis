const colors = { q: "steelblue", t: "crimson", ws: "#E6C200", sec: "grey" };

// ---- Config ----
const GRID_ROWS = 14;
const GRID_COLS = 9;
const COAST_BBOX = { lon0: 120.0, lon1: 122.0, lat0: 21.9, lat1: 25.32 };
const COAST_RES  = "h"; // 'i' | 'h'

// Globals for other helpers that expect W/H
window.W = GRID_COLS;
window.H = GRID_ROWS;

window.SEG_CELL_SIZE = 14;

// concept region selector
window.tcavRegionPixels = [];     // 0..(ROWS*COLS-1)
window.segMode = "all";
window.contourVar = "q";          // "q" | "t"
window.cvShow = { uv: true };     // u/v streamlines on/off

window.clusterCut = 0;                // 0 => auto
window.clusterMerges = [];            // list of [a,b]
window.clusterFilter = window.clusterFilter || new Set();
window.hiddenSids    = window.hiddenSids    || new Set();

let   _cachedCoast = null;        // GeoJSON cache
let _pendingMerge = null;
let   _lastSegments = null;       // for re-render on toggle

window._anchorSegmentSid = null;     // e.g. "123:4"
window._iouRange = window._iouRange || [0, 1];   // [min, max] IoU currently selected
window._locIouSlider = window._locIouSlider || null;

const concepts = { A: new Map(), B: new Map(), C: new Map() };
window.concepts = concepts;

// tcav region selector
window.tcavSummaryPixels = [];

window.tcavHiddenSids    = window.tcavHiddenSids    || new Set();
window.tcavClusterFilter = window.tcavClusterFilter || new Set();

window.tcavDateSorted = [];   // sorted unique int dates from segments
window.tcavDateIdxLo  = 0;
window.tcavDateIdxHi  = 0;
window._tcavDateSlider = null;

// Debug switch: set window.DEBUG_CLUSTER = true in console to enable logs.
function dlog(...args){ if (window.DEBUG_CLUSTER) console.log(...args); }

function fmtYmd(n){
  if (n == null) return "";
  const s = String(n);
  if (s.length !== 8) return s; 
  return `(${s.slice(0,4)}.${s.slice(4,6)}.${s.slice(6)})`;
}

class DualSlider {
  constructor(rootSel, { min=0, max=1, step=0.01, values=[min,max], width=220, height=40, fillColor="#9ecae1", onChange=null, format=(v)=>v }) {
    this.min=min; this.max=max; this.step=step; this.values=[values[0], values[1]].sort((a,b)=>a-b);
    this.onChange=onChange; this.format=format;

    const svg = d3.select(rootSel).html("")
      .append("svg").attr("width", width).attr("height", height);
    const margin = {left:10, right:10};
    const w = width - margin.left - margin.right;
    const g = svg.append("g").attr("transform", `translate(${margin.left},${height/2})`);

    const x = d3.scaleLinear().domain([min,max]).range([0,w]).clamp(true);
    this._x = x;

    // Track
    g.append("line")
      .attr("x1", 0).attr("x2", w).attr("y1", 0).attr("y2", 0)
      .attr("stroke", "#ddd").attr("stroke-width", 6).attr("stroke-linecap", "round");

    // Clickable track (move nearest handle)
    g.append("rect")
      .attr("class", "track-hit")
      .attr("x", 0).attr("y", -10).attr("width", w).attr("height", 20)
      .attr("fill", "rgba(0,0,0,0)")
      .style("cursor", "pointer")
      .on("mousedown", () => {
        const [mx] = d3.mouse(g.node());
        const v = this._quantize(x.invert(mx));
        const d0 = Math.abs(v - this.values[0]);
        const d1 = Math.abs(v - this.values[1]);
        const id = d0 <= d1 ? 0 : 1;
        this._setHandle(id, v);
      });

    // Selection fill
    const sel = g.append("rect")
      .attr("y", -3).attr("height", 6).attr("rx", 3).attr("ry", 3)
      .attr("fill", fillColor).attr("opacity", 0.9);
    this._sel = sel;

    // Handles
    const hL = g.append("circle").attr("r", 7).attr("fill", "#fff").attr("stroke", "#888").attr("stroke-width", 1.2).style("cursor","ew-resize");
    const hR = g.append("circle").attr("r", 7).attr("fill", "#fff").attr("stroke", "#444").attr("stroke-width", 1.6).style("cursor","ew-resize");
    this._handles = [hL, hR];

    // Bigger hit rects around handles
    const hitPad = 10;
    const hitL = g.append("rect").attr("y", -hitPad).attr("height", hitPad*2).attr("width", hitPad*2).attr("fill","transparent").style("cursor","ew-resize");
    const hitR = g.append("rect").attr("y", -hitPad).attr("height", hitPad*2).attr("width", hitPad*2).attr("fill","transparent").style("cursor","ew-resize");
    this._hitRects = [hitL, hitR];

    // Labels
    const lbL = g.append("text").attr("dy", -12).attr("text-anchor","middle").attr("font-size", 10).attr("fill", "#444");
    const lbR = g.append("text").attr("dy", -12).attr("text-anchor","middle").attr("font-size", 10).attr("fill", "#222");
    this._labels = [lbL, lbR];

    // separate drag behaviors for each handle
    const dragLeft = d3.drag()
      .on("start", () => { hL.attr("stroke-width", 2.0); })
      .on("drag",  () => {
        const [mx] = d3.mouse(g.node());
        this._setHandle(0, this._quantize(x.invert(mx)));
      })
      .on("end",   () => { hL.attr("stroke-width", 1.2); });

    const dragRight = d3.drag()
      .on("start", () => { hR.attr("stroke-width", 2.2); })
      .on("drag",  () => {
        const [mx] = d3.mouse(g.node());
        this._setHandle(1, this._quantize(x.invert(mx)));
      })
      .on("end",   () => { hR.attr("stroke-width", 1.6); });

    hL.call(dragLeft); hitL.call(dragLeft);
    hR.call(dragRight); hitR.call(dragRight);

    this._render();
  }

  _quantize(v) {
    if (!this.step || this.step <= 0) return Math.max(this.min, Math.min(this.max, v));
    const snapped = this.min + Math.round((v - this.min) / this.step) * this.step;
    return Math.max(this.min, Math.min(this.max, snapped));
  }

  _setHandle(id, v) {
    v = Math.max(this.min, Math.min(this.max, v));
    if (id === 0) {
      // left cannot pass right
      this.values[0] = Math.min(v, this.values[1]);
    } else {
      // right cannot pass left
      this.values[1] = Math.max(v, this.values[0]);
    }
    this._render();
    if (this.onChange) this.onChange(this.values[0], this.values[1]);
  }

  setValues(v0, v1, callChange=false) {
    this.values = [v0, v1].map(v => Math.max(this.min, Math.min(this.max, v))).sort((a,b)=>a-b);
    this._render();
    if (callChange && this.onChange) this.onChange(this.values[0], this.values[1]);
  }

  setRange(min, max) {
    this.min = min; this.max = max;
    this._x.domain([min, max]);
    this.setValues(min, max, true);
  }

  _render() {
    const [v0, v1] = this.values;
    const x0 = this._x(v0), x1 = this._x(v1);
    this._sel.attr("x", x0).attr("width", Math.max(2, x1 - x0));
    this._handles[0].attr("cx", x0).attr("cy", 0);
    this._handles[1].attr("cx", x1).attr("cy", 0);
    this._labels[0].attr("x", x0).text(this.format(v0));
    this._labels[1].attr("x", x1).text(this.format(v1));
    this._hitRects[0].attr("x", x0 - 10);
    this._hitRects[1].attr("x", x1 - 10);
  }
}

// Accepts either flat [126] or nested [14][9]; returns flat Uint8Array[126]
function flattenMaskto126(mask) {
  if (!mask) return new Uint8Array(126);

  // already flat 126-length array
  if (Array.isArray(mask) && mask.length === 126 && !Array.isArray(mask[0])) {
    const out = new Uint8Array(126);
    for (let i = 0; i < 126; i++) out[i] = mask[i] ? 1 : 0;
    return out;
  }

  // nested H×W array (e.g., 14×9)
  const H = mask.length || 0;
  const W = H ? (mask[0]?.length || 0) : 0;
  const out = new Uint8Array(H * W);
  let k = 0;
  for (let r = 0; r < H; r++) {
    const row = mask[r] || [];
    for (let c = 0; c < W; c++, k++) {
      out[k] = row[c] ? 1 : 0;
    }
  }
  return out;
}

// IoU between two binary masks of the same length
function maskIoU(m1, m2) {
  const n = Math.min(m1.length, m2.length);
  let inter = 0, uni = 0;
  for (let i = 0; i < n; i++) {
    const a = !!m1[i], b = !!m2[i];
    if (a || b) uni++;
    if (a && b) inter++;
  }
  return uni ? inter / uni : 0;
}

function resetClusterState({keepCut=true} = {}){
  if (!keepCut) window.clusterCut = 0;
  window.clusterMerges = [];
  window.clusterFilter.clear();
}

function wireSegModeDropdown(){
  const sel = document.getElementById("seg-mode");
  if (!sel) return;
  sel.value = "all";
  window.segMode = "all";
  sel.addEventListener("change", () => {
    window.segMode = sel.value || "all";
    resetClusterState({keepCut:true});    
    // re-compute segments for the same lasso if any
    if (Array.isArray(window.tcavRegionPixels) && window.tcavRegionPixels.length) {
      requestSegments(window.tcavRegionPixels);
    }
  });
}

function getActiveConceptId(){
  return document.querySelector('input[name="concept"]:checked')?.value || "A";
}

function sidOf(seg){ return seg.sid || `${seg.id_inst}:${seg.id_seg}`; }

function zeros(H,W){ const a=Array(H); for(let r=0;r<H;r++) a[r]=Array(W).fill(0); return a; }

// Compute mean q/t/u/v over a list of segments (masked mean)
function meanMats(segList){
  const H = GRID_ROWS, W = GRID_COLS;
  const sums = { q: zeros(H,W), t: zeros(H,W), u: zeros(H,W), v: zeros(H,W) };
  const cnt = zeros(H,W);

  segList.forEach(s=>{
    const m=s.mask, q=s.q, t=s.t, u=s.u, v=s.v;
    for(let r=0;r<H;r++){
      for(let c=0;c<W;c++){
        if (m[r][c]) {
          sums.q[r][c]+=q[r][c]; sums.t[r][c]+=t[r][c];
          sums.u[r][c]+=u[r][c]; sums.v[r][c]+=v[r][c];
          cnt[r][c] += 1;
        }
      }
    }
  });

  const out = { q: zeros(H,W), t: zeros(H,W), u: zeros(H,W), v: zeros(H,W) };
  for(let r=0;r<H;r++) for(let c=0;c<W;c++){
    if (cnt[r][c]>0){
      out.q[r][c]=sums.q[r][c]/cnt[r][c];
      out.t[r][c]=sums.t[r][c]/cnt[r][c];
      out.u[r][c]=sums.u[r][c]/cnt[r][c];
      out.v[r][c]=sums.v[r][c]/cnt[r][c];
    } else {
      out.q[r][c]=out.t[r][c]=out.u[r][c]=out.v[r][c]=null;
    }
  }
  return out;
}

function updateConceptViewer(){
  ["A","B","C"].forEach(k=>{
    const segs = Array.from(concepts[k].values());
    const countEl = document.getElementById(`count-${k}`);
    const contEl  = document.getElementById(`mean-${k}`);
    const histEl  = document.getElementById(`hist-${k}`);

    if (countEl) countEl.textContent = String(segs.length);
    if (contEl) contEl.innerHTML = "";
    if (histEl) histEl.innerHTML = "";

    // If no segments for this concept, nothing more to draw
    if (!segs.length || !contEl) return;

    const mats = meanMats(segs);
    drawContourandStreamlines(contEl, mats, window.cvShow);
    overlayCoastOnMean(contEl);
    drawConceptHistogram(k, segs);
  });
}

function addSegmentsToActiveConcept(segList){
  const target = getActiveConceptId();
  const others = Object.keys(concepts).filter(k => k !== target);
  let added = 0;
  for (const seg of segList){
    const s = sidOf(seg);
    // exclusivity: skip if in any other concept
    if (others.some(k => concepts[k].has(s))) continue;
    concepts[target].set(s, seg);
    added++;
  }
  if (added) updateConceptViewer();
}

function resetActiveConcept() {
  const key = getActiveConceptId();        // "A" | "B" | "C"
  const map = concepts[key];
  if (!map) return;

  // clear all segments in this concept
  map.clear();

  // update viewer (removes mean + hist) and re-show those segments in Features
  updateConceptViewer();
  renderSegments();    // uses window._lastSegments internally
}

function inAnyConcept(sid){
  const c = window.concepts;
  return !!(c && (
    (c.A && c.A.has(sid)) ||
    (c.B && c.B.has(sid)) ||
    (c.C && c.C.has(sid))
  ));
}

function autoFillConcepts() {
  // Concepts we manage
  const allKeys   = ["A", "B", "C"];
  const emptyKeys = allKeys.filter(k => !concepts[k] || concepts[k].size === 0);

  // Nothing to do if all concepts already have segments
  if (!emptyKeys.length) {
    console.log("[Auto] No empty concepts to fill.");
    return;
  }

  const allSegs = Array.isArray(window._lastSegments) ? window._lastSegments : [];
  if (!allSegs.length) {
    console.warn("[Auto] No segments available. Run segmentation first (select region + Segments).");
    return;
  }

  window.hiddenSids = window.hiddenSids || new Set();

  // Candidate pool: any segment from the last SLIC run
  // - not already in ANY concept
  // - not explicitly hidden by the user (red ×)
  let pool = allSegs.filter(seg => {
    const s = sidOf(seg);
    return !inAnyConcept(s) && !window.hiddenSids.has(s);
  });

  if (!pool.length) {
    console.warn("[Auto] No free segments left to assign (all are in concepts or hidden).");
    return;
  }

  // Shuffle pool (Fisher–Yates) so selection is random
  for (let i = pool.length - 1; i > 0; i--) {
    const j = Math.floor(Math.random() * (i + 1));
    [pool[i], pool[j]] = [pool[j], pool[i]];
  }

  // Decide how many segments per empty concept
  // - roughly even share of the pool
  // - but not more than 30 per concept (just a safety cap)
  const rawPerConcept = Math.floor(pool.length / emptyKeys.length);
  const perConcept = Math.max(1, Math.min(rawPerConcept || 1, 30));

  console.log("[Auto] empty concepts:", emptyKeys,
              "pool size:", pool.length,
              "perConcept:", perConcept);

  let idx = 0;
  for (const key of emptyKeys) {
    let assigned = 0;
    while (assigned < perConcept && idx < pool.length) {
      const seg = pool[idx++];
      const sid = sidOf(seg);

      // FINAL guard: never allow intersection between concepts
      if (inAnyConcept(sid) || window.hiddenSids.has(sid)) continue;

      concepts[key].set(sid, seg);
      assigned++;
    }
    console.log(`[Auto] assigned ${assigned} segments to concept ${key}`);
  }

  // Refresh Concept Viewer and Features panel
  updateConceptViewer();
  renderSegments();  // uses window._lastSegments + inAnyConcept() filter
  window.autoLastRun = { emptyKeys, poolSize: pool.length, perConcept };
}

// flatten 14x9 mask → [126] row-major 0/1
function flattenMask14x9(mask){
  const H = mask?.length || 0, W = H ? (mask[0]?.length || 0) : 0;
  const flat = new Array(H * W);
  let k = 0;
  for (let r = 0; r < H; r++) for (let c = 0; c < W; c++) flat[k++] = mask[r][c] ? 1 : 0;
  return flat;
}

// turn a concept Map into a compact list of {inst, seg, mask_flat}
function serializeConcept(conceptKey){
  const segs = Array.from((window.concepts?.[conceptKey] || new Map()).values());
  return segs.map(s => ({
    inst: s.id_inst,        // instance id
    seg:  s.id_seg,         // segment id
    mask_flat: flattenMask14x9(s.mask)  // 126-length 0/1
  }));
}

function serializeAllInputSegments() {
  const segs = Array.isArray(window._lastSegments) ? window._lastSegments : [];
  return segs.map(s => ({
    inst: (s.id_inst ?? s.inst),
    seg:  (s.id_seg  ?? s.seg),
    mask_flat: flattenMask14x9(s.mask)   // -> 126-length 0/1
  }));
}

// ---------- Cluster pills under the dendrogram ----------
function renderClusterPills(segments){
  const box = d3.select("#cluster-pills").html("");
  if (!segments || !segments.length) return;

  const counts = {};
  for (const s of segments){
    const cid = (s.cluster ?? 0);
    counts[cid] = (counts[cid] || 0) + 1;
  }
  const ids = Object.keys(counts).map(Number).sort((a,b)=>a-b);

  ids.forEach(cid=>{
    const active = window.clusterFilter.has(cid);
    const pill = box.append("div")
      .attr("class","cluster-pill" + (active ? " active" : ""))
      .text(`C${cid} (${counts[cid]})`)
      .on("click", ()=>{
        if (window.clusterFilter.has(cid)) window.clusterFilter.delete(cid);
        else window.clusterFilter.add(cid);
        pill.classed("active", window.clusterFilter.has(cid));
        renderSegments(window._lastSegments || []);
      });
  });
}

// call this once during your init()
document.addEventListener("DOMContentLoaded", async () => {
  await fetchNorms(); 
  // wire controls first (safe even if some don’t exist yet)
  wireSegModeDropdown();              // Segment: all/q/t/u/v

  // Add-to-concept: add currently visible tiles into the active concept
  const addBtn = document.getElementById("add-to-concept");
  if (addBtn) addBtn.addEventListener("click", () => {
    addSegmentsToActiveConcept(window._currentShownSegments || []);
    updateConceptViewer();   // you likely already do this
    renderSegments();     
  });

  // concept-viewer: Auto button (fill empty concepts with random segments)
  const autoBtn = document.getElementById("auto-concepts");
  if (autoBtn) {
    autoBtn.addEventListener("click", () => {
      console.log("[Auto] button clicked");
      autoFillConcepts();
    });
  }

  // concept-viewer: Reset button (clear active concept)
  const resetBtn = document.getElementById("reset-concept");
  if (resetBtn) {
    resetBtn.addEventListener("click", () => {
      console.log("[Reset] button clicked");
      resetActiveConcept();
    });
  }

  // Concept A/B/C: when switching tabs, just re-draw the mean
  document.querySelectorAll('input[name="concept"]').forEach(r =>
    r.addEventListener("change", () => updateConceptViewer())
  );

  // then do the heavy async setup
  await ensureCoastline();
  wireVarToggle();                    // q/t/u·v visualization toggles
  await drawRegionSelector("#selector"); // left panel
  clearNode("#segments");             // right panel starts empty

  wireTcavSelector();
});

// ----------------- Small utils -----------------
function clearNode(sel){ const n = document.querySelector(sel); if (n) n.innerHTML = ""; }
function flipY(m){ return m.slice().reverse(); }
function maskMats(mats, mask){
  const H = mask.length, W = mask[0].length;
  const out = {};
  for (const k of ["q","t","u","v"]) {
    const A = mats[k];
    const B = Array.from({length: H}, (_, r) =>
        Array.from({length: W}, (_, c) => mask[r][c] ? A[r][c] : null)
    );
    out[k] = B;
  }
  return out;
}

// ----------------- Coastline helpers -----------------
async function ensureCoastline(){
  if (_cachedCoast) return _cachedCoast;
  _cachedCoast = await fetchCoastline(COAST_BBOX, COAST_RES);
  return _cachedCoast;
}
function fetchCoastline(bbox, res="h"){
  const q = new URLSearchParams({
    lon0: bbox.lon0, lon1: bbox.lon1, lat0: bbox.lat0, lat1: bbox.lat1, res
  });
  return fetch(`/coastline?${q.toString()}`).then(r => r.json());
}
function makeLonLatProject(bbox, pxW, pxH){
  const { lon0, lon1, lat0, lat1 } = bbox;
  const sx = pxW / (lon1 - lon0);
  const sy = pxH / (lat1 - lat0);
  // NOTE: north-up → larger latitude should appear higher on screen,
  // but SVG y grows downward, so flip using (lat1 - lat).
  return (lon, lat) => [ (lon - lon0) * sx, (lat1 - lat) * sy ];
}
function renderCoastline(svgOrG, features, project, style = {}){
  const g = svgOrG.append("g").attr("class", "coastline-overlay");
  features.forEach(f => {
    if (!f.geometry || f.geometry.type !== "LineString") return;
    const coords = f.geometry.coordinates;
    const path = d3.path();
    coords.forEach(([lon, lat], i) => {
      const [x, y] = project(lon, lat);
      if (i === 0) path.moveTo(x, y); else path.lineTo(x, y);
    });
    g.append("path")
      .attr("d", path.toString())
      .attr("fill", "none")
      .attr("stroke", style.stroke || "#111")
      .attr("stroke-width", style.strokeWidth || 1.2);
  });
}

async function overlayCoastOnMean(containerEl){
  try{
    const svg = d3.select(containerEl).select("svg");
    if (svg.empty()) return;

    const coast = await ensureCoastline();
    const pxW = +svg.attr("width")  || svg.node().clientWidth  || 200;
    const pxH = +svg.attr("height") || svg.node().clientHeight || 300;

    // match the same geometry used in tiles (margin 6 / 6)
    const project = makeLonLatProject(COAST_BBOX, pxW - 12, pxH - 12);

    // clear any previous overlay then draw on top
    svg.select("g.coastline-overlay").remove();
    renderCoastline(
      svg.append("g").attr("class","coastline-overlay")
         .attr("transform","translate(6,6)"),
      coast.features, project, { stroke:"#111", strokeWidth: 1.1 }
    );
  } catch(e){
    console.warn("overlayCoastOnMean failed:", e);
  }
}

async function fetchNorms(){
  try{
    const r = await fetch("/norms");
    if (!r.ok) throw new Error(`/norms ${r.status}`);
    window.NORMS = await r.json();   // { q:{min,max}, t:{...}, u:{...}, v:{...} }
  }catch(e){
    console.warn("Failed to load /norms:", e);
    window.NORMS = window.NORMS || {
        q:   { min: 0, max: 1 },
        t:   { min: 0, max: 1 },
        ws:  { min: 0, max: 1 },     // will be overwritten by /norms
        sec: { min: 0, max: 360 },   // fixed physical range
    };
  }
}
const _clamp01 = x => Math.max(0, Math.min(1, x));
function _norm(varKey, v){
  const mm = window.NORMS?.[varKey] || {min:0, max:1};
  return _clamp01((v - mm.min) / (Math.max(1e-9, mm.max - mm.min)));
}

function gatherMaskedValues(segList) {
  const out = { q: [], t: [], ws: [], sec: [] };

  segList.forEach(s => {
    const m = s.mask;
    const H = m.length, W = m[0].length;
    for (let r = 0; r < H; r++) {
      for (let c = 0; c < W; c++) {
        if (!m[r][c]) continue;

        out.q.push(+s.q[r][c]);
        out.t.push(+s.t[r][c]);

        // Prefer backend-provided ws/sec
        let wsVal, secVal;
        if (s.ws && s.ws[r] != null && Number.isFinite(+s.ws[r][c])) {
          wsVal = +s.ws[r][c];
        } else {
          // Fallback from u/v if older payloads appear
          const uu = +s.u[r][c], vv = +s.v[r][c];
          wsVal = Math.hypot(uu, vv);
        }

        if (s.sec && s.sec[r] != null && Number.isFinite(+s.sec[r][c])) {
          secVal = +s.sec[r][c];
        } else {
          const uu = +s.u[r][c], vv = +s.v[r][c];
          secVal = (Math.atan2(uu, vv) * 180 / Math.PI + 360) % 360;
        }

        out.ws.push(wsVal);
        out.sec.push(secVal);
      }
    }
  });

  // Normalize using NORMS (q,t,ws,sec) → 0..1
  const clamp01 = x => Math.max(0, Math.min(1, x));
  const norm = (k, v) => {
    const mm = (window.NORMS && window.NORMS[k]) || { min: 0, max: (k === "sec" ? 360 : 1) };
    return clamp01((v - mm.min) / Math.max(1e-9, mm.max - mm.min));
  };

  out.q   = out.q.map(v => norm("q", v));
  out.t   = out.t.map(v => norm("t", v));
  out.ws  = out.ws.map(v => norm("ws", v));
  out.sec = out.sec.map(v => norm("sec", v));
  return out;
}

function getTcavSegmentNormalizedSamples(segList) {
  const values = [];
  if (!Array.isArray(segList)) return values;

  segList.forEach(seg => {
    const mask = seg.mask70 || seg.mask;   // 70x45
    const F    = seg.pred;                 // 70x45 field from TEST_PRED_DF
    if (!mask || !F) return;

    const H = mask.length;
    const W = H ? mask[0].length : 0;

    for (let r = 0; r < H; r++) {
      for (let c = 0; c < W; c++) {
        if (!mask[r][c]) continue;          // only inside the segment
        const v = +F[r][c];
        if (!Number.isFinite(v)) continue;  // skip NaNs, etc.

        // normalize precipitation 0–1 using /norms → NORMS.preci.{min,max}
        const vn = _norm("preci", v);
        values.push(vn);                    // one sample per pixel
      }
    }
  });

  return values;  // ALL segment pixels across ALL visible segments
}

// Fetch 70×45 base (Topology or Error) from your simplified API
async function fetchTcavBase(mode="topology"){
  const r = await fetch(`/tcav_base?mode=${encodeURIComponent(mode)}`);
  if (!r.ok) throw new Error(`/tcav_base ${r.status}`);
  const js = await r.json();               // { value: [[...70 rows...],[...]] }
  return js.value;                         // 70x45 nested array
}

// ----------------- Region selector (left) -----------------
async function drawRegionSelector(sel) {
  // config
  const CELL = {
    size: 22,          // logical cell size (used for hit-test)
    gap:  1,           // visual gap (drawn size = size - 2*gap)
    corner: 3,
    strokeUnsel: "#e5e7eb",
    strokeSel:   "#4b5563"
  };
  const margin = { top: 8, right: 8, bottom: 8, left: 8 };
  const width  = GRID_COLS * CELL.size + margin.left + margin.right;
  const height = GRID_ROWS * CELL.size + margin.top + margin.bottom;

  // fresh container
  const root = d3.select(sel).html("");
  const card = root.append("div").attr("class","card selector-card");
  card.append("div").attr("class","card-title").text("Concept region selector");

  const svg = card.append("svg")
    .attr("width",  width)
    .attr("height", height)
    .style("display","block");

  const g = svg.append("g").attr("transform", `translate(${margin.left},${margin.top})`);

  // grid cells (draw smaller for the gutters; hit-test with full size)
  const cells = [];
  for (let r = 0; r < GRID_ROWS; r++) {
    for (let c = 0; c < GRID_COLS; c++) {
      const x = c * CELL.size;
      const y = r * CELL.size;
      const w = CELL.size - 2 * CELL.gap;
      const h = CELL.size - 2 * CELL.gap;
      const k = r * GRID_COLS + c;

      const rect = g.append("rect")
        .attr("x", x).attr("y", y).attr("width", w).attr("height", h)
        .attr("rx", CELL.corner).attr("ry", CELL.corner)
        .attr("fill", "#9ca3af").attr("opacity", 0.2)
        .attr("class", "tcav-cell")
        .attr("data-idx", k)
        .attr("stroke", CELL.strokeUnsel)
        .attr("stroke-width", 0.9)
        .style("stroke-linecap","round")
        .style("stroke-linejoin","round");

      cells.push({
        r, c, k, x, y,
        w, h,                          // drawn size
        hitW: CELL.size, hitH: CELL.size, // full hit box
        cx: x + CELL.size/2, cy: y + CELL.size/2,
        rect
      });
    }
  }

  // coastline overlay (north-up projection)
  const pxW = GRID_COLS * CELL.size, pxH = GRID_ROWS * CELL.size;
  const project = makeLonLatProject(COAST_BBOX, pxW, pxH);
  const coast = await ensureCoastline();
  renderCoastline(g, coast.features, project, { stroke: "#111", strokeWidth: 1.2 });

  // selection markers
  const dotsG = g.append("g").attr("class","selector-dots");

  function paint() {
    const S = new Set(window.tcavRegionPixels || []);
    g.selectAll("rect.tcav-cell").each(function(){
      const idx = +this.getAttribute("data-idx");
      const on  = S.has(idx);
      this.setAttribute("stroke", on ? CELL.strokeSel : CELL.strokeUnsel);
      this.setAttribute("stroke-width", on ? 2.2 : 0.9);
      this.classList.toggle("selected", on);
    });

    dotsG.selectAll("*").remove();
    (window.tcavRegionPixels || []).forEach(k => {
      const cell = cells[k];
      if (!cell) return;
      dotsG.append("circle")
        .attr("cx", cell.cx)
        .attr("cy", cell.cy)
        .attr("r", 3)
        .attr("fill", "#111");
    });
  }

  // --- LASSO with "touch = select" ---
  let pts = [], path = null;

  svg.on("mousedown", function(){
    const [sx, sy] = d3.mouse(this);
    if (sx < margin.left || sy < margin.top ||
        sx > width - margin.right || sy > height - margin.bottom) return;

    pts = [];
    const px = sx - margin.left, py = sy - margin.top;
    path = g.append("path")
      .attr("class", "lasso-path")   // styled in your CSS
      .attr("d", `M${px},${py}`);

    d3.select(window).on("mousemove.tcav", mousemove).on("mouseup.tcav", mouseup);
  });

  function mousemove(){
    const [mx, my] = d3.mouse(svg.node());
    const px = mx - margin.left, py = my - margin.top;
    pts.push([px, py]);
    path.attr("d", path.attr("d") + ` L${px},${py}`);
  }

  // segment intersection helper
  function segInter(a,b,c,d){
    const cross = (p,q,r)=> (q[0]-p[0])*(r[1]-p[1]) - (q[1]-p[1])*(r[0]-p[0]);
    const onSeg = (p,q,r)=> Math.min(p[0],q[0])<=r[0]+1e-9 && r[0]<=Math.max(p[0],q[0])+1e-9 &&
                             Math.min(p[1],q[1])<=r[1]+1e-9 && r[1]<=Math.max(p[1],q[1])+1e-9 &&
                             Math.abs(cross(p,q,r))<1e-9;
    const c1=cross(a,b,c), c2=cross(a,b,d), c3=cross(c,d,a), c4=cross(c,d,b);
    if (c1===0 && onSeg(a,b,c)) return true;
    if (c2===0 && onSeg(a,b,d)) return true;
    if (c3===0 && onSeg(c,d,a)) return true;
    if (c4===0 && onSeg(c,d,b)) return true;
    return (c1>0)!=(c2>0) && (c3>0)!=(c4>0);
  }
  // "touch" test: center-in-poly OR any lasso segment intersects a cell edge
  function rectTouched(poly, x, y, w, h){
    if (poly.length < 3) return false;
    if (d3.polygonContains(poly, [x + w/2, y + h/2])) return true;
    const edges = [
      [[x,y],[x+w,y]], [[x+w,y],[x+w,y+h]],
      [[x+w,y+h],[x,y+h]], [[x,y+h],[x,y]]
    ];
    for (let i=0, j=poly.length-1; i<poly.length; j=i++){
      const A = poly[j], B = poly[i];
      for (const [C,D] of edges) if (segInter(A,B,C,D)) return true;
    }
    return false;
  }

  async function mouseup(){
    d3.select(window).on("mousemove.tcav", null).on("mouseup.tcav", null);
    if (!path || pts.length < 3) { if (path) path.remove(); return; }

    // close polygon
    if (pts[0][0] !== pts[pts.length-1][0] || pts[0][1] !== pts[pts.length-1][1]) pts.push(pts[0]);

    // collect touched cells using FULL hit box
    const sel = [];
    for (const cell of cells) {
      if (rectTouched(pts, cell.x, cell.y, cell.hitW, cell.hitH)) sel.push(cell.k);
    }
    window.tcavRegionPixels = Array.from(new Set(sel));
    paint();

    // remove lasso quickly (no lingering)
    if (path) setTimeout(() => { try { path.remove(); } catch(e){} }, 120);
    
    resetClusterState({keepCut:true});
    // ask backend for segments that overlap ≥ 50%
    await requestSegments(window.tcavRegionPixels);
  }

  // initial paint (clear)
  paint();

  // hint
  card.append("div").attr("class","hint")
    .text("Lasso to select; segments whose mask overlaps ≥ 50% will appear on the right.");
}

function renderDendrogram(hc){
  const rootSel = d3.select("#dendro").html("");
  if (!hc || !hc.Z || !hc.leaves || !hc.leaves.length) return;

  const Z = hc.Z, leaves = hc.leaves;
  const host = document.getElementById("dendro");
  const W = host.clientWidth  || 480;
  const H = host.clientHeight || 130;   // read from CSS; fallback 240
  const m = { top: 6, right: 6, bottom: 4, left: 28 };
  const iw = W - m.left - m.right, ih = H - m.top - m.bottom;

  const svg = rootSel.append("svg").attr("width", W).attr("height", H);
  const g   = svg.append("g").attr("transform", `translate(${m.left},${m.top})`);

  const heightMax = (hc.height_max != null ? +hc.height_max : (d3.max(Z, d => +d[2]) || 1));
  const y = d3.scaleLinear().domain([0, heightMax]).range([ih, 0]);
  const x = d3.scalePoint().domain(leaves.map(String)).range([0, iw]);

  // nodes
  const nodes = {};
  const n = leaves.length;
  for (let i = 0; i < n; i++) nodes[i] = { id:i, h:0, leaf:true, x:x(String(i)), y:y(0) };
  let next = n;
  Z.forEach(row => {
    const i = row[0]|0, j = row[1]|0, h = +row[2];
    const a = nodes[i], b = nodes[j];
    nodes[next] = { id:next, h:h, leaf:false, children:[a,b] };
    next++;
  });
  const root = nodes[next-1];

  (function layout(node){
    if (node.leaf) return;
    node.children.forEach(layout);
    node.x = (node.children[0].x + node.children[1].x)/2;
    node.y = y(node.h);
  })(root);

  (function draw(node){
    if (!node.children) return;
    node.children.forEach(ch => {
      g.append("path")
       .attr("d", `M${ch.x},${ch.y}V${node.y}H${node.x}`)
       .attr("fill","none").attr("stroke","#374151").attr("stroke-width",1);
      draw(ch);
    });
  })(root);

  // initial line from saved cut
  const initCut = (Number.isFinite(window.clusterCut) && window.clusterCut > 0)
    ? Math.min(Math.max(window.clusterCut, 0), heightMax)
    : heightMax * 0.5;
  const initY = y(initCut);

  const line = g.append("line")
    .attr("class","cut-line")
    .attr("x1",0).attr("x2",iw)
    .attr("y1",initY).attr("y2",initY)
    .attr("stroke","#ef4444").attr("stroke-width",2)
    .attr("cursor","ns-resize")
    .call(d3.drag()
      .on("drag", function(){ const yy = Math.max(0, Math.min(ih, d3.event.y)); d3.select(this).attr("y1",yy).attr("y2",yy); })
      .on("end",  function(){ const yy = Math.max(0, Math.min(ih, d3.event.y)); window.clusterCut = y.invert(yy); resetClusterState({keepCut:true}); if (Array.isArray(window.tcavRegionPixels) && window.tcavRegionPixels.length){ requestSegments(window.tcavRegionPixels); } })
    );

  g.on("click", function(){
    const mpt = d3.mouse(this);
    const yy = Math.max(0, Math.min(ih, mpt[1]));
    line.attr("y1",yy).attr("y2",yy);
    window.clusterCut = y.invert(yy);
    resetClusterState({keepCut:true});
    if (Array.isArray(window.tcavRegionPixels) && window.tcavRegionPixels.length){ requestSegments(window.tcavRegionPixels); }
  });

  g.append("g").call(d3.axisLeft(y).ticks(4));
}

function addClusterHeader(container, cid, count){
  const active = window.clusterFilter.has(cid);
  const hdr = container.append("div")
    .attr("class","cluster-header" + (active ? " active" : ""))
    .attr("data-cid", cid)
    .text(`Cluster ${cid} (${count})`)
    .on("click", function(){
      const me = +this.getAttribute("data-cid");
      if (_pendingMerge == null){
        // toggle filter selection
        if (window.clusterFilter.has(me)) window.clusterFilter.delete(me);
        else window.clusterFilter.add(me);
        d3.select(this).classed("active", window.clusterFilter.has(me));
        renderSegments(window._lastSegments || []);
      } else if (_pendingMerge === me){
        _pendingMerge = null; // cancel
        d3.selectAll(".cluster-header").classed("selected", false);
      } else {
        // merge two clusters at current layer
        window.clusterMerges.push([_pendingMerge, me]);
        _pendingMerge = null;
        window.clusterFilter.clear();
        d3.selectAll(".cluster-header").classed("selected", false);
        requestSegments(window.tcavRegionPixels);
      }
    })
    .on("contextmenu", function(event){
      // right-click to start a merge
      event.preventDefault();
      const me = +this.getAttribute("data-cid");
      if (_pendingMerge == null){
        _pendingMerge = me;
        this.classList.add("selected");
      } else {
        _pendingMerge = null;
        d3.selectAll(".cluster-header").classed("selected", false);
      }
    });
  return hdr;
}
// ----------------- Backend comms -----------------
async function requestSegments(pixels) {
  clearNode("#segments");
  const res = await fetch("/segments", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ 
        pixels: window.tcavRegionPixels,
        mode: (window.segMode || "all"),
        cut: (window.clusterCut || 0),
        merges: (window.clusterMerges || [])
    })
  });
  if (!res.ok) {
    console.error("/segments ->", res.status, await res.text());
    return;
  }
  const payload = await res.json();   // { segments: [...], hc: {...} }
  window._hc = payload.hc || null;    // keep dendrogram info
  window.hiddenSids.clear();

  const segs = payload.segments || [];
  window._lastSegments = segs.slice();

  _lastSegments = segs.slice().sort((a,b) => {
    const A = (a.tsne_order ?? null), B = (b.tsne_order ?? null);
    if (A != null && B != null) return A - B;
    return (a.id_inst - b.id_inst) || (a.id_seg - b.id_seg);
  });
  renderDendrogram(window._hc);      
  renderSegments(_lastSegments);
}

// ----------------- Right-column tiles -----------------
async function renderSegments(segments) {
  // ===== debug: always print something =====
  console.log("%c[renderSegments] called", "color:#0ea5e9;font-weight:600",
              { total: Array.isArray(segments) ? segments.length : 0 });

  const list = d3.select("#segments");
  clearNode("#segments");

  const full = (Array.isArray(segments) && segments.length)
    ? segments
    : (window._lastSegments || []);

  console.log("[renderSegments] full size:", full.length);

  // ensure sets exist
  window.hiddenSids    = window.hiddenSids    || new Set();
  window.clusterFilter = window.clusterFilter || new Set();

  // remember full set then filter: hidden-by-× → cluster pills
  let data = full.filter(s => !window.hiddenSids.has(sidOf(s)));
  data = data.filter(s => !inAnyConcept(sidOf(s)));

  if (window.clusterFilter.size) {
    // NOTE: coerce to Number to avoid string/number Set mismatches
    data = data.filter(s => window.clusterFilter.has(Number(s.cluster ?? 0)));
  }

  window._currentShownSegments = data.slice();  // used by “Add to concept”

  // (re)draw pills from the full set (not filtered)
  renderClusterPills(full);

  // RMSE color
  const rmseMin = d3.min(full, d => d.rmse ?? Infinity);
  const rmseMax = d3.max(full, d => d.rmse ?? -Infinity);
  console.log("[renderSegments] rmse range:", rmseMin, "→", rmseMax);
  const colorScale = d3.scaleSequential(d3.interpolateReds)
                       .domain([rmseMin, rmseMax]).clamp(true);
  const BORDER_PX = 4;

  // sort by cluster then tsne_order (keep your order logic)
  const sorted = data.slice().sort((a,b) => {
    if ((a.cluster ?? 0) !== (b.cluster ?? 0)) return (a.cluster ?? 0) - (b.cluster ?? 0);
    const A = (a.tsne_order ?? null), B = (b.tsne_order ?? null);
    if (A != null && B != null) return A - B;
    return (a.id_inst - b.id_inst) || (a.id_seg - b.id_seg);
  });
  {
    const distAfter = {};
    for (const s of sorted) { const cid = (s.cluster ?? 0); distAfter[cid] = (distAfter[cid]||0)+1; }
    console.log("[renderSegments] sorted size:", sorted.length, "clusterDist(after):", distAfter);
  }

  const coast = await ensureCoastline();

  // counts for headers
  const byClusterCount = {};
  full.forEach(s => {
    const k = s.cluster ?? 0;
    byClusterCount[k] = (byClusterCount[k] || 0) + 1;
  });

  let current = null;
  sorted.forEach(seg => {
    const cid = (seg.cluster ?? 0);

    if (cid !== current){
      current = cid;
      const headerCid = cid;  // capture to avoid closure bugs
      console.log("[renderSegments] header for cid:", headerCid,
                  "count:", byClusterCount[headerCid] || 0);

      list.append("div")
        .attr("class","cluster-header" + (window.clusterFilter.has(headerCid) ? " active" : ""))
        .text(`Cluster ${headerCid} (${byClusterCount[headerCid] || 0})`)
        .on("click", () => {
           const cid = Number(current);
           if (window.clusterFilter.has(cid)) window.clusterFilter.delete(cid);
           else window.clusterFilter.add(cid);
           renderSegments();
        });
    }

    const card = list.append("div").attr("class","card tile-card");
    const cap = card.append("div").attr("class","tile-caption");
    cap.append("span")
        .attr("class","cap-left")
        .text(`inst ${seg.id_inst} · seg ${seg.id_seg}  `);
    const dtxt = fmtYmd(seg.date);
    if (dtxt){
        cap.append("span")
            .attr("class","tile-date")
            .text(dtxt);
    }

    // red “×” = hide from Features
    card.append("button")
      .attr("class","tile-remove")
      .text("×")
      .on("click", () => {
        const s = sidOf(seg);
        console.log("[tile] × clicked sid=", s,
                    "activeConcept=", (document.querySelector('input[name="concept"]:checked')?.value || "A"));
        // hide in Features
        window.hiddenSids.add(s);
        card.remove();
        // keep the “shown” cache in sync
        window._currentShownSegments =
          (window._currentShownSegments || []).filter(x => sidOf(x) !== s);
        // update Concept Viewer count/mean immediately
        updateConceptViewer();
        console.log("[tile] after × hiddenSids.size:", window.hiddenSids.size,
                    "shown:", window._currentShownSegments.length);
      });

    const host = card.append("div").attr("class","uv-host").node();

    // keep your current rectangular→masked→cropped pipeline
    const matsScreen = { q: seg.q, t: seg.t, u: seg.u, v: seg.v };
    const maskScreen = seg.mask;
    const matsMasked = maskMats(matsScreen, maskScreen);

    const bb = maskBBox(maskScreen);
    if (bb.rows === 0 || bb.cols === 0) return;
    const r1 = bb.r0 + bb.rows - 1, c1 = bb.c0 + bb.cols - 1;
    const matsCropped = {
      q: slice2D(matsMasked.q, bb.r0, r1, bb.c0, c1),
      t: slice2D(matsMasked.t, bb.r0, r1, bb.c0, c1),
      u: slice2D(matsMasked.u, bb.r0, r1, bb.c0, c1),
      v: slice2D(matsMasked.v, bb.r0, r1, bb.c0, c1)
    };

    drawContourandStreamlines(host, matsCropped, window.cvShow, {
      offsetR: bb.r0, offsetC: bb.c0, cols: bb.cols, rows: bb.rows
    });

    const bc = Number.isFinite(seg.rmse) ? colorScale(seg.rmse) : "#999";
    d3.select(host)
      .style("border", `${BORDER_PX}px solid ${bc}`)
      .style("borderRadius", "10px")
      .style("padding", "2px");

    // coastline overlay on top
    const svg = d3.select(host).select("svg");
    if (!svg.empty()) {
      const pxW = +svg.attr("width")  || svg.node().clientWidth  || 200;
      const pxH = +svg.attr("height") || svg.node().clientHeight || 300;
      const project = makeLonLatProject(COAST_BBOX, pxW - 12, pxH - 12);
      svg.select("g.coastline-overlay").remove();
      renderCoastline(svg.append("g").attr("class","coastline-overlay")
                       .attr("transform","translate(6,6)"),
                      coast.features, project, { stroke:"#111", strokeWidth:1.1 });
    }
  });
}

// ----------------- q/t/u-v Toggle -----------------
function wireVarToggle(){
  const q  = document.getElementById("cv-q");
  const t  = document.getElementById("cv-t");
  const uv = document.getElementById("cv-uv");

  const rerender = () => {
    if (_lastSegments) renderSegments(_lastSegments);
    updateConceptViewer(); // mean reacts to the same toggle
  };

  if (q) q.addEventListener("change", () => {
    if (!q.checked) return;
    window.contourVar = "q";
    rerender();
  });

  if (t) t.addEventListener("change", () => {
    if (!t.checked) return;
    window.contourVar = "t";
    rerender();
  });

  if (uv) uv.addEventListener("change", () => {
    window.cvShow.uv = !!uv.checked;
    rerender();
  });
}

// ==============================
// Your rendering helpers (kept intact)
// ==============================
function maskBBox(mask){
  const H = mask.length, W = mask[0].length;
  let r0=H, r1=-1, c0=W, c1=-1;
  for (let r=0;r<H;r++) for (let c=0;c<W;c++) if (mask[r][c]) {
    if (r<r0) r0=r; if (r>r1) r1=r; if (c<c0) c0=c; if (c>c1) c1=c;
  }
  return (r1<r0) ? {r0:0,c0:0,rows:0,cols:0} : {r0,c0,rows:r1-r0+1,cols:c1-c0+1};
}

function slice2D(A, r0, r1, c0, c1){
  const out = [];
  for (let r=r0; r<=r1; r++) out.push(A[r].slice(c0, c1+1));
  return out;
}

// function drawFilledContours(svg, Z, { cols, rows, cell, left, top, palette = 'Blues', levels = 10, opacity = 0.95 }) {
 function drawFilledContours(svg, Z, {
    cols, rows, cell, left, top,
    palette = 'Blues', levels = 10, opacity = 0.95,
    domain   // ← optional [min, max]
  }) {
  const W = cols, H = rows, s = cell;
  const flat = new Array(W * H);
  for (let r = 0; r < H; r++) for (let c = 0; c < W; c++) flat[r*W + c] = Z[r][c];

  // const zmin = d3.min(flat), zmax = d3.max(flat);
  const zmin = (domain && Number.isFinite(domain[0])) ? domain[0] : d3.min(flat);
  const zmax = (domain && Number.isFinite(domain[1])) ? domain[1] : d3.max(flat);
  const thresholds = d3.range(levels).map(i => zmin + (i+1) * (zmax - zmin) / (levels+1));
  const interp = (palette === 'Turbo') ? d3.interpolateTurbo : d3.interpolateBlues;
  const color = d3.scaleSequential([zmin, zmax], interp);

  const geoms = d3.contours().size([W, H]).thresholds(thresholds)(flat);

  const proj  = d3.geoIdentity().scale(s).translate([left, top]);
  const path  = d3.geoPath(proj);

  svg.selectAll('.contour-fill').remove();
  const g = svg.append('g').attr('class','contour-fill').attr('opacity', opacity);
  g.selectAll('path').data(geoms)
    .enter().append('path')
      .attr('d', path)
      .attr('fill', d => color(d.value))
      .attr('stroke', 'rgba(0,0,0,0.15)')
      .attr('stroke-width', 0.6);
}

function drawFilledContoursinTCAV(svg, Z, opts){
  const {
    cols, rows, cell,
    left = 0, top = 0,
    levels = 10, opacity = 0.95,
    palette = "Blues",           
    stroke = "rgba(0,0,0,0.15)", strokeWidth = 0.6,
    domain
  } = opts;

  const interpolator = (typeof palette === "function")
    ? palette
    : (d3[`interpolate${palette}`] || d3.interpolateBlues);

  // min/max
  let zmin = Infinity, zmax = -Infinity;
  for (let r = 0; r < rows; r++){
    for (let c = 0; c < cols; c++){
      const v = Z[r][c];
      if (Number.isFinite(v)) { if (v < zmin) zmin = v; if (v > zmax) zmax = v; }
    }
  }
  if (!Number.isFinite(zmin) || !Number.isFinite(zmax) || zmin === zmax){ zmin = 0; zmax = 1; }
  if (domain && Number.isFinite(domain[0]) && Number.isFinite(domain[1])) {
    zmin = domain[0]; zmax = domain[1];
  }


  const color = d3.scaleSequential(interpolator).domain([zmin, zmax]);

  // thresholds like your original (levels+1 in denominator)
  const values = new Float32Array(rows * cols);
  for (let r = 0; r < rows; r++) for (let c = 0; c < cols; c++) values[r*cols + c] = +Z[r][c];
  const thresholds = d3.range(levels).map(i => zmin + (i+1) * (zmax - zmin) / (levels+1));
  const contours = d3.contours().size([cols, rows]).thresholds(thresholds)(values);

  const proj  = d3.geoIdentity().scale(cell).translate([left, top]);
  const path  = d3.geoPath(proj);

  const g = svg.append("g").attr("class","contour-fill").attr("opacity", opacity);
  g.selectAll("path")
    .data(contours)
    .enter().append("path")
      .attr("d", path)
      .attr("fill", d => color(d.value))
      .attr("stroke", stroke)
      .attr("stroke-width", strokeWidth);
}


// --- Streamlines on a canvas (RK2 + bilinear) ---
function drawStreamlines(
  ctx, U, V,
  {
    cols, rows, cell,
    density = 0.9,
    stepFrac = 0.28,
    maxSteps = 100,
    chevronEvery = 24,
    chevronLenMin = 3,
    chevronLenMax = 7,
    chevronAngle = Math.PI/6,
    clampPercentiles = [0.02, 0.98]
  }
) {
  const W = cols, H = rows, s = cell;

  function sampleUV(x, y) {
    const gx = x/s, gy = y/s;
    const c0 = Math.max(0, Math.min(W-1, Math.floor(gx)));
    const r0 = Math.max(0, Math.min(H-1, Math.floor(gy)));
    const c1 = Math.min(W-1, c0+1), r1 = Math.min(H-1, r0+1);
    const tx = Math.min(1, Math.max(0, gx - c0));
    const ty = Math.min(1, Math.max(0, gy - r0));
    const U00=U[r0][c0], U10=U[r0][c1], U01=U[r1][c0], U11=U[r1][c1];
    const V00=V[r0][c0], V10=V[r0][c1], V01=V[r1][c0], V11=V[r1][c1];
    const U0 = U00*(1-tx)+U10*tx, U1 = U01*(1-tx)+U11*tx;
    const V0 = V00*(1-tx)+V10*tx, V1 = V01*(1-tx)+V11*tx;
    return [U0*(1-ty)+U1*ty, -(V0*(1-ty)+V1*ty)]; // screen-y downward
  }
  const unitDirAt = (x,y) => {
    const v = sampleUV(x,y); const m = Math.hypot(v[0],v[1]) || 1e-9;
    return [v[0]/m, v[1]/m];
  };
  const speedAt = (x,y) => { const v = sampleUV(x,y); return Math.hypot(v[0], v[1]); };
  const rk2 = (p,h) => {
    const a = unitDirAt(p[0],p[1]);
    const mid = [p[0] + 0.5*h*a[0], p[1] + 0.5*h*a[1]];
    const b = unitDirAt(mid[0], mid[1]);
    return [p[0] + h*b[0], p[1] + h*b[1]];
  };
  const inB = p => p[0]>=0 && p[0] < W*s && p[1]>=0 && p[1] < H*s;

  let speeds = [];
  for (let r=0;r<H;r++) for (let c=0;c<W;c++) speeds.push(Math.hypot(U[r][c], V[r][c]));
  speeds.sort((a,b)=>a-b);
  const pick = q => speeds[Math.max(0, Math.min(speeds.length-1, Math.floor(q*(speeds.length-1))))];
  const lo = pick(clampPercentiles[0]), hi = pick(clampPercentiles[1]);
  const scaleLen = (m) => {
    const t = Math.max(0, Math.min(1, (m - lo) / Math.max(1e-9, hi - lo)));
    const e = Math.sqrt(t);
    return chevronLenMin + (chevronLenMax - chevronLenMin) * e;
  };

  const stride = Math.max(1, Math.round(1 / Math.max(0.1, Math.min(1, density))));
  const seeds = [];
  for (let r=0; r<H; r+=stride) {
    for (let c=((r/stride)&1) ? 0 : stride; c<W; c+=stride) {
      seeds.push([c*s + 0.5*s, r*s + 0.5*s]);
    }
  }

  ctx.save();
  ctx.imageSmoothingEnabled = false;
  ctx.lineCap = "round"; ctx.lineJoin = "round";
  ctx.lineWidth = Math.max(1/(window.devicePixelRatio||1), 0.9);
  ctx.strokeStyle = "rgba(20,20,20,0.9)";
  const step = stepFrac * s;

  function chevron(px, py, dx, dy, len, ang) {
    const ca=Math.cos(ang), sa=Math.sin(ang);
    const lx =  dx*ca - dy*sa, ly =  dx*sa + dy*ca;
    const rx =  dx*ca + dy*sa, ry = -dx*sa + dy*ca;
    const p = new Path2D();
    p.moveTo(px, py); p.lineTo(px - lx*len, py - ly*len);
    p.moveTo(px, py); p.lineTo(px - rx*len, py - ry*len);
    ctx.stroke(p);
  }

  for (const start of seeds) {
    for (const sgn of [+1, -1]) {
      let p = start.slice(), dist = 0;
      ctx.beginPath(); ctx.moveTo(p[0], p[1]);
      for (let k=0; k<maxSteps; k++) {
        const q = rk2(p, sgn*step);
        if (!inB(q)) break;
        ctx.lineTo(q[0], q[1]);
        dist += step;
        if (dist >= chevronEvery) {
          dist = 0;
          const sp = speedAt(q[0], q[1]);
          const L  = scaleLen(sp);
          const d  = unitDirAt(q[0], q[1]);
          chevron(q[0], q[1], d[0], d[1], L, chevronAngle);
        }
        p = q;
      }
      ctx.stroke();
    }
  }
  ctx.restore();
}

// Wrapper that draws masked contours/streamlines into a card
function drawContourandStreamlines(containerEl, mats, flags = window.cvShow, region = null) {
  if (!containerEl || !mats) return;

  const Wc = (typeof window.W === "number" ? window.W : 9);
  const Hc = (typeof window.H === "number" ? window.H : 14);
  const cellSize = window.SEG_CELL_SIZE || 14;   // try 14 or 12;
  const margin   = { top: 6, right: 6, bottom: 6, left: 6 };
  const pxW      = Wc * cellSize;
  const pxH      = Hc * cellSize;
  const svgW     = pxW + margin.left + margin.right;
  const svgH     = pxH + margin.top  + margin.bottom;

  const root = d3.select(containerEl);
  root.selectAll("*").remove();

  // host shows GREY background, so masked-out (transparent) areas look grey
  const host = root.append("div")
    .attr("class", "uv-layer-host")
    .style("position", "relative")
    .style("width",  svgW + "px")
    .style("height", svgH + "px");

  const svg = host.append("svg")
    .attr("width",  svgW)
    .attr("height", svgH)
    .style("display", "block");

  const which = window.contourVar || "q";

  const norms = (window.NORMS || {});
  const domQ  = norms.q  ? [norms.q.min,  norms.q.max ]  : null;
  const domT  = norms.t  ? [norms.t.min,  norms.t.max ]  : null;

  const cols = region?.cols ?? Wc;
  const rows = region?.rows ?? Hc;
  const leftPx = margin.left + (region ? region.offsetC * cellSize : 0);
  const topPx  = margin.top  + (region ? region.offsetR * cellSize : 0);

  svg.selectAll(".contour-fill").remove();
  if (which === "q" && mats.q) {
    drawFilledContours(svg, mats.q, {
      cols, rows, cell: cellSize,
      left: leftPx, top: topPx,
      palette: "Blues", levels: 10, opacity: 0.95,
      domain: domQ
    });
  } else if (mats.t) {
    drawFilledContours(svg, mats.t, {
      cols, rows, cell: cellSize,
      left: leftPx, top: topPx,
      palette: "Turbo", levels: 10, opacity: 0.95,
      domain: domT
    });
  }

  // streamlines on a HiDPI canvas
  const dpr = (window.devicePixelRatio || 1);
  const cvs = host.append("canvas")
    .attr("class", "uv-canvas")
    .attr("width",  Math.round((cols * cellSize) * dpr))
    .attr("height", Math.round((rows * cellSize) * dpr))
    .style("width",  (cols * cellSize) + "px")
    .style("height", (rows * cellSize) + "px")
    .style("position", "absolute")
    .style("left", leftPx + "px")
    .style("top",  topPx  + "px")
    .style("pointer-events", "none");

  if (flags && flags.uv && mats.u && mats.v) {
    const ctx = cvs.node().getContext("2d", { alpha: true });
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.imageSmoothingEnabled = false;
    ctx.clearRect(0, 0, cols * cellSize, rows * cellSize);

    const prevLW = ctx.lineWidth, prevAlpha = ctx.globalAlpha, prevCap = ctx.lineCap;
    ctx.lineWidth = Math.max(1 / dpr, 0.6);
    ctx.globalAlpha = 0.55;
    ctx.lineCap = "round";

    drawStreamlines(ctx, mats.u, mats.v, {
      cols, rows, cell: cellSize,
      density: 0.65, stepFrac: 0.26, maxSteps: 90,
      chevronEvery: 30, chevronLenMin: 1, chevronLenMax: 10
    });

    ctx.lineCap = prevCap; ctx.globalAlpha = prevAlpha; ctx.lineWidth = prevLW;
  }
}



function drawConceptHistogram(conceptId, segs){
  const host = document.getElementById(`hist-${conceptId}`);
  if (!host) return;

  host.innerHTML = "";
  if (!segs || segs.length === 0) return;

  // dimensions
  const Wcss = host.clientWidth || 260;
  const Hcss = host.clientHeight || 150;

  // HiDPI canvas
  const dpr = (window.devicePixelRatio || 1);
  const canvas = document.createElement("canvas");
  canvas.style.width  = Wcss + "px";
  canvas.style.height = Hcss + "px";
  canvas.width  = Math.round(Wcss * dpr);
  canvas.height = Math.round(Hcss * dpr);
  host.appendChild(canvas);

  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, Wcss, Hcss);

  // inner plot box
  const m = { top: 10, right: 12, bottom: 34, left: 34 };
  const iw = Wcss - m.left - m.right;
  const ih = Hcss - m.top  - m.bottom;

  // data (already normalized to 0..1 against first N_SAMPLES)
  const vals = gatherMaskedValues(segs);

  // x scale + histogramner
  const x = d3.scaleLinear().domain([0,1]).range([0, iw]);
  const histogram = d3.histogram().domain(x.domain()).thresholds(x.ticks(24));

  // --- use q, t, ws, sec (NOT u, v) ---
  const series = ["q","t","ws","sec"];
  const bins = {};
  series.forEach(k => { bins[k] = histogram(vals[k]); });

  const yMax = d3.max(series.map(k => d3.max(bins[k], d => d.length))) || 1;
  const y = d3.scaleLinear().domain([0, yMax]).nice().range([ih, 0]);

  // axes
  ctx.save();
  ctx.translate(m.left, m.top);
  ctx.strokeStyle = "#e5e7eb";
  ctx.lineWidth = 1;

  // x axis ticks
  const xticks = x.ticks(6);
  ctx.beginPath();
  xticks.forEach(t => {
    const xx = Math.round(x(t)) + 0.5;
    ctx.moveTo(xx, ih);
    ctx.lineTo(xx, ih + 4);
  });
  ctx.stroke();
  ctx.fillStyle = "#475569";
  ctx.font = "11px system-ui, -apple-system, Segoe UI, Roboto, sans-serif";
  ctx.textAlign = "center";
  ctx.textBaseline = "top";
  xticks.forEach(t => {
    const xx = Math.round(x(t));
    ctx.fillText(t.toFixed(1), xx, ih + 6);
  });

  // y axis ticks
  const yticks = y.ticks(4);
  ctx.strokeStyle = "#e5e7eb";
  ctx.beginPath();
  yticks.forEach(t => {
    const yy = Math.round(y(t)) + 0.5;
    ctx.moveTo(0, yy);
    ctx.lineTo(iw, yy);
  });
  ctx.stroke();
  ctx.fillStyle = "#475569";
  ctx.textAlign = "right";
  ctx.textBaseline = "middle";
  yticks.forEach(t => {
    const yy = Math.round(y(t));
    ctx.fillText(String(t), -6, yy);
  });
  ctx.restore();

  // bars
  ctx.save();
  ctx.translate(m.left, m.top);
  series.forEach(k => {
    ctx.fillStyle = colors[k];       // colors has q,t,ws,sec in your file
    ctx.globalAlpha = 0.40;
    bins[k].forEach(b => {
      const x0 = x(b.x0), x1 = x(b.x1);
      const w  = Math.max(0, x1 - x0);
      const h  = ih - y(b.length);
      ctx.fillRect(x0, y(b.length), w, h);
    });
  });
  ctx.restore();

  // legend
  ctx.save();
  ctx.translate(Wcss - m.right - 90, m.top);
  ctx.textBaseline = "top";
  let i = 0;
  series.forEach(k => {
    ctx.fillStyle = colors[k];
    ctx.globalAlpha = 0.4;
    ctx.fillRect(0, i*14, 10, 10);
    ctx.globalAlpha = 1;
    ctx.strokeStyle = colors[k];
    ctx.strokeRect(0, i*14, 10, 10);
    ctx.fillStyle = "#334155";
    ctx.fillText(k, 14, i*14);
    i++;
  });
  ctx.restore();

  // X label
  ctx.save();
  ctx.fillStyle = "#334155";
  ctx.textAlign = "center";
  ctx.textBaseline = "top";
  ctx.fillText("Input variable value", m.left + iw / 2, m.top + ih + 20);
  ctx.restore();

  // Y label
  ctx.save();
  ctx.fillStyle = "#334155";
  ctx.translate(1, m.top + ih / 2);
  ctx.rotate(-Math.PI / 2);
  ctx.textAlign = "center";
  ctx.textBaseline = "top";
  ctx.fillText("count", 0, 0);
  ctx.restore();
}


async function drawTcavSelector(){
  const ROWS = 70, COLS = 45;
  const CELL = { size: 5.2, gap: 0.6, corner: 1.2,
    strokeUnsel:"#e5e7eb", strokeSel:"#4b5563"
  };
  const margin = { top: 8, right: 8, bottom: 8, left: 8 };
  const pxW  = COLS * CELL.size, pxH = ROWS * CELL.size;
  const Wsvg = pxW + margin.left + margin.right;
  const Hsvg = pxH + margin.top  + margin.bottom;

  const root = d3.select("#tcav-selector");
  let svg = root.select("svg.tcav-sel");
  if (svg.empty()) svg = root.append("svg").attr("class","tcav-sel");
  svg.attr("width", Wsvg).attr("height", Hsvg).style("display","block");
  svg.selectAll("*").remove();

  // ---- LAYERS: bottom → top ----
  const heatLayer    = svg.append("g").attr("class","tcav-heat"); // bottom (no transform)
  const gridLayer    = svg.append("g").attr("class","tcav-grid")
                          .attr("transform", `translate(${margin.left},${margin.top})`);
  const overlayLayer = svg.append("g").attr("class","tcav-overlay")
                          .attr("transform", `translate(${margin.left},${margin.top})`);
  const coastLayer   = svg.append("g").attr("class","coastline-overlay")
                          .attr("transform", `translate(${margin.left},${margin.top})`);

  // 1) background heat (70×45) — SAME MODES
  const modeSel = document.getElementById("tcav-mode");
  const mode    = (modeSel?.value || "topology");
  let base70x45 = [];
  try {
    base70x45 = await fetchTcavBase(mode);    // returns 70×45 nested array
  } catch(e) {
    console.warn("tcav_base failed:", e);
    base70x45 = Array.from({length:70}, () => Array(45).fill(0));
  }
  const palette  = (mode === "error") ? "Reds" : "Greens";
  const cellBase = CELL.size;                 // ← grid and heat are same resolution now

  // draw heat at the bottom
  drawFilledContoursinTCAV(heatLayer, base70x45, {
    cols: 45, rows: 70, cell: cellBase,
    left: margin.left, top: margin.top,
    palette, levels: 14, opacity: 0.95
  });

  // 2) 70×45 selectable grid (middle)
  const cells = [];
  for (let r = 0; r < ROWS; r++) {
    for (let c = 0; c < COLS; c++) {
      const x = c * CELL.size, y = r * CELL.size;
      const w = CELL.size - 2*CELL.gap, h = CELL.size - 2*CELL.gap, k = r*COLS + c;
      const rect = gridLayer.append("rect")
        .attr("x", x).attr("y", y).attr("width", w).attr("height", h)
        .attr("rx", CELL.corner).attr("ry", CELL.corner)
        .attr("fill", "rgba(255,255,255,0)")
        .attr("class", "tcav2-cell").attr("data-idx", k)
        .attr("stroke", CELL.strokeUnsel).attr("stroke-width", 0.9);
      cells.push({ r, c, k, x, y, w, h, hitW: CELL.size, hitH: CELL.size,
                   cx: x + CELL.size/2, cy: y + CELL.size/2, rect });
    }
  }

  // selection paint (middle)
  function paintTcav(){
    const S = new Set(window.tcavSummaryPixels || []);
    gridLayer.selectAll("rect.tcav2-cell").each(function(){
      const idx = +this.getAttribute("data-idx");
      const on  = S.has(idx);
      this.setAttribute("stroke", on ? CELL.strokeSel : CELL.strokeUnsel);
      this.setAttribute("stroke-width", on ? 2.0 : 0.9);
      this.classList.toggle("selected", on);
    });
    overlayLayer.selectAll("circle.tcav-dot").remove();
    (window.tcavSummaryPixels || []).forEach(k => {
      const cell = cells[k]; if (!cell) return;
      overlayLayer.append("circle")
        .attr("class","tcav-dot")
        .attr("cx", cell.cx).attr("cy", cell.cy)
        .attr("r", 1.2).attr("fill", "#111");
    });
  }

  // 3) LASSO (middle)
  let pts = [], path = null;

  svg.on("mousedown", function(){
    const [sx, sy] = d3.mouse(this);
    if (sx < margin.left || sy < margin.top ||
        sx > Wsvg - margin.right || sy > Hsvg - margin.bottom) return;
    pts = [];
    const px = sx - margin.left, py = sy - margin.top;
    path = overlayLayer.append("path").attr("class","lasso-path").attr("d", `M${px},${py}`);
    d3.select(window).on("mousemove.tcav", mousemove).on("mouseup.tcav", mouseup);
  });

  function mousemove(){
    const [mx, my] = d3.mouse(svg.node());
    const px = mx - margin.left, py = my - margin.top;
    pts.push([px, py]);
    path.attr("d", path.attr("d") + ` L${px},${py}`);
  }

  function segInter(a,b,c,d){
    const cross = (p,q,r)=> (q[0]-p[0])*(r[1]-p[1]) - (q[1]-p[1])*(r[0]-p[0]);
    const onSeg = (p,q,r)=> Math.min(p[0],q[0])<=r[0]+1e-9 && r[0]<=Math.max(p[0],q[0])+1e-9 &&
                             Math.min(p[1],q[1])<=r[1]+1e-9 && r[1]<=Math.max(p[1],q[1])+1e-9 &&
                             Math.abs(cross(p,q,r))<1e-9;
    const c1=cross(a,b,c), c2=cross(a,b,d), c3=cross(c,d,a), c4=cross(c,d,b);
    if (c1===0 && onSeg(a,b,c)) return true;
    if (c2===0 && onSeg(a,b,d)) return true;
    if (c3===0 && onSeg(c,d,a)) return true;
    if (c4===0 && onSeg(c,d,b)) return true;
    return (c1>0)!=(c2>0) && (c3>0)!=(c4>0);
  }
  function rectTouched(poly, x, y, w, h){
    if (poly.length < 3) return false;
    if (d3.polygonContains(poly, [x + w/2, y + h/2])) return true;
    const edges = [ [[x,y],[x+w,y]], [[x+w,y],[x+w,y+h]],
                    [[x+w,y+h],[x,y+h]], [[x,y+h],[x,y]] ];
    for (let i=0, j=poly.length-1; i<poly.length; j=i++){
      const A = poly[j], B = poly[i];
      for (const [C,D] of edges) if (segInter(A,B,C,D)) return true;
    }
    return false;
  }

  async function mouseup(){
    d3.select(window).on("mousemove.tcav", null).on("mouseup.tcav", null);
    if (!path || pts.length < 3) { if (path) path.remove(); return; }
    if (pts[0][0] !== pts[pts.length-1][0] || pts[0][1] !== pts[pts.length-1][1]) pts.push(pts[0]);

    const sel = [];
    for (const cell of cells) {
      if (rectTouched(pts, cell.x, cell.y, cell.hitW, cell.hitH)) sel.push(cell.k);
    }
    window.tcavSummaryPixels = Array.from(new Set(sel));
    paintTcav();

    if (path) setTimeout(() => { try { path.remove(); } catch(e){} }, 120);

    // ← now wire to SLIC-on-pred backend for first 400 instances
    await requestSegmentsPred(window.tcavSummaryPixels);
  }

  paintTcav();

  // 4) Coastline (top)
  const project = makeLonLatProject(COAST_BBOX, pxW, pxH);
  const coast   = await ensureCoastline();
  renderCoastline(coastLayer, coast.features, project, { stroke: "#111", strokeWidth: 1.0 });
}

// Wire dropdown → redraw selector
function wireTcavSelector(){
  const sel = document.getElementById("tcav-mode");
  if (sel) sel.addEventListener("change", () => drawTcavSelector());
  drawTcavSelector();
}

function renderTcavDendrogram(hc){
  const rootSel = d3.select("#tcav-dendro").html("");
  if (!hc || !hc.Z || !hc.leaves || !hc.leaves.length) return;

  const Z = hc.Z, leaves = hc.leaves.map(d=>+d);
  const box = document.getElementById("tcav-dendro");
  const W = (box && box.clientWidth) ? box.clientWidth : 480;   // guard 0-width
  const H = 150, m = { top: 6, right: 6, bottom: 16, left: 28 };
  const iw = Math.max(40, W - m.left - m.right), ih = H - m.top - m.bottom;

  const svg = rootSel.append("svg").attr("width", W).attr("height", H);
  const g   = svg.append("g").attr("transform", `translate(${m.left},${m.top})`);

  const heightMax = (hc.height_max != null ? +hc.height_max : (d3.max(Z, d => +d[2]) || 1));
  const y = d3.scaleLinear().domain([0, heightMax]).range([ih, 0]);

  // Position leaves by their ORDER in `leaves`, not their ID
  const n = leaves.length;
  const orderIdx = new Map(leaves.map((id, i) => [id, i]));
  const x = d3.scalePoint().domain(d3.range(n).map(String)).range([0, iw]);

  // Build cluster nodes bottom-up
  const nodes = {};
  for (let i = 0; i < n; i++){
    const pos = orderIdx.get(i);          // where leaf `i` appears in `leaves`
    nodes[i] = { id:i, leaf:true, h:0, x:x(String(pos)), y:y(0) };
  }
  let next = n;
  Z.forEach(row => {
    const i = row[0]|0, j = row[1]|0, h = +row[2];
    const a = nodes[i], b = nodes[j];
    nodes[next] = { id:next, leaf:false, h:h, children:[a,b] };
    next++;
  });
  const root = nodes[next-1];

  (function layout(node){
    if (node.leaf) return;
    node.children.forEach(layout);
    node.x = (node.children[0].x + node.children[1].x)/2;
    node.y = y(node.h);
  })(root);

  (function draw(node){
    if (!node.children) return;
    node.children.forEach(ch => {
      g.append("path")
       .attr("d", `M${ch.x},${ch.y}V${node.y}H${node.x}`)
       .attr("fill","none").attr("stroke","#374151").attr("stroke-width",1);
      draw(ch);
    });
  })(root);

  // Draggable cut line that ONLY sets window.tcavClusterCut (TCAV-only)
  const initCut = (Number.isFinite(window.tcavClusterCut) && window.tcavClusterCut > 0)
    ? Math.min(Math.max(window.tcavClusterCut, 0), heightMax)
    : heightMax * 0.5;
  const initY = y(initCut);

  const line = g.append("line")
    .attr("x1",0).attr("x2",iw).attr("y1",initY).attr("y2",initY)
    .attr("stroke","#ef4444").attr("stroke-width",2)
    .attr("cursor","ns-resize")
    .call(d3.drag()
      .on("drag", function(){ const yy=Math.max(0,Math.min(ih,d3.event.y)); d3.select(this).attr("y1",yy).attr("y2",yy); })
      .on("end",  function(){ const yy=Math.max(0,Math.min(ih,d3.event.y)); window.tcavClusterCut = y.invert(yy); /* re-request below */ 
                              if (Array.isArray(window.tcavSummaryPixels) && window.tcavSummaryPixels.length){
                                requestSegmentsPred(window.tcavSummaryPixels);
                              }})
    );

  g.on("click", function(){
    const mpt = d3.mouse(this);
    const yy = Math.max(0, Math.min(ih, mpt[1]));
    line.attr("y1",yy).attr("y2",yy);
    window.tcavClusterCut = y.invert(yy);
    if (Array.isArray(window.tcavSummaryPixels) && window.tcavSummaryPixels.length){
      requestSegmentsPred(window.tcavSummaryPixels);
    }
  });

  g.append("g").call(d3.axisLeft(y).ticks(4));
}

function renderTcavClusterPills(segments){
  const root = d3.select("#tcav-cluster-pills").html("");
  if (!Array.isArray(segments) || !segments.length) return;

  window.tcavClusterFilter = window.tcavClusterFilter || new Set();
  const counts = {};
  for (const s of segments) counts[s.cluster ?? 0] = (counts[s.cluster ?? 0] || 0) + 1;

  Object.keys(counts).sort((a,b)=>+a - +b).forEach(k=>{
    const cid = +k, active = window.tcavClusterFilter.has(cid);
    root.append("span")
      .attr("class","cluster-pill" + (active ? " active" : ""))
      .text(`C${cid} (${counts[cid]})`)
      .on("click",()=>{
        if (window.tcavClusterFilter.has(cid)) window.tcavClusterFilter.delete(cid);
        else window.tcavClusterFilter.add(cid);
        renderSegmentsPred(window._lastSegmentsTcav || []);
        // re-render pills to refresh active styling
        renderTcavClusterPills(window._lastSegmentsTcav || []);
      });
  });

  root.append("span")
    .attr("class","cluster-pill clear")
    .text("Clear")
    .on("click",()=>{
      window.tcavClusterFilter.clear();
      renderSegmentsPred(window._lastSegmentsTcav || []);
      renderTcavClusterPills(window._lastSegmentsTcav || []);
    });
}

function buildTcavDateSliderFromSegments(segments){
  const box = document.getElementById("tcav-date-slider");
  const lab = document.getElementById("tcav-date-val");
  if (!box || !lab) return;

  const dates = (segments||[])
    .map(s => Number(s.date))
    .filter(Number.isFinite);
  if (!dates.length) return;

  const sorted = Array.from(new Set(dates)).sort((a,b)=>a-b);
  window.tcavDateSorted = sorted;

  // default to full span (or keep previous if still valid)
  const prevLo = window.tcavDateIdxLo ?? 0;
  const prevHi = window.tcavDateIdxHi ?? (sorted.length-1);
  const iLo = Math.max(0, Math.min(prevLo, sorted.length-1));
  const iHi = Math.max(iLo, Math.min(prevHi, sorted.length-1));

  const formatIdx = i => fmtYmd(sorted[i]);

  if (window._tcavDateSlider){
    window._tcavDateSlider.setRange(0, sorted.length-1);
    window._tcavDateSlider.setValues(iLo, iHi, true);
  } else {
    window._tcavDateSlider = new DualSlider("#tcav-date-slider", {
      min: 0,
      max: sorted.length - 1,
      step: 1,
      values: [iLo, iHi],
      fillColor: "#c6dbef",
      format: formatIdx,
      onChange: (loIdx, hiIdx) => {
        // keep indices & derived date bounds
        window.tcavDateIdxLo = Math.min(loIdx, hiIdx);
        window.tcavDateIdxHi = Math.max(loIdx, hiIdx);
        const lo = sorted[window.tcavDateIdxLo];
        const hi = sorted[window.tcavDateIdxHi];
        lab.textContent = `${fmtYmd(lo)}–${fmtYmd(hi)}`;
        // re-render filtered view
        renderSegmentsPred(window._lastSegmentsTcav || []);
      }
    });
  }

  // initialize label
  window.tcavDateIdxLo = iLo;
  window.tcavDateIdxHi = iHi;
  lab.textContent = `${formatIdx(iLo)}–${formatIdx(iHi)}`;
}

function drawTcavHistogram(segList) {
  const host = document.getElementById("tcav-hist");
  if (!host) return;

  host.innerHTML = "";
  if (!Array.isArray(segList) || !segList.length) return;

  const values = getTcavSegmentNormalizedSamples(segList);
  if (!values.length) return;

  const margin = { top: 10, right: 10, bottom: 35, left: 55 };
  const width  = (host.clientWidth || 260) - margin.left - margin.right;
  const height = 180 - margin.top - margin.bottom;

  const svg = d3.select(host)
    .append("svg")
    .attr("width", width + margin.left + margin.right)
    .attr("height", height + margin.top + margin.bottom);

  const g = svg.append("g")
    .attr("transform", `translate(${margin.left},${margin.top})`);

  const x = d3.scaleLinear().domain([0, 1]).range([0, width]);

  const histogram = d3.histogram()
    .domain(x.domain())
    .thresholds(x.ticks(20));

  const bins = histogram(values);

  const y = d3.scaleLinear()
    .domain([0, d3.max(bins, d => d.length) || 1])
    .nice()
    .range([height, 0]);

  g.selectAll("rect")
    .data(bins)
    .enter().append("rect")
      .attr("x", d => x(d.x0) + 1)
      .attr("y", d => y(d.length))
      .attr("width", d => Math.max(0, x(d.x1) - x(d.x0) - 1))
      .attr("height", d => height - y(d.length))
      .attr("fill", "#4BA3C3")
      .attr("opacity", 0.8);

  g.append("g")
    .attr("transform", `translate(0,${height})`)
    .call(d3.axisBottom(x).ticks(5));

  g.append("g")
    .call(d3.axisLeft(y).ticks(4))
    .call(ax => ax.select(".domain").remove())
    .call(ax => ax.selectAll(".tick line").attr("stroke", "#e5e7eb"));

  // X label
  g.append("text")
    .attr("x", width / 2)
    .attr("y", height + 30)
    .attr("text-anchor", "middle")
    .style("font-size", 15)
    .text("Output variable value");

  // Y label
  g.append("text")
    .attr("transform", "rotate(-90)")
    .attr("x", -height / 2)
    .attr("y", -margin.left + 10)
    .attr("text-anchor", "middle")
    .style("font-size", 15)
    .text("Count");

  // Legend (top-right): Precipitation
  const legend = svg.append("g")
    .attr("transform", `translate(${margin.left + width},${margin.top})`);

  legend.append("rect")
    .attr("x", -16)
    .attr("y", 0)
    .attr("width", 10)
    .attr("height", 10)
    .attr("fill", "#4BA3C3");   // same color as histogram bars

  legend.append("text")
    .attr("x", -20)
    .attr("y", 8)
    .attr("text-anchor", "end")
    .style("font-size", 12)
    .text("Precipitation");
}

async function requestSegmentsPred(pixels){
  const res = await fetch("/segments_pred", {
    method:"POST",
    headers:{"Content-Type":"application/json"},
    body:JSON.stringify({ pixels, n_instances:400, cut: (window.tcavClusterCut || 0) })
  });
  if(!res.ok){ console.error("/segments_pred", res.status, await res.text()); return; }

  const js = await res.json();
  console.log("[/segments_pred]", js?.segments?.length || 0, "segments");

  (js.segments || []).forEach(s => { if (s.cluster == null) s.cluster = 0; });

  const segs = Array.isArray(js.segments) ? js.segments : [];
  // draw dendrogram and cluster pills in TCAV area only
  renderTcavDendrogram(js.hc);
  renderTcavClusterPills(js.segments || []);
  buildTcavDateSliderFromSegments(segs);

  window._lastSegmentsTcav = segs.slice();
  await renderSegmentsPred(window._lastSegmentsTcav);
}

async function renderSegmentsPred(segments) {
  console.log("%c[renderSegmentsPred] called", "color:#16a34a;font-weight:600",
              { total: Array.isArray(segments) ? segments.length : 0 });

  const list = d3.select("#tcav-segments");
  if (list.empty()) return;
  list.html(""); // clear

  const full = Array.isArray(segments) ? segments : (window._lastSegmentsTcav || []);

  // Filter by cluster pills (your existing logic)...
  let data = full.filter(s => !window.tcavHiddenSids?.has(`${s.inst}:${s.seg}`));
  if (window.tcavClusterFilter?.size) {
    data = data.filter(s => window.tcavClusterFilter.has(Number(s.cluster ?? 0)));
  }

  if (Array.isArray(window.tcavDateSorted) && window.tcavDateSorted.length){
    const loDate = window.tcavDateSorted[window.tcavDateIdxLo ?? 0];
    const hiDate = window.tcavDateSorted[window.tcavDateIdxHi ?? (window.tcavDateSorted.length-1)];
    data = data.filter(s => {
      const d = Number(s.date);
      return Number.isFinite(d) && d >= loDate && d <= hiDate;
    });
  }

  // sort (cluster → tSNE → inst/seg)
  const sorted = data.slice().sort((a,b)=>{
    if ((a.cluster??0)!==(b.cluster??0)) return (a.cluster??0)-(b.cluster??0);
    const A=a.tsne_order??null, B=b.tsne_order??null;
    if (A!=null && B!=null) return A-B;
    const ai=a.id_inst??a.inst??0, as=a.id_seg??a.seg??0;
    const bi=b.id_inst??b.inst??0, bs=b.id_seg??b.seg??0;
    return (ai-bi)||(as-bs);
  });

  // RMSE → border color
  const rmseMin = d3.min(full, d => d.rmse ?? Infinity);
  const rmseMax = d3.max(full, d => d.rmse ?? -Infinity);
  const rmseColor = d3.scaleSequential(d3.interpolateReds)
                      .domain([Number.isFinite(rmseMin)?rmseMin:0, Number.isFinite(rmseMax)?rmseMax:1])
                      .clamp(true);

  const coast = await ensureCoastline();

  // fixed geometry (no distortion)
  const H = 70, W = 45;
  const CELL = 3, PAD = 6;              // same for every tile
  const svgW = W * CELL + PAD * 2;
  const svgH = H * CELL + PAD * 2;

  // cluster headers
  const byClusterCount = {};
  full.forEach(s => { const k = s.cluster ?? 0; byClusterCount[k] = (byClusterCount[k]||0)+1; });

  let current = null;
  for (const seg of sorted) {
    const cid = seg.cluster ?? 0;

    if (cid !== current) {
      current = cid;
      list.append("div")
        .attr("class","cluster-header" + (window.tcavClusterFilter.has(cid) ? " active" : "" ))
        .text(`Cluster ${cid} (${byClusterCount[cid] || 0})`)
        .on("click", () => {
          if (window.tcavClusterFilter.has(cid)) window.tcavClusterFilter.delete(cid);
          else window.tcavClusterFilter.add(cid);
          renderSegmentsPred(window._lastSegmentsTcav || []);
        });
    }

    const instId = seg.id_inst ?? seg.inst ?? "?";
    const segId  = seg.id_seg  ?? seg.seg  ?? "?";
    const mask70 = Array.isArray(seg.mask70) ? seg.mask70
                  : (Array.isArray(seg.mask) ? seg.mask : null);
    const F      = seg.pred; // 70×45 precipitation

    if (!mask70 || !F) continue;

    // card + caption + date (same as builder)
    const card = list.append("div").attr("class","card tile-card");
    const cap  = card.append("div").attr("class","tile-caption");
    cap.append("span").attr("class","cap-left").text(`inst ${instId} · seg ${segId}  `);
    const dtxt = fmtYmd(seg.date);
    if (dtxt) cap.append("span").attr("class","tile-date").text(dtxt);

    // remove (×)
    card.append("button").attr("class","tile-remove").text("×")
      .on("click",()=>{
        const sid = `${instId}:${segId}`;

        window.tcavHiddenSids.add(sid);
        window._lastSegmentsTcav = (window._lastSegmentsTcav||[])
          .filter(s => `${s.inst}:${s.seg}` !== sid);

        renderSegmentsPred(window._lastSegmentsTcav || []);
      });

    // ---- fixed-size, high-res contours over GREY background ----
    const host = card.append("div").attr("class","uv-host").node();

    const svg = d3.select(host).append("svg")
      .attr("width", svgW).attr("height", svgH)
      .style("display","block");

    // 1) flat grey background (non-segment)
    svg.append("rect")
      .attr("x", PAD).attr("y", PAD)
      .attr("width",  W*CELL)
      .attr("height", H*CELL)
      .attr("fill", "#e5e7eb");

    // 2) mask the field: numeric inside, NaN outside (contours ignore NaN)
    const Fmasked = Array.from({length:H}, (_, r) =>
      Array.from({length:W}, (_, c) => mask70[r][c] ? +F[r][c] : NaN)
    );

    // 3) draw high-res contours for the FULL frame (fixed size)
    drawFilledContours(svg, Fmasked, {
      cols: W, rows: H, cell: CELL,
      left: PAD, top: PAD,
      palette: "Blues", levels: 10, opacity: 0.95
    });  // uses your helper; no cropping → no scale drift  :contentReference[oaicite:0]{index=0}

    // border by RMSE
    const bc = Number.isFinite(seg.rmse) ? rmseColor(seg.rmse) : "#999";
    d3.select(host).style("border", `4px solid ${bc}`)
                   .style("borderRadius","10px")
                   .style("padding","2px");

    // coastline aligned to the same frame
    const project = makeLonLatProject(COAST_BBOX, W*CELL, H*CELL);
    svg.select("g.coastline-overlay").remove();
    renderCoastline(svg.append("g").attr("class","coastline-overlay")
                       .attr("transform",`translate(${PAD},${PAD})`),
                    coast.features, project, { stroke:"#111", strokeWidth:1.1 });
  }
  drawTcavHistogram(data);
}

// Date <-> inst
function mapTcavSegmentsToPayload(segs) {
  return (segs || []).map(s => {
    const m = (Array.isArray(s.mask) ? s.mask : (Array.isArray(s.mask70) ? s.mask70 : null)) || [];
    const H = m.length;
    const W = H ? m[0].length : 0;
    const flat = new Array(H * W);
    let k = 0;
    for (let r = 0; r < H; r++) {
      for (let c = 0; c < W; c++) {
        flat[k++] = m[r][c] ? 1 : 0;
      }
    }
    return {
      inst: (s.id_inst ?? s.inst),
      mask70_flat: flat
    };
  });
}

function serializeCurrentTcavSegments() {
  const segs = (window._lastSegmentsTcav || []);
  let data = segs.slice();

  if (window.tcavClusterFilter?.size) {
    data = data.filter(s => window.tcavClusterFilter.has(Number(s.cluster ?? 0)));
  }

  if (Array.isArray(window.tcavDateSorted) && window.tcavDateSorted.length) {
    const lo = window.tcavDateSorted[window.tcavDateIdxLo ?? 0];
    const hi = window.tcavDateSorted[window.tcavDateIdxHi ?? (window.tcavDateSorted.length - 1)];
    data = data.filter(s => {
      const d = Number(s.date);
      return Number.isFinite(d) && d >= lo && d <= hi;
    });
  }

  if (window.tcavHiddenSids && window.tcavHiddenSids.size) {
    data = data.filter(s => !window.tcavHiddenSids.has(`${s.inst}:${s.seg}`));
  }

  return mapTcavSegmentsToPayload(data);
}

function serializeAllTcavSegmentsRaw() {
  return mapTcavSegmentsToPayload(window._lastSegmentsTcav || []);
}


// // POST {A,B,C, segments_pred} to /tcav
// async function postTcav(payload){
//   const r = await fetch("/tcav", {
//     method: "POST",
//     headers: {"Content-Type": "application/json"},
//     body: JSON.stringify(payload)
//   });
//   if (!r.ok) throw new Error(`/tcav ${r.status}`);
//   return r.json();
// }

function sleep(ms) {
  return new Promise(resolve => setTimeout(resolve, ms));
}

async function postTcav(payload) {
  const startRes = await fetch("/tcav_start", {
    method: "POST",
    headers: {"Content-Type": "application/json"},
    body: JSON.stringify(payload),
  });

  if (!startRes.ok) {
    throw new Error(`/tcav_start ${startRes.status}`);
  }

  const { job_id } = await startRes.json();
  console.log("[TCAV] started job", job_id);

  while (true) {
    const statusRes = await fetch(`/tcav_status/${job_id}`);
    if (!statusRes.ok) {
      throw new Error(`/tcav_status ${statusRes.status}`);
    }

    const data = await statusRes.json();
    console.log("[TCAV] status", data.status, data);

    if (data.status === "done") {
      return data.result;
    }

    if (data.status === "error") {
      throw new Error(data.error || "TCAV failed");
    }

    await sleep(3000);
  }
}


document.getElementById("computeBtn")?.addEventListener("click", async () => {
  const statusEl = document.getElementById("tcav-status");

  try {
    resetTimingTable();
    if (statusEl) statusEl.textContent = "Computing...";
    

    let predSegs = serializeCurrentTcavSegments();

    if (!predSegs.length && (window._lastSegmentsTcav || []).length) {
      console.warn("[TCAV] filtered segments_pred is empty, fallback to raw prediction segments");
      predSegs = serializeAllTcavSegmentsRaw();
    }

    const payload = {
      A: serializeConcept("A"),
      B: serializeConcept("B"),
      C: serializeConcept("C"),
      segments_input: serializeAllInputSegments(),
      segments_pred: predSegs,
      seg_mode: (window.segMode || "all")
    };

    const conceptSizes = {
      A: payload.A.length,
      B: payload.B.length,
      C: payload.C.length
    };

    console.log("[TCAV] concept sizes", conceptSizes);
    console.log("[TCAV] payload sizes", {
      A: payload.A.length,
      B: payload.B.length,
      C: payload.C.length,
      segments_input: payload.segments_input.length,
      segments_pred: payload.segments_pred.length
    });
    console.log("[TCAV] payload =", payload);

    if (!payload.segments_pred.length) {
      throw new Error("Prediction cohort is empty. Please select prediction segments first.");
    }

    const nonEmptyConcepts =
      (payload.A.length > 0 ? 1 : 0) +
      (payload.B.length > 0 ? 1 : 0) +
      (payload.C.length > 0 ? 1 : 0);

    if (nonEmptyConcepts < 2) {
      throw new Error("Please make sure at least two concepts contain segments.");
    }

    const res = await postTcav(payload);
    console.log("[TCAV] result:", res);
    const timing = res?.timing || res?.result?.timing || null;

    if (timing) {
      renderTimingTable(timing);
    } else {
    console.warn("[TCAV][TIMING] no timing info returned from backend");
  }

    

    if (timing) {
    console.log("[TCAV][TIMING] raw =", timing);

    console.table([{
    compute_tcav_total_sec: Number(timing.compute_tcav_total_sec || 0).toFixed(4),
    cav_fit_total_sec: Number(timing.cav_fit_total_sec || 0).toFixed(4),
    cav_fit_calls: timing.cav_fit_calls || 0,
    cav_cache_hits: timing.cav_cache_hits || 0,
    cav_cache_misses: timing.cav_cache_misses || 0,
    grad_build_total_sec: Number(timing.grad_build_total_sec || 0).toFixed(4),
    grad_build_calls: timing.grad_build_calls || 0,
    grad_cache_hits: timing.grad_cache_hits || 0,
    grad_cache_misses: timing.grad_cache_misses || 0
    }]);
    } else {
      console.warn("[TCAV][TIMING] no timing info returned from backend");
      }
      if (timing && statusEl) {
      statusEl.textContent =
    `Done! total=${Number(timing.compute_tcav_total_sec || 0).toFixed(2)}s, ` +
    `cav=${Number(timing.cav_fit_total_sec || 0).toFixed(2)}s, ` +
    `grad=${Number(timing.grad_build_total_sec || 0).toFixed(2)}s`;
        }
    console.log("[TCAV] result sizes", {
      runs: Array.isArray(res?.runs) ? res.runs.length : -1,
      per_var_runs: Array.isArray(res?.per_var_runs) ? res.per_var_runs.length : -1,
      pca_layers: res?.pca_by_layer ? Object.keys(res.pca_by_layer).length : 0,
      pca_segments: Array.isArray(res?.pca_segments) ? res.pca_segments.length : -1
    });

    // 只在後端真的有回 pca_segments 時才覆蓋
    const globalSegs = Array.isArray(res?.pca_segments) ? res.pca_segments : [];
    if (globalSegs.length) {
      const allBySid = {};
      for (const s of globalSegs) {
        const inst = s.id_inst ?? s.inst;
        const seg  = s.id_seg  ?? s.seg;
        const key  = `${inst}:${seg}`;
        allBySid[key] = s;
      }
      window._allSegmentsBySid = allBySid;
    } else {
      console.warn("[TCAV] pca_segments is empty; keep previous _allSegmentsBySid");
      window._allSegmentsBySid = window._allSegmentsBySid || {};
    }

    d3.select("#tcav-bar-chart").html("");
    d3.select("#tcav-heatmap").html("");
    d3.select("#pca-scatter").html("");

    let drewSomething = false;

    if (Array.isArray(res?.runs) && res.runs.length) {
      drawTcavBarChart(res.runs);
      drewSomething = true;
    } else {
      d3.select("#tcav-bar-chart")
        .append("div")
        .attr("class", "muted small")
        .text("No TCAV results to display. Check whether Concept A/B/C all contain segments.");
    }

    if (Array.isArray(res?.per_var_runs) && res.per_var_runs.length) {
      drawTcavHeatmap(res.per_var_runs, res.variables || null);
      drewSomething = true;
    } else {
      d3.select("#tcav-heatmap")
        .append("div")
        .attr("class", "muted small")
        .text("No per-variable TCAV results.");
    }

    if (res?.pca_by_layer && Object.keys(res.pca_by_layer).length) {
      window._pcaByLayer = Object.fromEntries(
        Object.entries(res.pca_by_layer).map(([k, v]) => [String(k), v])
      );
      console.log("[TCAV] drawing PCA with layers:", Object.keys(window._pcaByLayer));
      drawPcaScatterplot();
      drewSomething = true;
    } else {
      d3.select("#pca-scatter")
        .append("div")
        .attr("class", "muted small")
        .text("No PCA data.");
    }

    if (statusEl) {
      statusEl.textContent = drewSomething
        ? "Done!"
        : "Done, but no drawable results were returned.";
    }
  } catch (err) {
    console.error("[TCAV] compute failed:", err);
    if (statusEl) {
      statusEl.textContent = `Failed: ${err.message || err}`;
    }
  }
});

function drawTcavBarChart(runs) {
  const host = d3.select("#tcav-bar-chart");
  if (host.empty()) return;

  const dataArray = Array.isArray(runs) ? runs : [];
  host.selectAll("*").remove();

  if (!dataArray.length) {
    host.append("div")
      .attr("class", "muted small")
      .text("No TCAV results to display.");
    return;
  }

  const TCAV_LAYERS = [1, 2, 3, 4];
  const layerColors = d3.scaleOrdinal()
    .domain(TCAV_LAYERS)
    .range(["#4BA3C3", "#E07A5F", "#81B29A", "#F2CC8F"]);

  const container = host.node();
  // const width = container.clientWidth || 600;
  const width = 400;
  const height = 200;
  const margin = { top: 8, right: 98, bottom: 32, left: 54 };
  const innerWidth = width - margin.left - margin.right;
  const innerHeight = height - margin.top - margin.bottom;

  const svg = host.append("svg")
    .attr("width", width)
    .attr("height", height);

  const g = svg.append("g")
    .attr("transform", `translate(${margin.left},${margin.top})`);

  const concepts = ["A", "B", "C"];

  // X scales: concept groups then layer bars inside each group
  const x0 = d3.scaleBand()
    .domain(concepts)
    .range([0, innerWidth])
    .paddingInner(0.25);

  const x1 = d3.scaleBand()
    .domain(TCAV_LAYERS)
    .range([0, x0.bandwidth()])
    .padding(0.12);

  // Y: TCAV value (0~1)
  const y = d3.scaleLinear()
    .domain([0, 1])
    .nice()
    .range([innerHeight, 0]);

  // Group data by concept, fill missing layers with 0
  const grouped = concepts.map(concept => ({
    concept,
    layers: TCAV_LAYERS.map(layerId => {
      const rec = dataArray.find(
        r => r.concept === concept && +r.layer === layerId
      );
      const v = rec && rec.value != null ? +rec.value : 0;
      const nPos = rec && rec.n_pos != null ? +rec.n_pos : 0;
      const nTot = rec && rec.n_total != null ? +rec.n_total : 0;
      return { concept, layer: layerId, value: v, n_pos: nPos, n_total: nTot };
    })
  }));

  // Axes
  g.append("g")
    .attr("class", "axis axis-x")
    .attr("transform", `translate(0,${innerHeight})`)
    .call(d3.axisBottom(x0));

  g.append("g")
    .attr("class", "axis axis-y")
    .call(d3.axisLeft(y).ticks(5).tickFormat(d3.format(".2f")));

  // X axis label
  g.append("text")
    .attr("class", "axis-label")
    .attr("x", innerWidth / 2)
    .attr("y", innerHeight + 32)   // adjust if you want closer/further
    .attr("text-anchor", "middle")
    .style("fill", "#374151")
    .style("font-size", "13px")
    .style("font-weight", "600")
    .text("Concept");

  // Y-axis label
  g.append("text")
    .attr("class", "axis-label")
    .attr("transform", "rotate(-90)")
    .attr("x", -innerHeight / 2)
    .attr("y", -margin.left + 12)
    .attr("text-anchor", "middle")
    .attr("fill", "#374151")
    .style("font-size", "13px")
    .style("font-weight", "600")
    .text("Relative TRCAV value");

  // Draw grouped bars
  const groups = g.selectAll(".tcav-group")
    .data(grouped)
    .enter().append("g")
      .attr("class", "tcav-group")
      .attr("transform", d => `translate(${x0(d.concept)},0)`);

  groups.selectAll("rect")
    .data(d => d.layers)
    .enter().append("rect")
      .attr("x", d => x1(d.layer))
      .attr("y", d => y(d.value))
      .attr("width", x1.bandwidth())
      .attr("height", d => innerHeight - y(d.value))
      .attr("fill", d => layerColors(d.layer))

  // Legend on the right
  const legend = svg.append("g")
    .attr("class", "tcav-legend")
    .attr("transform", `translate(${width - margin.right + 24},${margin.top})`);

  const legendRow = legend.selectAll("g")
    .data(TCAV_LAYERS)
    .enter().append("g")
      .attr("transform", (d, i) => `translate(0,${i * 18})`);

  legendRow.append("rect")
    .attr("width", 12)
    .attr("height", 12)
    .attr("rx", 2)
    .attr("ry", 2)
    .attr("fill", d => layerColors(d));

  legendRow.append("text")
    .attr("x", 18)
    .attr("y", 10)
    .attr("fill", "#374151")
    .attr("font-size", 11)
    .text(d => `Layer ${d}`);
}

function drawTcavHeatmap(perVarRuns, variables) {
  const host = d3.select("#tcav-heatmap");
  if (host.empty()) return;

  const dataArray = Array.isArray(perVarRuns) ? perVarRuns : [];
  host.selectAll("*").remove();

  if (!dataArray.length) {
    host.append("div")
      .attr("class", "muted small")
      .text("No per-variable TCAV results.");
    return;
  }

  const concepts = ["A", "B", "C"];           // columns
  const vars = Array.isArray(variables) && variables.length
    ? variables                               // e.g. ["q","t","u","v"]
    : ["q", "t", "u", "v"];                   // rows
  const layers = [1, 2, 3, 4];                // layer 1–4

  // valueBy[concept][var][layer] = value
  const valueBy = {};
  concepts.forEach(c => {
    valueBy[c] = {};
    vars.forEach(v => {
      valueBy[c][v] = {};
      layers.forEach(l => { valueBy[c][v][l] = null; });
    });
  });

  dataArray.forEach(d => {
    const c = d.concept;
    const v = d.var;
    const l = +d.layer;
    if (valueBy[c] && valueBy[c][v] && valueBy[c][v].hasOwnProperty(l)) {
      valueBy[c][v][l] = d.value != null ? +d.value : null;
    }
  });

  // Collect numeric values for color scale
  const allVals = [];
  concepts.forEach(c =>
    vars.forEach(v =>
      layers.forEach(l => {
        const val = valueBy[c][v][l];
        if (val != null && !Number.isNaN(val)) allVals.push(val);
      })
    )
  );

  if (!allVals.length) {
    host.append("div")
      .attr("class", "muted small")
      .text("Per-variable TCAV values are empty.");
    return;
  }

  const vMin = d3.min(allVals);
  const vMax = d3.max(allVals);

  // const color = d3.scaleLinear()
  //   .domain([vMin, (vMin + vMax) / 2, vMax])   // 3 stops for contrast
  //   .range(["#f7fbff", "#6baed6", "#08306b"]);

  const color = d3.scaleSequential(d3.interpolateYlOrBr)
       .domain([0, 1]);

  const width = 420;
  const height = 180;
  const margin = { top: 10, right: 10, bottom: 30, left: 20 };
  const innerW = width - margin.left - margin.right;
  const innerH = height - margin.top - margin.bottom;

  const colW = innerW / concepts.length;      // each concept column width
  const rowH = innerH / vars.length;          // each variable row height
  const miniW = colW / layers.length;         // mini-cell width (per layer)

  const svg = host.append("svg")
    .attr("width", width)
    .attr("height", height);

  const g = svg.append("g")
    .attr("transform", `translate(${margin.left},${margin.top})`);

  const conceptG = svg.append("g")
    .attr("transform", `translate(${margin.left},${margin.top + innerH + 16})`);

  concepts.forEach((c, j) => {
    conceptG.append("text")
      .attr("x", (j + 0.5) * colW)
      .attr("y", 0)
      .attr("text-anchor", "middle")
      .attr("font-size", 12)
      .attr("font-weight", "600")
      .text(`Concept ${c}`);
  });

  // ----- variable labels on left -----
  const varG = svg.append("g")
    .attr("transform", `translate(${margin.left - 8},${margin.top})`);

  vars.forEach((v, i) => {
    varG.append("text")
      .attr("x", -4)
      .attr("y", (i + 0.5) * rowH)
      .attr("text-anchor", "end")
      .attr("dominant-baseline", "middle")
      .attr("font-size", 12)
      .text(v);
  });

  // ----- tooltip  -----
  let tip = host.select(".tcav-tooltip");
  if (tip.empty()) {
    tip = host.append("div")
      .attr("class", "tcav-tooltip")
      .style("opacity", 0);
  }

  // Build cell objects: one per (concept,var,layer)
  const cells = [];
  concepts.forEach((c, j) => {
    vars.forEach((v, i) => {
      layers.forEach((l, k) => {
        const val = valueBy[c][v][l];
        cells.push({
          concept: c,
          var: v,
          layer: l,
          value: val,
          colIndex: j,
          rowIndex: i,
          layerIndex: k,
        });
      });
    });
  });

  g.selectAll("rect.tcav-cell")
    .data(cells)
    .enter()
    .append("rect")
      .attr("class", "tcav-cell")
      .attr("x", d => d.colIndex * colW + d.layerIndex * miniW + 1)
      .attr("y", d => d.rowIndex * rowH + 1)
      .attr("width", miniW - 2)
      .attr("height", rowH - 2)
      .attr("rx", 2)
      .attr("ry", 2)
      .attr("stroke", "#eee")
      .attr("stroke-width", 0.7)
      .attr("fill", d => d.value == null ? "#f9f9f9" : color(d.value))
      .on("mouseover", function(d) {
        const ev = d3.event;
        const rect = host.node().getBoundingClientRect();

        tip
          .style("opacity", 1)
          .html(
            `Concept ${d.concept}<br>` +
            `Variable: ${d.var}<br>` +
            `Layer: L${d.layer}<br>` +
            `TRCAV: ${d.value != null ? d.value.toFixed(3) : "N/A"}`
          )
          .style("left", (ev.clientX - rect.left + 10) + "px")
          .style("top",  (ev.clientY - rect.top + 10) + "px");
      })
      .on("mousemove", function(d) {
        const ev = d3.event;
        const rect = host.node().getBoundingClientRect();

        tip
          .style("left", (ev.clientX - rect.left + 10) + "px")
          .style("top",  (ev.clientY - rect.top + 10) + "px");
      })
      .on("mouseout", function() {
        tip.style("opacity", 0);
      });
}

//   const concepts = ["A", "B", "C"];           // columns
//   const layerIds = [1, 2, 3, 4];             // dropdown choices
//   const varOrder = Array.isArray(variables) && variables.length
//     ? variables                                // from backend: ["q","t","u","v"]
//     : ["q", "t", "u", "v"];                    // rows (top-to-bottom)

//   // Build lookup: layer → var → concept → value
//   const lookup = {};
//   layerIds.forEach(l => { lookup[l] = {}; });
//   dataArray.forEach(d => {
//     const layer = +d.layer;
//     if (!lookup[layer]) lookup[layer] = {};
//     const vName = d.var;
//     if (!lookup[layer][vName]) lookup[layer][vName] = {};
//     lookup[layer][vName][d.concept] = d.value != null ? +d.value : 0;
//   });

//   const width = 220;
//   const height = 200;
//   const margin = { top: 8, right: 8, bottom: 28, left: 54 };
//   const innerWidth = width - margin.left - margin.right;
//   const innerHeight = height - margin.top - margin.bottom;

//   const layerSelect = d3.select("#tcav-layer-select");

//   function render(layer) {
//     host.selectAll("*").remove();

//     const svg = host.append("svg")
//       .attr("width", width)
//       .attr("height", height);

//     const g = svg.append("g")
//       .attr("transform", `translate(${margin.left},${margin.top})`);

//     const x = d3.scaleBand()
//       .domain(concepts)
//       .range([0, innerWidth])
//       .paddingInner(0.02);

//     const y = d3.scaleBand()
//       .domain(varOrder)
//       .range([0, innerHeight])
//       .paddingInner(0.02);

//     // Values are proportions in [0,1], so use that domain
//     const color = d3.scaleSequential(d3.interpolateYlOrBr)
//       .domain([0, 1]);

//     // Flatten to cell array
//     const cells = [];
//     varOrder.forEach(vName => {
//       concepts.forEach(c => {
//         const v = lookup[layer] &&
//                   lookup[layer][vName] &&
//                   lookup[layer][vName][c] != null
//           ? +lookup[layer][vName][c]
//           : 0;
//         cells.push({ concept: c, variable: vName, value: v });
//       });
//     });

//     // Cells
//     g.selectAll("rect.cell")
//       .data(cells)
//       .enter()
//       .append("rect")
//       .attr("class", "cell")
//       .attr("x", d => x(d.concept))
//       .attr("y", d => y(d.variable))
//       .attr("width", x.bandwidth())
//       .attr("height", y.bandwidth())
//       .attr("fill", d => color(d.value));

//     // Numbers in cells
//     g.selectAll("text.cell-value")
//       .data(cells)
//       .enter()
//       .append("text")
//       .attr("class", "cell-value")
//       .attr("x", d => x(d.concept) + x.bandwidth() / 2)
//       .attr("y", d => y(d.variable) + y.bandwidth() / 2)
//       .attr("text-anchor", "middle")
//       .attr("dominant-baseline", "middle")
//       .attr("font-size", "10px")
//       .attr("fill", "#222")
//       .text(d => d.value.toFixed(2));

//     // Axes
//     g.append("g")
//       .attr("class", "axis axis-x")
//       .attr("transform", `translate(0,${innerHeight})`)
//       .call(d3.axisBottom(x));

//     g.append("g")
//       .attr("class", "axis axis-y")
//       .call(d3.axisLeft(y));

//     // Axis labels
//     g.append("text")
//       .attr("class", "axis-label")
//       .attr("x", innerWidth / 2)
//       .attr("y", innerHeight + 26)
//       .attr("text-anchor", "middle")
//       .text("Concept");

//     g.append("text")
//       .attr("class", "axis-label")
//       .attr("transform", "rotate(-90)")
//       .attr("x", -innerHeight / 2 + 5)
//       // .attr("y", -40)
//       .attr("y", -margin.left + 12) 
//       .attr("text-anchor", "middle")
//       .text("Input variable");
//   }

//   // Initialize dropdown → render
//   if (!layerSelect.empty()) {
//     // Make sure options are 1–4 (in case HTML changes later)
//     const haveOptions = !layerSelect.selectAll("option").empty();
//     if (!haveOptions) {
//       layerSelect.selectAll("option")
//         .data(layerIds)
//         .enter()
//         .append("option")
//         .attr("value", d => d)
//         .text(d => `Layer ${d}`);
//     }

//     const initialLayer = +layerSelect.property("value") || 1;
//     render(initialLayer);

//     layerSelect.on("change.tcav-heatmap", function () {
//       const layer = +this.value;
//       render(layer);
//     });
//   } else {
//     // Fallback: if somehow the select is missing, render layer 1
//     render(1);
//   }
// }

// function drawPcaScatterplot(pcaMaybe) {
//   const host = d3.select("#pca-scatter");
//   if (host.empty()) return;
//   host.selectAll("*").remove();

//   // 1) Decide the layer via the external dropdown (fallback to "2")
//   const layerSelect = d3.select("#segemb-layer-select");
//   const layerKey = layerSelect.empty() ? "2" : String(+layerSelect.property("value"));

//   // 2) Get the PCA payload for that layer (accept map or single object, else use global)
//   const pcaByLayer =
//     (pcaMaybe && (pcaMaybe.layers || pcaMaybe)) || (window._pcaByLayer || {});
//   const pca =
//     pcaByLayer[layerKey] || pcaByLayer["2"] || pcaByLayer[Object.keys(pcaByLayer)[0] || ""];
    
//   if (!pca || !Array.isArray(pca.points) || !pca.points.length) {
//     host.append("div").attr("class", "muted small").text("No PCA data.");
//     return;
//   }

//   console.log(`[PCA] Layer ${layerKey}: plotting ${pca.points.length} points`);

//   if (!window._locIouSlider) {
//     const sliderRoot = document.getElementById("loc-iou-slider");
//     if (sliderRoot) {
//       console.log("[PCA/IoU] Creating DualSlider for IoU filter");
//       window._locIouSlider = new DualSlider("#loc-iou-slider", {
//         min: 0,
//         max: 1,
//         step: 0.01,
//         values: [0, 1],
//         fillColor: "#f58c0bff", // maple-ish
//         format: v => v.toFixed(2),
//         onChange: (lo, hi) => {
//           console.log("[PCA/IoU] Slider changed:", lo, hi);
//           window._iouRange = [lo, hi];
//           // re-render PCA with current global state
//           drawPcaScatterplot();
//         },
//       });
//       // initialize global range
//       window._iouRange = [0, 1];
//     } else if (!sliderHost) {
//       console.warn("[PCA/IoU] No #loc-iou-slider element found in DOM");
//     }
//   }

//   // 3) (Optional) self-wire the dropdown the first time we render
//   if (!window._segembWired && !layerSelect.empty()) {
//     window._segembWired = true;
//     layerSelect.on("change.pca", () => drawPcaScatterplot());
//   }

//   const colorOf = c => ({ A: "orange", B: "blue", C: "purple", non: "grey", none: "grey" }[c] || "grey");
//   const legendWrap = host.append("div").attr("class", "pca-legend");
//   const row1 = legendWrap.append("div").attr("class", "pca-legend-row");
//   const row2 = legendWrap.append("div").attr("class", "pca-legend-row");

//   row1.selectAll("span.key")
//     .data([
//       {k:"A",   label:"Concept A"},
//       {k:"B",   label:"Concept B"},
//       {k:"C",   label:"Concept C"},
//     ])
//     .enter().append("span")
//       .attr("class","key")
//       .html(d => `<i class="sw" style="background:${colorOf(d.k)}"></i><span>${d.label}</span>`);

//   row2.selectAll("span.key")
//     .data([{k:"non", label:"Not in concept"}])
//     .enter().append("span")
//       .attr("class","key")
//       .html(d => `<i class="sw" style="background:${colorOf(d.k)}"></i><span>${d.label}</span>`)
      
//   // --- your existing drawing code, with the small template fixes ---
//   const hostNode = host.node();
//   const maxW = 420;                                   // upper bound (same look when space allows)
//   const width = Math.min(hostNode.clientWidth || maxW, maxW);
//   const height = Math.round(width * 2/3);

//   // const margin = { top: 10, right: 12, bottom: 28, left: 25 };
//   const margin = { top: 6, right: 6, bottom: 22, left: 20 };
//   const innerWidth = width - margin.left - margin.right;
//   const innerHeight = height - margin.top - margin.bottom;

//   const svg = host.append("svg").attr("width", width).attr("height", height);
//   const g = svg.append("g").attr("transform", `translate(${margin.left + 6},${margin.top})`);

//   // symmetric domains so origin stays visible
//   const xs = pca.points.map(d => +d.pc1).concat([0]);
//   const ys = pca.points.map(d => +d.pc2).concat([0]);
//   const xMax = Math.max(Math.abs(d3.min(xs)), Math.abs(d3.max(xs))) || 1;
//   const yMax = Math.max(Math.abs(d3.min(ys)), Math.abs(d3.max(ys))) || 1;

//   const x = d3.scaleLinear().domain([-xMax, xMax]).nice().range([0, innerWidth]);
//   const y = d3.scaleLinear().domain([-yMax, yMax]).nice().range([innerHeight, 0]);

//   const allPoints = pca.points;
//   let pointsToPlot = allPoints;

//   const iouRange = window._iouRange || [0, 1];
//   const anchorKey = window._anchorSegmentSid;
//   const allBySid = window._allSegmentsBySid || {};

//   if (anchorKey && allBySid[anchorKey]) {
//     pointsToPlot = allPoints.filter(d => {
//       const key = `${d.inst}:${d.seg}`;
//       const seg = allBySid[key];
//       const v = seg && typeof seg.loc_iou === "number" ? seg.loc_iou : null;
//       if (v == null) return false;
//       return v >= iouRange[0] && v <= iouRange[1];
//     });
//   }

//   // a maple-ish color scale for rings
//   const iouColor = d3.scaleLinear()
//     .domain([0, 1])
//     .range(["#fee8c8", "#d94801"]); // light maple → dark maple

//   const range = window._iouRange || [0, 1];
//   console.log("[PCA/IoU] drawPcaScatterplot: points=", pca.points.length,
//               "iouRange=", range);

//   // axes (no axis titles)
//   g.append("g").attr("transform", `translate(0,${innerHeight})`).call(d3.axisBottom(x).ticks(5));
//   g.append("g").call(d3.axisLeft(y).ticks(5));

//   // points
//   // g.selectAll("circle.p")
//   //   .data(pca.points)
//   //   .enter().append("circle")
//   //     .attr("class", "p")
//   //     .attr("cx", d => x(+d.pc1))
//   //     .attr("cy", d => y(+d.pc2))
//   //     .attr("r", 3)
//   //     .attr("fill", d => colorOf(d.concept))
//   //     .attr("opacity", 0.8);

//   const ptsSel = g.selectAll("circle.p")
//     .data(pointsToPlot, d => `${d.inst}:${d.seg}`);

//   ptsSel.exit().remove();

//   const ptsEnter = ptsSel.enter().append("circle")
//     .attr("class", "p")
//     .attr("r", 3)
//     .attr("opacity", 0.85);

//   // UPDATE + ENTER
//   ptsEnter.merge(ptsSel)
//     .attr("cx", d => x(+d.pc1))
//     .attr("cy", d => y(+d.pc2))
//     .attr("fill", d => colorOf(d.concept))
//     .attr("stroke-width", d => {
//       const key = `${d.inst}:${d.seg}`;
//       const seg = allBySid[key];
//       return seg && typeof seg.loc_iou === "number" ? 1.6 : 0; // ring only if anchor set
//     })
//     .attr("stroke", d => {
//       const key = `${d.inst}:${d.seg}`;
//       const seg = allBySid[key];
//       if (!seg || typeof seg.loc_iou !== "number") return "none";
//       return iouColor(seg.loc_iou); // maple ring
//     })
//     .style("cursor", "pointer")  // for click anchor
//     .style("display", d => {
//       // hide points outside current IoU range
//       const key = `${d.inst}:${d.seg}`;
//       const seg = allBySid[key];
//       if (!seg) return "none";

//       const v = (typeof seg.loc_iou === "number") ? seg.loc_iou : 0;
//       const range = window._iouRange || [0, 1];
//       return (v < range[0] || v > range[1]) ? "none" : null;
//     })

//     .on("click", function(d) {
//       console.log("[PCA/IoU] anchor click on point:", d.inst, d.seg);
//       // set this segment as anchor
//       const inst = d.id_inst ?? d.inst;
//       const seg  = d.id_seg  ?? d.seg;
//       const key  = `${inst}:${seg}`;

//       const allBySid = window._allSegmentsBySid || {};
//       const anchorSeg = allBySid[key];
//       if (!anchorSeg) return;

//       window._anchorSegmentSid = key;

//       // compute IoU for all segments vs this anchor
//       const anchorFlat = flattenMaskto126(anchorSeg.mask);
//       Object.values(allBySid).forEach(s => {
//         const flat = flattenMaskto126(s.mask);
//         s.loc_iou = maskIoU(anchorFlat, flat);
//       });

//       console.log("[PCA/IoU] IoU stats: count>0=", countPos,
//             "minIou=", minIou, "maxIou=", maxIou,
//             "newRange=", window._iouRange);

//       // reset slider to [0,1] and trigger re-render
//       if (window._locIouSlider) {
//         window._locIouSlider.setRange(0, 1);
//         window._locIouSlider.setValues(0, 1, true); // will call onChange → redraw
//       } else {
//         drawPcaScatterplot();
//       }
//     });

//   // arrowheads (A/B/C)
//   const defs = svg.append("defs");
//   ["A", "B", "C"].forEach(k => {
//     defs.append("marker")
//       .attr("id", `arrow-${k}`)
//       .attr("viewBox", "0 -5 10 10")
//       .attr("refX", 6).attr("refY", 0)
//       .attr("markerWidth", 5).attr("markerHeight", 5)
//       .attr("orient", "auto")
//       .append("path").attr("d", "M0,-5L10,0L0,5").attr("fill", colorOf(k));
//   });

//   // scale arrows so they are visible and stay inside axes
//   const cavs = Array.isArray(pca.cavs) ? pca.cavs : [];
//   const cavNormMax = d3.max(cavs, c => Math.hypot(+c.dx || 0, +c.dy || 0)) || 1;
//   const span = Math.min(x.domain()[1] - x.domain()[0], y.domain()[1] - y.domain()[0]);
//   const arrowScale = 0.35 * span / cavNormMax;

//   cavs.forEach(c => {
//     const endX = (+c.dx || 0) * arrowScale;
//     const endY = (+c.dy || 0) * arrowScale;
//     g.append("line")
//       .attr("x1", x(0)).attr("y1", y(0))
//       .attr("x2", x(endX)).attr("y2", y(endY))
//       .attr("stroke", colorOf(c.concept))
//       .attr("stroke-width", 2)
//       .attr("marker-end", `url(#arrow-${c.concept})`);
//   });

//   (() => {
//     // Overlay exactly over the plotting area (inside 'g' so coords match points)
//     const overlay = g.append("rect")
//       .attr("class", "pca-lasso-overlay")
//       .attr("x", 0).attr("y", 0)
//       .attr("width", innerWidth)
//       .attr("height", innerHeight)
//       .style("fill", "none")
//       .style("pointer-events", "all")
//       .style("cursor", "crosshair");

//     // Draw lasso path INSIDE 'g' (same coordinate system as points) to avoid margin offset
//     const lassoLayer = g.append("g").attr("class", "lasso-layer");
//     const lineClosed = d3.line().curve(d3.curveLinearClosed);

//     let dragging = false;
//     let pts = [];   // points in inner-plot coords (relative to 'g')
//     let path = null;

//     function mouseXY() {
//       // D3 v5: use current event; get coordinates relative to overlay
//       const [sx, sy] = d3.mouse(overlay.node());
//       // clamp to plot bounds
//       const xClamped = Math.max(0, Math.min(innerWidth, sx));
//       const yClamped = Math.max(0, Math.min(innerHeight, sy));
//       return [xClamped, yClamped];
//     }

//     const toDataPoly  = poly => poly.map(([px, py]) => [ x.invert(px), y.invert(py) ]);
//     const pointInPoly = (p, poly) => d3.polygonContains(poly, p);

//     overlay.on("mousedown.pcaLasso", function () {
//       const ev = d3.event;
//       if (ev && ev.button !== 0) return; // left click only
//       ev.preventDefault();

//       dragging = true;
//       pts = [mouseXY()];
//       path = lassoLayer.append("path")
//         .attr("class", "lasso-path")
//         .attr("d", lineClosed(pts));

//       d3.select(window)
//         .on("mousemove.pcaLasso", mousemove)
//         .on("mouseup.pcaLasso", mouseup)
//         .on("blur.pcaLasso", mouseup);
//     });

//     function mousemove() {
//       if (!dragging) return;
//       const p = mouseXY();
//       const last = pts[pts.length - 1];
//       if (Math.hypot(p[0]-last[0], p[1]-last[1]) < 1.5) return; // thin vertices
//       pts.push(p);
//       path.attr("d", lineClosed(pts));
//     }

//     function mouseup() {
//       d3.select(window)
//         .on("mousemove.pcaLasso", null)
//         .on("mouseup.pcaLasso", null)
//         .on("blur.pcaLasso", null);

//       if (!dragging) return;
//       dragging = false;

//       if (!pts || pts.length < 3) { if (path) path.remove(); return; }

//       // Convert lasso polygon to DATA (PC) space
//       const polyData = toDataPoly(pts);

//       // Find lassoed PCA points
//       const chosenSegs = [];
//       for (const d of pca.points) {
//         if (pointInPoly([+d.pc1, +d.pc2], polyData)) {
//           const inst = d.id_inst ?? d.inst;
//           const seg  = d.id_seg  ?? d.seg;
//           const key  = `${inst}:${seg}`;

//           let hit = null;

//           // 1) prefer global PCA segments (all regions)
//           if (window._allSegmentsBySid && window._allSegmentsBySid[key]) {
//             hit = window._allSegmentsBySid[key];
//           } else {
//             // 2) fallback to whatever is in the current region, just in case
//             const pool = window._lastSegments || [];
//             hit = pool.find(s =>
//               (s.id_inst ?? s.inst) === inst &&
//               (s.id_seg  ?? s.seg)  === seg
//             );
//           }

//           if (hit) chosenSegs.push(hit);
//         }
//       }

//       if (chosenSegs.length) {
//         // Determine active concept (e.g., "A" | "B" | "C")
//         const active = getActiveConceptId && getActiveConceptId();
//         if (active === "A" || active === "B" || active === "C") {
//           // Build a skip set with segments already in ANY concept (A/B/C),
//           // so they cannot be added again (prevents dupes & cross-overlaps).
//           const skip = new Set();
//           ["A","B","C"].forEach(k => {
//             const bucket = (window.concepts && window.concepts[k]) || new Set();
//             // tolerate Set or Array
//             if (bucket instanceof Set) {
//               bucket.forEach(id => skip.add(id));
//             } else if (Array.isArray(bucket)) {
//               bucket.forEach(id => skip.add(id));
//             }
//           });

//           // Filter out segments already assigned to ANY concept (including the active one)
//           const toAdd = chosenSegs.filter(s => {
//             const id = `${s.id_inst ?? s.inst}:${s.id_seg ?? s.seg}`;
//             return !skip.has(id);
//           });

//           if (toAdd.length) addSegmentsToActiveConcept(toAdd);
//         }
//       }

//       if (path) { try { path.remove(); } catch (e) {} }
//     }
//   })();
// }

function drawPcaScatterplot(pcaMaybe) {
  const host = d3.select("#pca-scatter");
  if (host.empty()) return;
  host.selectAll("*").remove();

  // 1) Decide the layer via the dropdown (fallback to "2")
  const layerSelect = d3.select("#segemb-layer-select");
  const layerKey = layerSelect.empty() ? "2" : String(+layerSelect.property("value"));

  // 2) Get PCA payload for that layer
  const pcaByLayer =
    (pcaMaybe && (pcaMaybe.layers || pcaMaybe)) || (window._pcaByLayer || {});
  const pca =
    pcaByLayer[layerKey] || pcaByLayer["2"] || pcaByLayer[Object.keys(pcaByLayer)[0] || ""];

  if (!pca || !Array.isArray(pca.points) || !pca.points.length) {
    host.append("div").attr("class", "muted small").text("No PCA data.");
    return;
  }

  console.log(`[PCA] Layer ${layerKey}: plotting ${pca.points.length} points`);

  // --- IoU slider: create once ---
  const sliderRoot = document.getElementById("loc-iou-slider");
  if (sliderRoot && !window._locIouSlider) {
    console.log("[PCA/IoU] Creating DualSlider for IoU filter");
    window._locIouSlider = new DualSlider("#loc-iou-slider", {
      min: 0,
      max: 1,
      step: 0.01,
      values: [0, 1],
      fillColor: "#e47752ff", // maple-ish
      format: v => v.toFixed(2),
      onChange: (lo, hi) => {
        console.log("[PCA/IoU] Slider changed:", lo, hi);
        window._iouRange = [lo, hi];
        drawPcaScatterplot();    // re-render with new range
      },
    });
    window._iouRange = [0, 1];
  }

  // Self-wire the dropdown the first time we render
  if (!window._segembWired && !layerSelect.empty()) {
    window._segembWired = true;
    layerSelect.on("change.pca", () => drawPcaScatterplot());
  }

  const colorOf = c => ({ A: "orange", B: "blue", C: "purple", non: "grey", none: "grey" }[c] || "grey");

  // --- Legend above the plot ---
  const legendWrap = host.append("div").attr("class", "pca-legend");
  const row1 = legendWrap.append("div").attr("class", "pca-legend-row");
  const row2 = legendWrap.append("div").attr("class", "pca-legend-row");

  row1.selectAll("span.key")
    .data([
      {k:"A",   label:"Concept A"},
      {k:"B",   label:"Concept B"},
      {k:"C",   label:"Concept C"},
    ])
    .enter().append("span")
      .attr("class","key")
      .html(d => `<i class="sw" style="background:${colorOf(d.k)}"></i><span>${d.label}</span>`);

  row2.selectAll("span.key")
    .data([{k:"non", label:"Not in concept"}])
    .enter().append("span")
      .attr("class","key")
      .html(d => `<i class="sw" style="background:${colorOf(d.k)}"></i><span>${d.label}</span>`);

  // --- Layout ---
  const hostNode = host.node();
  const maxW = 420;
  const width  = Math.min(hostNode.clientWidth || maxW, maxW);
  const height = Math.round(width * 2/3);

  const margin = { top: 6, right: 6, bottom: 22, left: 20 };
  const innerWidth  = width  - margin.left - margin.right;
  const innerHeight = height - margin.top  - margin.bottom;

  const svg = host.append("svg").attr("width", width).attr("height", height);
  const g   = svg.append("g").attr("transform", `translate(${margin.left + 6},${margin.top})`);

  // Domains symmetric around 0
  const xs = pca.points.map(d => +d.pc1).concat([0]);
  const ys = pca.points.map(d => +d.pc2).concat([0]);
  const xMax = Math.max(Math.abs(d3.min(xs)), Math.abs(d3.max(xs))) || 1;
  const yMax = Math.max(Math.abs(d3.min(ys)), Math.abs(d3.max(ys))) || 1;

  const x = d3.scaleLinear().domain([-xMax, xMax]).nice().range([0, innerWidth]);
  const y = d3.scaleLinear().domain([-yMax, yMax]).nice().range([innerHeight, 0]);

  // --- Decide which points to plot based on IoU presence + range ---
    // --- Decide which points to plot based on IoU presence + range ---
  const allBySid  = window._allSegmentsBySid || {};
  const iouRange  = window._iouRange || [0, 1];
  const hasAnyIou = Object.values(allBySid).some(s => typeof s.loc_iou === "number");
  const hasSegMeta = Object.keys(allBySid).length > 0;

  let pointsToPlot = pca.points;

  // 只有真的有 IoU 資料時，才做 IoU 篩選
  if (hasAnyIou) {
    pointsToPlot = pca.points.filter(d => {
      const key = `${d.inst}:${d.seg}`;
      const seg = allBySid[key];
      const v = seg && typeof seg.loc_iou === "number" ? seg.loc_iou : null;
      return v != null && v >= iouRange[0] && v <= iouRange[1];
    });
  }

  console.log("[PCA/IoU] drawPcaScatterplot:",
              "layer=", layerKey,
              "total points=", pca.points.length,
              "hasSegMeta=", hasSegMeta,
              "hasAnyIou=", hasAnyIou,
              "iouRange=", iouRange,
              "pointsToPlot=", pointsToPlot.length);

  // Axes (no titles)
  g.append("g")
    .attr("transform", `translate(0,${innerHeight})`)
    .call(d3.axisBottom(x).ticks(5));
  g.append("g").call(d3.axisLeft(y).ticks(5));

  // Maple color scale for IoU rings
  const iouColor = d3.scaleLinear()
    .domain([0, 1])
    .range(["#fee8c8", "#9c3907ff"]);

  // --- Points ---
  const ptsSel = g.selectAll("circle.p")
    .data(pointsToPlot, d => `${d.inst}:${d.seg}`);

  ptsSel.exit().remove();

  const ptsEnter = ptsSel.enter()
    .append("circle")
      .attr("class", "p")
      .attr("r", 3)
      .attr("opacity", 0.85);

  ptsEnter.merge(ptsSel)
    .attr("cx", d => x(+d.pc1))
    .attr("cy", d => y(+d.pc2))
    .attr("fill", d => colorOf(d.concept))
    .attr("stroke-width", d => {
      const key = `${d.inst}:${d.seg}`;
      const seg = allBySid[key];
      const v = seg && typeof seg.loc_iou === "number" ? seg.loc_iou : null;
      return (v != null && v > 0) ? 1.8 : 0;
    })
    .attr("stroke", d => {
      const key = `${d.inst}:${d.seg}`;
      const seg = allBySid[key];
      const v = seg && typeof seg.loc_iou === "number" ? seg.loc_iou : null;
      if (v == null || v <= 0) return "none";
      return iouColor(v);
    })
    .style("cursor", "pointer")
    .style("display", d => {
      // 關鍵修正：
      // 沒有 metadata / 沒有 IoU 時，不要把點藏掉
      if (!hasAnyIou) return null;

      const key = `${d.inst}:${d.seg}`;
      const seg = allBySid[key];

      // 沒有這個 seg 的 metadata，也先顯示
      if (!seg || typeof seg.loc_iou !== "number") return null;

      const v = seg.loc_iou;
      return (v < iouRange[0] || v > iouRange[1]) ? "none" : null;
    })
    .on("click", function(d) {
      const key = `${d.inst}:${d.seg}`;
      const seg = allBySid[key];

      // 沒有 metadata 時，先不要做 anchor，但點仍然可見
      if (!seg || !seg.mask) {
        console.warn("[PCA/IoU] point visible but no metadata for anchor:", key);
        return;
      }

      console.log("[PCA/IoU] direct point click:", d.inst, d.seg);
      handleAnchorClick(d);
    });

  // --- Arrowheads (A/B/C CAV directions) ---
  const defs = svg.append("defs");
  ["A", "B", "C"].forEach(k => {
    defs.append("marker")
      .attr("id", `arrow-${k}`)
      .attr("viewBox", "0 -5 10 10")
      .attr("refX", 6).attr("refY", 0)
      .attr("markerWidth", 5).attr("markerHeight", 5)
      .attr("orient", "auto")
      .append("path")
      .attr("d", "M0,-5L10,0L0,5")
      .attr("fill", colorOf(k));
  });

  const cavs = Array.isArray(pca.cavs) ? pca.cavs : [];
  const cavNormMax = d3.max(cavs, c => Math.hypot(+c.dx || 0, +c.dy || 0)) || 1;
  const span = Math.min(x.domain()[1] - x.domain()[0], y.domain()[1] - y.domain()[0]);
  const arrowScale = 0.35 * span / cavNormMax;

  cavs.forEach(c => {
    const endX = (+c.dx || 0) * arrowScale;
    const endY = (+c.dy || 0) * arrowScale;
    g.append("line")
      .attr("x1", x(0)).attr("y1", y(0))
      .attr("x2", x(endX)).attr("y2", y(endY))
      .attr("stroke", colorOf(c.concept))
      .attr("stroke-width", 2)
      .attr("marker-end", `url(#arrow-${c.concept})`);
  });

  // --- helper: compute IoU vs anchor + update slider ---
  function handleAnchorClick(anchorPoint) {
    const key = `${anchorPoint.inst}:${anchorPoint.seg}`;
    const allSegs = window._allSegmentsBySid || {};
    const anchorSeg = allSegs[key];

    if (!anchorSeg || !anchorSeg.mask) {
      console.warn("[PCA/IoU] No anchor mask found for", key, anchorSeg);
      return;
    }

    console.log("[PCA/IoU] Using anchor segment", key, "to compute IoU");

    const anchorFlat = flattenMaskto126(anchorSeg.mask);

    let minIou = 1;
    let maxIou = 0;
    let countPos = 0;

    for (const sid in allSegs) {
      const seg = allSegs[sid];
      if (!seg || !seg.mask) {
        seg.loc_iou = undefined;
        continue;
      }
      const flat = flattenMaskto126(seg.mask);
      const v = maskIoU(anchorFlat, flat);
      seg.loc_iou = v;
      if (v > 0) countPos++;
      if (v < minIou) minIou = v;
      if (v > maxIou) maxIou = v;
    }

    if (!isFinite(minIou) || !isFinite(maxIou) || maxIou <= 0) {
      console.warn("[PCA/IoU] IoU all zero/invalid. minIou=", minIou, "maxIou=", maxIou);
      window._iouRange = [0, 1];
    } else {
      minIou = Math.max(0, minIou);
      maxIou = Math.min(1, maxIou);
      window._iouRange = [minIou, maxIou];
    }

    console.log("[PCA/IoU] IoU stats:",
                "count>0=", countPos,
                "minIou=", minIou,
                "maxIou=", maxIou,
                "newRange=", window._iouRange);

    // update slider without triggering infinite recursion
    if (window._locIouSlider) {
      const [lo, hi] = window._iouRange;
      const sliderMax = (maxIou > 0 ? maxIou : 1);
      console.log("[PCA/IoU] Updating slider range to [0,", sliderMax, "] and values", lo, hi);
      window._locIouSlider.setRange(0, sliderMax);
      window._locIouSlider.setValues(lo, hi, false); // don't call onChange again
    }

    // redraw with new loc_iou + range
    drawPcaScatterplot();
  }

  // --- Lasso overlay (big lasso = concept selection, tiny lasso = anchor click) ---
  (() => {
    const overlay = g.append("rect")
      .attr("class", "pca-lasso-overlay")
      .attr("x", 0).attr("y", 0)
      .attr("width", innerWidth)
      .attr("height", innerHeight)
      .style("fill", "none")
      .style("pointer-events", "all")
      .style("cursor", "crosshair");
    
    overlay.lower();

    const lassoLayer = g.append("g").attr("class", "lasso-layer");
    const lineClosed = d3.line().curve(d3.curveLinearClosed);

    let dragging = false;
    let pts = [];
    let path = null;

    function mouseXY() {
      const [sx, sy] = d3.mouse(overlay.node());
      const xClamped = Math.max(0, Math.min(innerWidth,  sx));
      const yClamped = Math.max(0, Math.min(innerHeight, sy));
      return [xClamped, yClamped];
    }

    const toDataPoly  = poly => poly.map(([px, py]) => [ x.invert(px), y.invert(py) ]);
    const pointInPoly = (p, poly) => d3.polygonContains(poly, p);

    overlay.on("mousedown.pcaLasso", function () {
      const ev = d3.event;
      if (ev && ev.button !== 0) return; // left click only
      ev.preventDefault();

      dragging = true;
      pts = [mouseXY()];
      path = lassoLayer.append("path")
        .attr("class", "lasso-path")
        .attr("d", lineClosed(pts));

      d3.select(window)
        .on("mousemove.pcaLasso", mousemove)
        .on("mouseup.pcaLasso", mouseup)
        .on("blur.pcaLasso", mouseup);
    });

    function mousemove() {
      if (!dragging) return;
      const p = mouseXY();
      const last = pts[pts.length - 1];
      if (Math.hypot(p[0]-last[0], p[1]-last[1]) < 1.5) return;
      pts.push(p);
      path.attr("d", lineClosed(pts));
    }

    function mouseup() {
      d3.select(window)
        .on("mousemove.pcaLasso", null)
        .on("mouseup.pcaLasso", null)
        .on("blur.pcaLasso", null);

      if (!dragging) return;
      dragging = false;

      if (!pts || pts.length < 2) {
        if (path) path.remove();
        return;
      }

      // bounding box of lasso (to detect tiny click-ish lassos)
      let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
      pts.forEach(p => {
        if (p[0] < minX) minX = p[0];
        if (p[0] > maxX) maxX = p[0];
        if (p[1] < minY) minY = p[1];
        if (p[1] > maxY) maxY = p[1];
      });
      const wBox = maxX - minX;
      const hBox = maxY - minY;

      // --- Tiny lasso → treat as "click anchor" on nearest point ---
      if (wBox < 5 && hBox < 5) {
        if (path) path.remove();

        const cx = (minX + maxX) / 2;
        const cy = (minY + maxY) / 2;

        let best = null;
        let bestDist2 = Infinity;
        for (const d of pca.points) {
          const px = x(+d.pc1);
          const py = y(+d.pc2);
          const dx = px - cx;
          const dy = py - cy;
          const dist2 = dx*dx + dy*dy;
          if (dist2 < bestDist2) {
            bestDist2 = dist2;
            best = d;
          }
        }

        if (best) {
          console.log("[PCA/IoU] tiny lasso → anchor nearest point", best.inst, best.seg);
          handleAnchorClick(best);
        } else {
          console.warn("[PCA/IoU] tiny lasso but no nearest point found");
        }
        return;
      }

      const polyData = toDataPoly(pts);
      const chosenSegs = [];
      for (const d of pointsToPlot) { 
          if (pointInPoly([+d.pc1, +d.pc2], polyData)) {
              const inst = d.id_inst ?? d.inst;
              const seg  = d.id_seg  ?? d.seg;
              const key  = `${inst}:${seg}`;

              let hit = null;
              if (window._allSegmentsBySid && window._allSegmentsBySid[key]) {
                  hit = window._allSegmentsBySid[key];
              } else {
                  const pool = window._lastSegments || [];
                  hit = pool.find(s =>
                      (s.id_inst ?? s.inst) === inst &&
                      (s.id_seg  ?? s.seg)  === seg
                  );
              }

              if (hit) chosenSegs.push(hit);
          }
      }

      if (chosenSegs.length) {
        const active = getActiveConceptId && getActiveConceptId();
        if (active === "A" || active === "B" || active === "C") {
          const skip = new Set();
          ["A","B","C"].forEach(k => {
            const bucket = (window.concepts && window.concepts[k]) || new Set();
            if (bucket instanceof Set) {
              bucket.forEach(id => skip.add(id));
            } else if (Array.isArray(bucket)) {
              bucket.forEach(id => skip.add(id));
            }
          });

          const toAdd = chosenSegs.filter(s => {
            const id = `${s.id_inst ?? s.inst}:${s.id_seg ?? s.seg}`;
            return !skip.has(id);
          });

          if (toAdd.length) addSegmentsToActiveConcept(toAdd);
        }
      }

      if (path) { try { path.remove(); } catch (e) {} }
    }
  })();
}

function resetTimingTable() {
  const table = document.getElementById("timing-table");
  if (!table) return;

  const tbody = table.querySelector("tbody");
  if (!tbody) return;

  tbody.innerHTML = `
    <tr><td>TOTAL</td><td>-</td></tr>
    <tr><td>cav</td><td>-</td></tr>
    <tr><td>gradient</td><td>-</td></tr>
    <tr><td>others</td><td>-</td></tr>
  `;
}

function renderTimingTable(timing) {
  const table = document.getElementById("timing-table");
  if (!table) return;

  const tbody = table.querySelector("tbody");
  if (!tbody) return;

  const total = Number(timing?.compute_tcav_total_sec || 0);
  const cav = Number(timing?.cav_fit_total_sec || 0);
  const gradient = Number(timing?.grad_build_total_sec || 0);
  const others = Math.max(0, total - cav - gradient);

  const rows = [
    ["TOTAL", total],
    ["cav", cav],
    ["gradient", gradient],
    ["others", others],
  ];

  tbody.innerHTML = rows.map(([name, value]) => `
    <tr>
      <td>${name}</td>
      <td>${value.toFixed(4)}</td>
    </tr>
  `).join("");
}


(function setupTabs(){
  const tabConcept = document.getElementById('tab-concept');
  const tabPred    = document.getElementById('tab-pred');
  const conceptSec = document.getElementById('concept-mode');
  const predSec    = document.getElementById('prediction-mode');

  if (!tabConcept || !tabPred || !conceptSec || !predSec) return;

  function activate(which){
    const conceptOn = (which === 'concept');

    // toggle active tab styles
    tabConcept.classList.toggle('active', conceptOn);
    tabPred.classList.toggle('active', !conceptOn);

    // purely show/hide — no redraws, no backend calls
    conceptSec.classList.toggle('hidden', !conceptOn);
    predSec.classList.toggle('hidden', conceptOn);
  }

  tabConcept.addEventListener('click', () => activate('concept'));
  tabPred.addEventListener('click',    () => activate('pred'));

  // default view
  activate('concept');
})();
