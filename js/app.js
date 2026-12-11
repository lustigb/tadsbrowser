// app.js — session web viewer (v2: MATLAB-browser layout with reticle + zoomie).
//
// Layout follows na_browseDecode_v10:
//   top:    info | video | ZOOMIE (linear posterior inside the reticle) | 2D decode of the reticle window
//   bottom: raster / LFP / full linear posterior / speed over a longer RANGE, with the RETICLE drawn on it
//   overview of the whole session at the very bottom.
// The reticle = center bin ± half bins (default ±50 = 505 ms, as in v10). It drives the zoomie AND the 2D panel.
//
// Time conventions (seconds from recording start, as in MATLAB):
//   track file sample j -> (1 + j*25) / 1250      eeg file sample j -> (j + 1) / 250
//   decode bin j        -> (1 + 100*j) / 20000    (na_binSpikes edge; counts spikes in [E_{j-1}, E_{j+3}))
// Orientation (as in v10): linear panels have Wheel at the BOTTOM, R-in at the top, position increasing upward;
// the 2D panel is the map grid transposed (trackY horizontal, trackX vertical, upward), so the arms point up.
import { BayesDecoder } from './decoder.js?v=20261211160646';
import { COLORMAPS, COLORMAP_ORDER } from './colormaps.js?v=20261211160646';
import { gunzip, decodeSpikeGaps, decodeSpikeGapPlanes } from './packing.js?v=20261211160646';
import { filtfiltTheta } from './theta.js?v=20261211160646';
import { makeRatFrames, RAT_FPS } from './ratsprite.js?v=20261211160646';

const $ = (id) => document.getElementById(id);
const params = new URLSearchParams(location.search);
const SESSION = params.get('session') || 'TinyTim_12_07';
// ?data=dist reads the packed, publishable copy (tools/pack.mjs); a deployed page sets DATA_ROOT to its own folder
// window.BUILD (set by publish_web.sh) is appended to every data URL so a browser never mixes cached files from two
// different publishes (GitHub Pages lets browsers cache for 10 min). Locally it is unset and URLs are unchanged.
const V = window.BUILD ? `?v=${window.BUILD}` : '';
const DATA = window.DATA_ROOT ? `${window.DATA_ROOT}${SESSION}/` : `../${params.get('data') === 'dist' ? 'dist' : 'data'}/${SESSION}/`;

const ARM_COLORS = { 1: '#4c6ef5', 2: '#2f9e44', 3: '#e8590c' };   // L, C, R
const ARM_NAMES = { 1: 'Left', 2: 'Center', 3: 'Right' };
const SPEEDS = [0.1, 0.25, 0.5, 1, 2, 4, 8];
const HALF_PRESETS = [10, 25, 50, 100, 200, 500, 1000];            // reticle half-width, bins
const CTX_PRESETS = [10, 30, 60, 150, 300, 600, 1800];                        // bottom range, s
const CTX_DEFAULT = 150;            // laps 66–69 fit, like v10's launch range
const CHUNK = 1000;           // decode-cache chunk, bins (5 s)
const CACHE_MAX = 64;
// v10 defaults
const MIN_ACTIVE = 4, PEAK_THRESH = 0.01, MASK_THRESH = 0.01, HIST_ALPHA = 0.6, INST_CLIM = 0.3;

const st = {
  t: 0, half: 50, step: 0.005, playing: false, speed: 1,
  ctxLen: CTX_DEFAULT, c0: 0,
  mapMode: 'all', histCmap: 'turbo', clim: 0.1,     // linear panels: fixed 0–0.1 (MATLAB fixedCLim)
  perMap: false,                  // C: each segment decoded on its own maps + normalized alone (MATLAB I key)
  wheelCtx: false,                // Shift+W: 3 context wheel maps (after L / C / R) instead of 1 wheel map
  bidir: false,                   // Shift+S: 3 bidirectional arm maps (in + out combined) instead of 6 directional
  noIntern: false,                                  // I: pyramidal cells only (interneurons out of decoding, MUA, raster)
  theta: false, thetaColor: 'ramp',                  // Y: theta cycles (MUA troughs, running only); Shift+Y: ramp / alt
  histMode: false, hideWheel: true, trail: false, lock: null,   // lock = {jA, jB} when L is on
  vidDot: false,                  // D: cyan decoded-peak dot on the behavior video (off by default); R (st.trail) = true position everywhere
  probOnVideo: false,             // zoom 2d drawn on the behavior video instead of the binned maze ('vid')
  refOnVideo: false,              // ref window drawn on the behavior video ('vid')
  showMarks: false,               // G: Brian's curated replay marks
  show: { info: true, video: true, max: true, zoom: true, dyn2d: true, prob: false, wheel: false, raster: true, mua: true, thmua: false, lfp: true, lin: true, speed: true, axis: true },
};

let M, D = {}, dec = {}, dec2d = null, laps = [], dpr = 1;
let FLD = null;                 // fields.json (optional): per unit x map field labels + metrics (stage 2a)
let MK = null, marks = [];      // marks.json (optional): Brian's curated replays + frozen scores
// linear-map layouts: std = [Wheel, 6 arm segments] (392); ctx3 = [Whl-aftL, Whl-aftC, Whl-aftR, 6 arm] (552),
// the launcher's allMaps9. ctx3 maps are fetched the first time Shift+W is pressed.
// bi1 / bi3 = 3 bidirectional arm maps (Shift+S; swv_exportBidirMaps) with 1 wheel / 3 context wheels.
const LAYOUTS = {};
let decodeParams = null, ctx3Loading = false;
const bidirLoading = {};
const wantKey = () => (st.bidir ? (st.wheelCtx ? 'bi3' : 'bi1') : (st.wheelCtx ? 'ctx3' : 'std'));
const lay = () => LAYOUTS[wantKey()] || (st.wheelCtx && LAYOUTS.ctx3 ? LAYOUTS.ctx3 : LAYOUTS.std);
const isBidir = (Ly) => Ly.key === 'bi1' || Ly.key === 'bi3';
const nWheelRings = (Ly) => (Ly.key === 'ctx3' || Ly.key === 'bi3' ? 3 : 1);
/** fetch a bidirectional layout's maps (bi1 or bi3) on first use */
async function loadBidir(key) {
  if (LAYOUTS[key] || bidirLoading[key] || !M.mapsBidir) return;
  bidirLoading[key] = true; $('status').textContent = 'loading bidirectional arm maps…';
  const B = M.mapsBidir, Lm = B[key], d = {};
  for (const set of B.sets) {
    const maps = await loadBin(`maps_${key}_${set}.f32`, Float32Array);
    d[set] = new BayesDecoder(maps, M.nUnits, Lm.nPos, D.spikes, M.unitOffsets, decodeParams);
  }
  LAYOUTS[key] = { key, nPos: Lm.nPos, segBounds: Lm.segBounds, segNames: Lm.segNames, dec: d };
  if (DS.key) applyDecodeSubset(true);
  bidirLoading[key] = false; $('status').textContent = statusText; redraw();
}
function ensureLayoutLoaded() {
  if (st.wheelCtx) loadCtx3();
  if (st.bidir) loadBidir(st.wheelCtx ? 'bi3' : 'bi1');
}
async function loadCtx3() {
  if (LAYOUTS.ctx3 || ctx3Loading || !M.mapsCtx3) return;
  ctx3Loading = true; $('status').textContent = 'loading context wheel maps…';
  const C = M.mapsCtx3, d = {};
  for (const set of C.sets) {
    const maps = await loadBin(`maps_ctx3_${set}.f32`, Float32Array);
    d[set === 'all' ? 'all' : set] = new BayesDecoder(maps, M.nUnits, C.nPos, D.spikes, M.unitOffsets, decodeParams);
  }
  LAYOUTS.ctx3 = { key: 'ctx3', nPos: C.nPos, segBounds: C.segBounds, segNames: C.segNames, dec: d };
  if (DS.key) applyDecodeSubset(true);                                 // same cell subset for the new decoders
  ctx3Loading = false; $('status').textContent = statusText; redraw();
}
/** position index (0-based) of track sample i in the current layout, or -1 (as the launcher's
 *  computeActualPositions9seg: on the wheel, the row of the PREVIOUS lap's arm) */
function truePosIndex(i) {
  const s = D.seg[i], b = D.bin[i], Ly = lay();
  if (s === 0 || !Number.isFinite(b)) return -1;
  if (Ly.key === 'std') return Ly.segBounds[s - 1] + b - 1;
  if (isBidir(Ly)) {                                   // arm segment s (2..7) -> its arm (in and out together)
    const nWs = nWheelRings(Ly);
    if (s > 1) return Ly.segBounds[nWs + Math.floor((s - 2) / 2)] + b - 1;
    if (nWs === 1) return b - 1;
  }
  if (s === 1) {
    const lap = lapAt(trackTime(i)).lap, prev = laps[lap - 2];
    return prev ? Ly.segBounds[prev.arm - 1] + b - 1 : -1;
  }
  return Ly.segBounds[s + 1] + b - 1;              // std arm segment s (2..7) -> ctx3 segment s+2 (1-based)
}
let eegScale = 1, speedMax = 1, bgMask2d = null, hist5 = null, muaMax = 1;
let hist5All = null, hist5Pyr = null;           // MUA histograms: all cells / pyramidal only (I key); theta uses all
const caches = { all: new Map(), cv: new Map() };
const layerCache = {};        // per-canvas cached background for the bottom strips
let dirty = true, lastFrameT = null, hashTimer = null, lastVideoFrame = -1;
let win2dCache = { key: '', res: null };

// ------------------------------------------------------------------ loading
// byte-counting fetch so the loading screen shows real progress on slow connections
const loadProg = { got: 0, total: 0 };
function showLoadProg() {
  const mb = (n) => (n / 1e6).toFixed(1);
  $('loading').textContent = loadProg.total ? `Loading session… ${mb(loadProg.got)} / ${mb(loadProg.total)} MB` : 'Loading session…';
}
async function fetchBytes(name) {
  const r = await fetch(DATA + name + V);
  if (!r.ok) throw new Error(`${name}: HTTP ${r.status}`);
  if (!r.body) return r.arrayBuffer();
  const reader = r.body.getReader(), parts = [];
  let n = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    parts.push(value); n += value.length; loadProg.got += value.length; showLoadProg();
  }
  const out = new Uint8Array(n);
  let o = 0; for (const p of parts) { out.set(p, o); o += p.length; }
  return out.buffer;
}
/** one data file -> typed array; packed sessions fetch <name>.gz (or spikes.vgz) and unpack losslessly */
async function loadBin(name, Type) {
  if (M.packed && name === 'spikes.u32') {
    const bytes = new Uint8Array(await gunzip(await fetchBytes(M.packed.spikes)));
    return (M.packed.spikesFormat === 'varint-planes' ? decodeSpikeGapPlanes : decodeSpikeGaps)(bytes, M.unitOffsets);
  }
  const file = M.packed?.files?.[name] ?? name;
  return new Type(await gunzip(await fetchBytes(file)));
}

async function load() {
  const r = await fetch(DATA + 'manifest.json' + V);
  if (!r.ok) throw new Error(`manifest.json: HTTP ${r.status} — is ./serve.sh running from sessionwebviewer/?`);
  M = await r.json();
  const want = [
    ['spikes', 'spikes.u32', Uint32Array], ['maps_all', 'maps_all.f32', Float32Array],
    ['tx', 'track_x.f32', Float32Array], ['ty', 'track_y.f32', Float32Array],
    ['speed', 'track_speed.f32', Float32Array], ['seg', 'lin_seg.u8', Uint8Array],
    ['bin', 'lin_bin.f32', Float32Array], ['eeg', 'eeg.i16', Int16Array],
  ];
  if (M.maps.sets.includes('cvA')) want.push(['maps_cvA', 'maps_cvA.f32', Float32Array], ['maps_cvB', 'maps_cvB.f32', Float32Array]);
  if (M.maps2d) want.push(['maps2d', 'maps2d_all.f32', Float32Array]);
  if (M.zones) want.push(['zone', M.zones.file, Uint8Array]);
  if (M.theta) want.push(['thTr', M.theta.file, Uint32Array]);
  if (M.theta?.runFile) want.push(['thRun', M.theta.runFile, Uint8Array]);
  if (M.warp) want.push(['tvx', 'track_vx.f32', Float32Array], ['tvy', 'track_vy.f32', Float32Array],
    ['gvx', 'grid2d_vx.f32', Float32Array], ['gvy', 'grid2d_vy.f32', Float32Array]);
  // total = packed sizes of the files loaded NOW (lazy ones, e.g. the context wheel maps, are excluded)
  if (M.packedSizes) {
    const packedName = (f) => (f === 'spikes.u32' ? M.packed.spikes : M.packed.files?.[f] ?? f);
    loadProg.total = want.reduce((a, [, f]) => a + (M.packedSizes[packedName(f)] || 0), 0);
  }
  await Promise.all(want.map(async ([k, f, T]) => { D[k] = await loadBin(f, T); }));
  try {                                                    // probe map: local config, or probes.json next to the deployed page
    const rp = await fetch((window.DATA_ROOT ? 'probes.json' : '../config/probes.json') + V);
    if (rp.ok) { const J = await rp.json(); PR.map = J[M.animal] || null; }
  } catch { PR.map = null; }
  if (PR.map) PR.opts = ['all', ...[...Object.keys(PR.map.probes), ...Object.keys(PR.map.groups || {})].filter((o) => probeUnits(o).size > 0)];   // probes / groups without cells are left out
  laps = M.laps;
  try {
    const rm = await fetch(DATA + 'marks.json' + V);
    if (rm.ok) { MK = await rm.json(); marks = [...MK.marks].sort((a, b) => a.startSec - b.startSec); }
  } catch { MK = null; }
  try {
    const rf = await fetch(DATA + 'fields.json' + V);
    if (rf.ok) FLD = await rf.json();
  } catch { FLD = null; }
  const p = { srateSpike: M.srateSpike, ...M.decodeDefaults };
  dec.all = new BayesDecoder(D.maps_all, M.nUnits, M.maps.nPos, D.spikes, M.unitOffsets, p);
  if (D.maps_cvA) {
    dec.cvA = new BayesDecoder(D.maps_cvA, M.nUnits, M.maps.nPos, D.spikes, M.unitOffsets, p);
    dec.cvB = new BayesDecoder(D.maps_cvB, M.nUnits, M.maps.nPos, D.spikes, M.unitOffsets, p);
  } else {
    $('mapSel').querySelector('option[value=cv]').disabled = true;
  }
  if (D.maps2d) dec2d = new BayesDecoder(D.maps2d, M.nUnits, M.maps2d.nPos, D.spikes, M.unitOffsets, p);
  LAYOUTS.std = { key: 'std', nPos: M.maps.nPos, segBounds: M.maps.segBounds, segNames: M.maps.segNames, dec: dec };
  decodeParams = p;
  precompute();
}

function precompute() {
  let ss = 0; for (let i = 0; i < D.eeg.length; i += 7) ss += D.eeg[i] * D.eeg[i];
  eegScale = 4 * Math.sqrt(ss / Math.ceil(D.eeg.length / 7));
  const sp = Array.from(D.speed.filter((_, i) => i % 13 === 0)).filter(Number.isFinite).sort((a, b) => a - b);
  speedMax = sp[Math.floor(sp.length * 0.99)] || 1;

  // MUA (v10 muaFull = sum over units of the 20/5 ms bin counts): histogram ALL spikes into the 5 ms
  // decode grid once; mua(j) = hist5[j-1] + hist5[j] + hist5[j+1] + hist5[j+2]  (same window as decoder.js)
  const nB = Math.ceil((M.durationSec * M.srateSpike) / 100) + 4;
  hist5 = new Uint16Array(nB);
  for (let i = 0; i < D.spikes.length; i++) {
    const k = Math.floor((D.spikes[i] - 1) / 100);
    if (k >= 0 && k < nB) hist5[k]++;
  }
  hist5All = hist5;
  setMuaMax();

  // 2D background = grid cells the rat ever visited (as v10's bgMask, from tracking > 0)
  if (M.maps2d) {
    const [nR, nC] = M.maps2d.dims;
    bgMask2d = new Uint8Array(nR * nC);
    for (let i = 0; i < D.tx.length; i++) {
      const cell = cellOf(D.tx[i], D.ty[i]);
      if (cell >= 0) bgMask2d[cell] = 1;
    }
  }
}

/** 0-based linear index into the 2D grid (MATLAB column-major [yBins x xBins]) or -1 */
function cellOf(x, y) {
  if (!(x > 0) || !(y > 0)) return -1;
  const { dims, cropOffset, divXY } = M.maps2d;
  const r = Math.floor(y / divXY) + 1 - cropOffset[0], c = Math.floor(x / divXY) + 1 - cropOffset[1];
  if (r < 1 || r > dims[0] || c < 1 || c > dims[1]) return -1;
  return (c - 1) * dims[0] + (r - 1);
}

function setMuaMax() {
  const ms = []; for (let j = 1; j < hist5.length - 3; j += 37) ms.push(muaAt(j));
  ms.sort((a, b) => a - b); muaMax = ms[Math.floor(ms.length * 0.999)] || 1;
}
/** MUA follows the cell filters (I key, probe subset): 5 ms histogram of the cells that pass both, cached per filter */
const hist5Cache = new Map();
function muaUnitOk(u) {
  if (st.noIntern && M.units[u].isIntern) return false;
  const pu = probeUnits(PR.sel); return !pu || pu.has(u);
}
function updateMua() {
  const key = `${st.noIntern ? 'pyr' : 'all'}|${PR.sel}`;
  if (key === 'all|all') hist5 = hist5All;
  else { if (!hist5Cache.has(key)) hist5Cache.set(key, buildHist5Pyr()); hist5 = hist5Cache.get(key); }
  setMuaMax();
}
/** 5 ms spike histogram of the cells passing the current cell filters (muaUnitOk) */
function buildHist5Pyr() {
  const h = new Uint16Array(hist5All.length);
  for (let u = 0; u < M.nUnits; u++) {
    if (!muaUnitOk(u)) continue;
    for (let i = M.unitOffsets[u]; i < M.unitOffsets[u + 1]; i++) { const k = Math.floor((D.spikes[i] - 1) / 100); if (k >= 0 && k < h.length) h[k]++; }
  }
  return h;
}
/** I key: pyramidal cells only <-> all cells, for decoding (every panel), the MUA trace and the raster rows */
function toggleInterneurons() {
  st.noIntern = !st.noIntern;
  updateMua();
  RS.scroll = 0; applyDecodeSubset(true);
  const nI = M.units.filter((u) => u.isIntern).length;
  flashStatus(st.noIntern ? `**PYRAMIDAL CELLS ONLY** (${M.nUnits - nI} of ${M.nUnits}; ${nI} interneurons out of decoding, MUA and raster) · I switches`
    : `**ALL CELLS** (${M.nUnits}, incl. ${nI} interneurons) · I switches`);
}
function muaAt(j) {
  let s = 0;
  for (let k = j - 1; k <= j + 2; k++) if (k >= 0 && k < hist5.length) s += hist5[k];
  return s;
}

// ------------------------------------------------------------------ time helpers
const trackIdx = (t) => Math.max(0, Math.min(D.tx.length - 1, Math.round((t * M.srateLfp - 1) / (M.srateLfp / M.trackHz))));
const trackTime = (j) => (1 + j * (M.srateLfp / M.trackHz)) / M.srateLfp;
const eegIdx = (t) => Math.round(t * M.eegHz) - 1;
const binOf = (t) => Math.max(0, Math.round((t * M.srateSpike - 1) / 100));     // nearest decode bin
const binT = (j) => dec.all.binTimeSec(j);
const clampT = (t) => Math.max(0, Math.min(M.durationSec, t));
function lapAt(t) {
  let a = 0, b = laps.length - 1;
  if (t < laps[0].startSec) return laps[0];
  while (a < b) { const m = (a + b + 1) >> 1; if (laps[m].startSec <= t) a = m; else b = m - 1; }
  return laps[a];
}
function reticle() {
  if (st.lock) {                                   // LOCK (v10 L): window frozen, st.t is a cursor inside it
    const jc = Math.max(st.lock.jA, Math.min(st.lock.jB, binOf(st.t)));
    return { jc, jA: st.lock.jA, jB: st.lock.jB };
  }
  const jc = binOf(st.t);
  return { jc, jA: Math.max(0, jc - st.half), jB: jc + st.half };      // inclusive
}
/** play / pause. Starting play while LOCKED always replays the locked window from its first bin
 *  (playback stops at the window's end), so N -> Space -> Space ... watches a replay again and again. */
function togglePlay() {
  if (!st.playing && st.lock) st.t = binT(st.lock.jA);
  st.playing = !st.playing;
}

function toggleLock() {
  if (st.lock) {                                   // exit: snap the reticle to the middle of the lock window
    st.t = binT(Math.round((st.lock.jA + st.lock.jB) / 2));
    unlock();
  } else {
    const { jA, jB } = reticle();
    st.lock = { jA, jB };
  }
}
// replay browsing (N / B / list) plays at 0.1x; leaving the lock restores the speed from before browsing
let speedBeforeReplays = null;
const REPLAY_SPEED = 0.1;
function unlock() {
  st.lock = null;
  if (speedBeforeReplays !== null) {
    st.speed = speedBeforeReplays; speedBeforeReplays = null;
    if (typeof syncControls === 'function') syncControls();
  }
}

// keep the reticle inside the bottom range; page the range when it leaves (forward: reticle lands at 10%)
function ensureRange(recenter = false) {
  const L = st.ctxLen;
  // jumps recenter; otherwise the range FOLLOWS the reticle at its own step once it nears an edge (as the MATLAB
  // browser's autoScrollZoom) instead of paging by most of the range
  if (recenter) st.c0 = st.t - L / 2;
  else if (st.t > st.c0 + 0.95 * L) st.c0 = st.t - 0.95 * L;
  else if (st.t < st.c0 + 0.05 * L) st.c0 = st.t - 0.05 * L;
  st.c0 = Math.max(0, Math.min(M.durationSec - L, st.c0));
}

// ------------------------------------------------------------------ cell-subset decoding (menu on the linear-decode strip)
// 'all' | 'only' (only the tagged cells) | 'without' (all but the tagged cells). Every decoder (linear, CV, context
// wheels, 2D) gets the same unit mask; exact = na_decodeBayes on just those cells (test/validate_decode.mjs linsub).
const DS = { mode: localStorage.getItem('swvp_decodeSubset') || 'all', key: '', valid: localStorage.getItem('swvp_validRule') || 'auto' };
// decode window (linear-decode p menu): window length in ms on the fixed 5 ms step grid; all decoders (linear + 2D)
const DW = { ms: +(localStorage.getItem('swvp_decWin') || 20) };
function allDecoders() {
  return [dec.all, dec.cvA, dec.cvB, dec2d].concat(...['ctx3', 'bi1', 'bi3'].map((k) => (LAYOUTS[k] ? Object.values(LAYOUTS[k].dec) : []))).filter(Boolean);
}
function setDecodeWindow(ms, announce = true) {
  DW.ms = ms; localStorage.setItem('swvp_decWin', String(ms));
  if (decodeParams) decodeParams.windowMs = ms;                    // decoders loaded later (Shift+W / Shift+S) use it too
  for (const d of allDecoders()) d.setBinning(ms, 5);
  for (const k of Object.keys(caches)) delete caches[k];
  cache2d.clear(); win2dCache = { key: '', res: null };
  for (const k of Object.keys(layerCache)) delete layerCache[k];
  if ($('decWin')) $('decWin').value = String(ms);
  if (announce) flashStatus(`decode window **${ms} ms** (step 5 ms; every decode panel) · − / = change it`);
  redraw();
}
// probe subsets (P key / probe menu): ../config/probes.json maps shanks to probes per animal (hemisphere groups uncertain)
const PR = { map: null, opts: [], sel: 'all' };
/** unit indices whose shank lies on the probes of option `name` (a probe like 'P2' or a group of probes) */
function probeUnits(name) {
  if (!PR.map || name === 'all') return null;
  const probes = PR.map.probes[name] ? [name] : (PR.map.groups?.[name] || []);
  const set = new Set();
  M.units.forEach((u, i) => { if (probes.some((pn) => u.shank >= PR.map.probes[pn][0] && u.shank <= PR.map.probes[pn][1])) set.add(i); });
  return set;
}
function setProbe(name, announce = true) {
  PR.sel = PR.opts.includes(name) ? name : 'all';
  if ($('probeSel')) $('probeSel').value = PR.sel;
  RS.scroll = 0; updateMua(); applyDecodeSubset(true);
  if (announce) {
    const u = probeUnits(PR.sel);
    flashStatus(PR.sel === 'all' ? '**ALL PROBES** · P cycles' : `decoding from **${PR.sel}** only (${u.size} of ${M.nUnits} cells; raster + MUA show them only) · P cycles`);
  }
}
/** minimum active cells for a VALID bin: v10 / paper rule 4 with all cells; 'auto' drops to 1 (any spike) when decoding
 *  from a subset, where 4 would blank almost every bin; or fixed 1..4 */

/** minimum active cells for a VALID bin: v10 / paper rule 4 with all cells; 'auto' drops to 1 (any spike) when decoding
 *  from a subset, where 4 would blank almost every bin; or fixed 1..4 */
const tagSubsetOn = () => !(DS.mode === 'all' || (DS.mode === 'without' && !RS.tags.size));
function minActive() { return DS.valid === 'auto' ? (tagSubsetOn() ? 1 : MIN_ACTIVE) : +DS.valid; }   // interneurons out alone keeps the default
function subsetMask() {
  let m = null;
  if (tagSubsetOn()) {                                                  // 'only' + no tags = 0 cells
    m = new Uint8Array(M.nUnits);
    if (DS.mode === 'only') for (const u of RS.tags) m[u] = 1;
    else { m.fill(1); for (const u of RS.tags) m[u] = 0; }
  }
  if (st.noIntern) {                                                    // I key: interneurons out
    if (!m) m = new Uint8Array(M.nUnits).fill(1);
    for (let u = 0; u < M.nUnits; u++) if (M.units[u].isIntern) m[u] = 0;
  }
  const pu = probeUnits(PR.sel);                                        // P key / probe menu: only this probe's cells
  if (pu) {
    if (!m) m = new Uint8Array(M.nUnits).fill(1);
    for (let u = 0; u < M.nUnits; u++) if (!pu.has(u)) m[u] = 0;
  }
  return m;
}
function applyDecodeSubset(force = false) {
  const mask = subsetMask(), key = mask ? Array.from(mask).join('') : '';
  if (key === DS.key && !force) return;
  DS.key = key;
  const decs = [dec.all, dec.cvA, dec.cvB, dec2d].concat(...['ctx3', 'bi1', 'bi3'].map((k) => (LAYOUTS[k] ? Object.values(LAYOUTS[k].dec) : [])));
  for (const d of decs) if (d) d.setUnitMask(mask);
  for (const k of Object.keys(caches)) delete caches[k];              // decoded chunks, all layouts / modes
  cache2d.clear(); win2dCache = { key: '', res: null };
  for (const k of Object.keys(layerCache)) delete layerCache[k];      // strip backgrounds drawn from them
  const sel = $('decodeSubset');
  if (sel) {
    const n = RS.tags.size;
    sel.options[1].text = `decode: only tagged (${n})`; sel.options[2].text = `decode: all but tagged (${M.nUnits - n})`;
    sel.classList.toggle('on', !!mask);
  }
  if (mask) flashStatus(`decoding from ${mask.reduce((a, b) => a + b, 0)} of ${M.nUnits} cells · valid bins: ≥ ${minActive()} active`);
  redraw();
}

// ------------------------------------------------------------------ decoding caches
function getChunk(mode, c) {
  const Ly = lay(), dd = Ly.dec;
  const key = `${Ly.key}|${mode}|${st.perMap ? 'seg' : 'joint'}`;
  const cache = caches[key] || (caches[key] = new Map());
  let ch = cache.get(c);
  if (ch) { cache.delete(c); cache.set(c, ch); return ch; }
  const j0 = c * CHUNK, nPos = Ly.nPos, sb = st.perMap ? Ly.segBounds : null;
  let joint, post, nActive;
  if (mode === 'all') {
    const o = dd.all.decodeWindow(j0, CHUNK, sb);
    joint = o.post; post = sb ? o.postSeg : o.post; nActive = o.nActive;
  } else {
    // 2-fold CV: folds are alternating blocks of 4 laps (manifest.maps.cvFold); a bin in a fold-A lap
    // is decoded with fold-B maps and vice versa. (Odd/even laps would split by arm in this task.)
    const a = dd.cvA.decodeWindow(j0, CHUNK, sb), b = dd.cvB.decodeWindow(j0, CHUNK, sb);
    joint = new Float32Array(CHUNK * nPos); post = sb ? new Float32Array(CHUNK * nPos) : joint; nActive = a.nActive;
    for (let j = 0; j < CHUNK; j++) {
      const src = M.maps.cvFold[lapAt(binT(j0 + j)).lap - 1] === 0 ? b : a, r0 = j * nPos, r1 = r0 + nPos;
      joint.set(src.post.subarray(r0, r1), r0);
      if (sb) post.set(src.postSeg.subarray(r0, r1), r0);
    }
  }
  // per-bin peak + v10 validity (nActive >= 4 & linear peak >= 0.01), always from the JOINT posterior
  const peakP = new Float32Array(CHUNK), peak = new Int32Array(CHUNK), valid = new Uint8Array(CHUNK);
  for (let j = 0; j < CHUNK; j++) {
    let bv = -1, bp = -1;
    for (let p = 0; p < nPos; p++) { const v = joint[j * nPos + p]; if (v > bv) { bv = v; bp = p; } }
    peakP[j] = bv; peak[j] = bp;
    valid[j] = nActive[j] >= minActive() && bv >= PEAK_THRESH ? 1 : 0;
  }
  ch = { post, joint, nActive, peakP, peak, valid };    // post = joint, or per-map when C is on; joint always
  cache.set(c, ch);
  while (cache.size > CACHE_MAX) cache.delete(cache.keys().next().value);
  return ch;
}

function binRow(j) {
  if (j < 0) return null;
  const c = Math.floor(j / CHUNK), k = j - c * CHUNK, ch = getChunk(st.mapMode, c), nPos = lay().nPos;
  return { post: ch.post.subarray(k * nPos, (k + 1) * nPos), joint: ch.joint.subarray(k * nPos, (k + 1) * nPos), nActive: ch.nActive[k],
    peak: ch.peak[k], peakP: ch.peakP[k], valid: ch.valid[k] === 1 };
}

// 2D decode in cached chunks of CHUNK2D bins, so moving the reticle re-uses most of the window instead of
// re-decoding all of it on every step (measured: scrubbing at 4x CPU spent ~36 ms/step here before)
const CHUNK2D = 200, CACHE2D_MAX = 12, cache2d = new Map();
function chunk2d(c) {
  let ch = cache2d.get(c);
  if (ch) { cache2d.delete(c); cache2d.set(c, ch); return ch; }
  ch = dec2d.decodeWindow(c * CHUNK2D, CHUNK2D);
  cache2d.set(c, ch);
  while (cache2d.size > CACHE2D_MAX) cache2d.delete(cache2d.keys().next().value);
  return ch;
}
function decode2dWindow(jA, n) {
  const key = `${jA}|${n}`;
  if (win2dCache.key === key) return win2dCache.res;
  const nPos = M.maps2d.nPos, post = new Float32Array(n * nPos), peak = new Int32Array(n), nActive = new Uint16Array(n);
  for (let k = 0; k < n; ) {                                     // copy whole runs of bins from each chunk
    const j = jA + k, c = Math.floor(j / CHUNK2D), o = j - c * CHUNK2D, run = Math.min(n - k, CHUNK2D - o), ch = chunk2d(c);
    post.set(ch.post.subarray(o * nPos, (o + run) * nPos), k * nPos);
    peak.set(ch.peak.subarray(o, o + run), k); nActive.set(ch.nActive.subarray(o, o + run), k);
    k += run;
  }
  win2dCache = { key, res: { post, peak, nActive } };
  return win2dCache.res;
}

// ------------------------------------------------------------------ drawing helpers
function fit(cv) {
  const r = cv.getBoundingClientRect();
  const w = Math.max(1, Math.round(r.width * dpr)), h = Math.max(1, Math.round(r.height * dpr));
  if (cv.width !== w || cv.height !== h) { cv.width = w; cv.height = h; return true; }
  return false;
}
const xCtx = (t, W) => ((t - st.c0) / st.ctxLen) * W;
const font = (px) => `${px * dpr}px -apple-system, BlinkMacSystemFont, sans-serif`;

/** draw a cached background layer, (re)building it when key changes */
function layered(cvId, key, build) {
  const cv = $(cvId); fit(cv);
  const W = cv.width, H = cv.height, fullKey = `${key}|${W}|${H}`;
  let L = layerCache[cvId];
  if (!L || L.key !== fullKey) {
    const off = new OffscreenCanvas(W, H);
    build(off.getContext('2d'), W, H);
    L = layerCache[cvId] = { key: fullKey, off };
  }
  const ctx = cv.getContext('2d');
  ctx.clearRect(0, 0, W, H);
  ctx.drawImage(L.off, 0, 0);
  return { ctx, W, H };
}

// ---- time ticks: "nice" step for the current range so labels sit ~90 px apart
const TICK_STEPS = [0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 15, 30, 60, 120, 300, 600, 900, 1800];
function tickStep(W) {
  const target = (st.ctxLen * 90 * dpr) / Math.max(1, W);
  return TICK_STEPS.find((x) => x >= target) || 3600;
}
function fmtTick(t, step) {
  const m = Math.floor(t / 60 + 1e-9), sec = t - 60 * m;
  const dec = step >= 1 ? 0 : step >= 0.1 ? 1 : step >= 0.01 ? 2 : 3;
  return `${m}:${sec.toFixed(dec).padStart(dec ? 3 + dec : 2, '0')}`;
}
function forEachTick(W, fn) {
  const step = tickStep(W);
  for (let t = Math.ceil(st.c0 / step - 1e-9) * step; t <= st.c0 + st.ctxLen + 1e-9; t += step) fn(t, xCtx(t, W), step);
}

const MARK_COL = { solid: '25,113,194', faint: '232,89,12' };
/** replay marks on a bottom strip: tinted band, solid edge lines, and bars along the top and bottom */
function drawMarks(ctx, W, H) {
  if (!st.showMarks || !marks.length) return;
  const t0 = st.c0, t1 = st.c0 + st.ctxLen;
  for (const m of marks) {
    if (m.endSec < t0 || m.startSec > t1) continue;
    const xa = xCtx(m.startSec, W), xb = Math.max(xa + 2 * dpr, xCtx(m.endSec, W)), c = MARK_COL[m.grade] || MARK_COL.solid;
    ctx.fillStyle = `rgba(${c},.28)`; ctx.fillRect(xa, 0, xb - xa, H);
    ctx.strokeStyle = `rgb(${c})`; ctx.lineWidth = 1.5 * dpr;
    ctx.strokeRect(xa, 0.75 * dpr, xb - xa, H - 1.5 * dpr);
    ctx.fillStyle = `rgb(${c})`; ctx.fillRect(xa, 0, xb - xa, 4 * dpr); ctx.fillRect(xa, H - 4 * dpr, xb - xa, 4 * dpr);
  }
}
const markAt = (t) => marks.findIndex((m) => t >= m.startSec - 1e-6 && t <= m.endSec + 1e-6);

// ------------------------------------------------------------------ theta mode (Y / Shift+Y)
// Cycles = MUA troughs (swv_exportTheta: na_browseDecode_v10 recipe, 6-10 Hz, whole session; checked identical to
// v10 over laps 66-69), only RUNNING cycles (>= 50% of the cycle in the browser maps' running samples).
// Colors: 'ramp' = phase 0 -> 1 trough to trough through the J colormap (v10 phase ramp); 'alt' = orange / blue by
// cycle parity (v10 alternating cycles; absolute parity, so colors don't flip as you move).
const TH_ALT = [[232, 118, 20], [32, 112, 222]];
/** index k of the running cycle holding bin j (troughs tr[k] <= j < tr[k+1]), or -1 */
function cycleAt(j) {
  const tr = D.thTr; if (!tr) return -1;
  let a = 0, b = tr.length;
  while (a < b) { const m = (a + b) >>> 1; if (tr[m] <= j) a = m + 1; else b = m; }
  const k = a - 1;
  if (k < 0 || k >= tr.length - 1 || (D.thRun && !D.thRun[k])) return -1;
  return k;
}
const thetaPhase = (j, k) => (j - D.thTr[k]) / (D.thTr[k + 1] - D.thTr[k]);
/** theta color [r,g,b] of bin j, or null (theta off, or not in a running cycle) */
function thetaRGB(j) {
  if (!st.theta) return null;
  const k = cycleAt(j); if (k < 0) return null;
  if (st.thetaColor === 'alt') return TH_ALT[k % 2];
  const lut = COLORMAPS[st.histCmap], i = Math.round(Math.min(1, thetaPhase(j, k)) * 255) * 3;
  return [lut[i], lut[i + 1], lut[i + 2]];
}
/** light bands, one per running theta cycle, across a bottom strip (skipped when cycles are < 3 px wide) */
function drawThetaBands(ctx, W, H) {
  if (!st.theta || !D.thTr) return;
  const tr = D.thTr, pxPerCycle = (0.12 / st.ctxLen) * W;
  if (pxPerCycle < 3 * dpr) return;
  const j0 = binOf(st.c0), j1 = binOf(st.c0 + st.ctxLen);
  let a = 0, b = tr.length; while (a < b) { const m = (a + b) >>> 1; if (tr[m] < j0) a = m + 1; else b = m; }
  for (let k = Math.max(0, a - 1); k < tr.length - 1 && tr[k] <= j1; k++) {
    if (D.thRun && !D.thRun[k]) continue;
    const xa = xCtx(binT(tr[k]), W), xb = xCtx(binT(tr[k + 1]), W);
    if (st.thetaColor === 'alt') { const c = TH_ALT[k % 2]; ctx.fillStyle = `rgba(${c[0]},${c[1]},${c[2]},.13)`; }
    else ctx.fillStyle = k % 2 ? 'rgba(0,0,0,.07)' : 'rgba(0,0,0,.02)';
    ctx.fillRect(xa, 0, xb - xa, H);
    ctx.fillStyle = 'rgba(0,0,0,.22)'; ctx.fillRect(xa, 0, Math.max(1, dpr * 0.6), H);   // trough line
  }
}
/** the 6-10 Hz filtered MUA that defines the cycles (= swv_exportTheta / v10; validate_theta.mjs vs MATLAB):
 *  computed once from the page's MUA on MATLAB's exact bin grid (M.theta.nBins; histc's last bin = last edge only) */
let thetaMuaCache = null;
function thetaMua() {
  if (thetaMuaCache || !M.theta?.nBins) return thetaMuaCache;
  const n = M.theta.nBins, h = new Float64Array(n + 3), last = 1 + 100 * (n - 1);
  for (let k = 0; k < n - 1 && k < hist5All.length; k++) h[k] = hist5All[k];   // theta: always all cells
  let c = 0; for (let i = 0; i < D.spikes.length; i++) if (D.spikes[i] === last) c++;
  h[n - 1] = c;
  const mua = new Float64Array(n);
  for (let j = 0; j < n; j++) mua[j] = (j > 0 ? h[j - 1] : 0) + h[j] + h[j + 1] + h[j + 2];
  const y = Float32Array.from(filtfiltTheta(mua));
  const a = []; for (let j = 0; j < n; j += 41) a.push(Math.abs(y[j]));
  a.sort((p, q) => p - q);
  return (thetaMuaCache = { y, scale: a[Math.floor(a.length * 0.995)] || 1 });
}
function drawThMua() {
  const T = thetaMua(); if (!T) return;
  const { ctx, W, H } = layered('thmuaCv', `${st.c0}|${st.ctxLen}`, (b, W, H) => {
    const jA = binOf(st.c0), jB = Math.min(T.y.length - 1, binOf(st.c0 + st.ctxLen)), n = Math.max(1, jB - jA);
    const y = (v) => H / 2 - Math.max(-1, Math.min(1, v / T.scale)) * (H / 2 - 3 * dpr);
    b.strokeStyle = 'rgba(0,0,0,.25)'; b.lineWidth = dpr; b.beginPath(); b.moveTo(0, H / 2); b.lineTo(W, H / 2); b.stroke();
    b.strokeStyle = '#2b8a3e'; b.lineJoin = 'round';
    if (n <= W * 1.5) {
      b.lineWidth = 1.5 * dpr; b.beginPath();
      for (let j = jA; j <= jB; j++) { const px = xCtx(binT(j), W), py = y(T.y[j]); if (j === jA) b.moveTo(px, py); else b.lineTo(px, py); }
      b.stroke();
    } else {                                                        // dense: per-pixel min / max
      b.lineWidth = Math.max(1, dpr); b.beginPath();
      for (let px = 0; px < W; px++) {
        const j0 = jA + Math.floor((px * n) / W), j1 = Math.max(j0 + 1, jA + Math.floor(((px + 1) * n) / W));
        let lo = Infinity, hi = -Infinity; for (let j = j0; j < j1 && j < T.y.length; j++) { const v = T.y[j]; if (v < lo) lo = v; if (v > hi) hi = v; }
        if (lo === Infinity) continue; b.moveTo(px + 0.5, y(hi)); b.lineTo(px + 0.5, y(lo));
      }
      b.stroke();
    }
  });
  drawReticle(ctx, W, H);
}

/** small legend: ramp = colormap 0 (bottom) .. 1 (top) 'phase'; alt = two cycle colors */
function drawThetaLegend(ctx, bx, by, bw, bh) {
  if (st.thetaColor === 'alt') {
    for (let i = 0; i < 2; i++) { const c = TH_ALT[i]; ctx.fillStyle = `rgb(${c[0]},${c[1]},${c[2]})`; ctx.fillRect(bx, by + (i * bh) / 2, bw, bh / 2); }
  } else {
    const lut = COLORMAPS[st.histCmap];
    for (let k = 0; k < bh; k++) { const li = Math.round((1 - k / bh) * 255) * 3; ctx.fillStyle = `rgb(${lut[li]},${lut[li + 1]},${lut[li + 2]})`; ctx.fillRect(bx, by + k, bw, 1); }
  }
  ctx.strokeStyle = '#555'; ctx.lineWidth = dpr; ctx.strokeRect(bx, by, bw, bh);
  ctx.fillStyle = '#333'; ctx.font = font(9); ctx.textAlign = 'right'; ctx.textBaseline = 'middle';
  if (st.thetaColor === 'alt') { ctx.fillText('cycle', bx - 2 * dpr, by + bh / 2); }
  else { ctx.fillText('1', bx - 2 * dpr, by + 4 * dpr); ctx.fillText('0', bx - 2 * dpr, by + bh - 4 * dpr); ctx.fillText('phase', bx - 2 * dpr, by + bh / 2); }
}

/** the reticle on a bottom strip: light band, solid edges, dotted center (as v10's start/end/mid lines),
 *  plus small time ticks along the strip's bottom edge (matching the time axis) */
function drawReticle(ctx, W, H) {
  drawThetaBands(ctx, W, H);
  drawMarks(ctx, W, H);
  ctx.strokeStyle = 'rgba(0,0,0,.45)'; ctx.lineWidth = Math.max(1, dpr); ctx.beginPath();
  forEachTick(W, (t, x) => { ctx.moveTo(Math.round(x) + 0.5, H); ctx.lineTo(Math.round(x) + 0.5, H - 5 * dpr); });
  ctx.stroke();
  const { jA, jB, jc } = reticle();
  const xa = xCtx(binT(jA), W), xb = xCtx(binT(jB + 1), W), xc = xCtx(binT(jc), W);
  const locked = !!st.lock;                         // LOCKED: thick orange frame + tint, hard to miss
  ctx.fillStyle = locked ? 'rgba(247,103,7,.18)' : 'rgba(214,51,108,.10)'; ctx.fillRect(xa, 0, Math.max(1, xb - xa), H);
  ctx.strokeStyle = locked ? '#f76707' : '#000'; ctx.lineWidth = locked ? 3 * dpr : Math.max(1, dpr);
  ctx.beginPath(); ctx.moveTo(xa, 0); ctx.lineTo(xa, H); ctx.moveTo(xb, 0); ctx.lineTo(xb, H); ctx.stroke();
  ctx.strokeStyle = '#d6336c'; ctx.setLineDash([3 * dpr, 3 * dpr]); ctx.lineWidth = 1.5 * dpr;
  ctx.beginPath(); ctx.moveTo(xc, 0); ctx.lineTo(xc, H); ctx.stroke(); ctx.setLineDash([]);
}

/** posterior image for bins jA..jB-1 into nCols columns (max over bins per column), Wheel at bottom */
function posteriorImage(jA, jB, nCols, clim, lut, blankInvalid) {
  const nPos = lay().nPos, nB = Math.max(1, jB - jA), cols = Math.max(1, Math.min(nB, Math.floor(nCols)));   // whole columns (a fractional width broke the image, e.g. with the 'Center' label)
  const img = new Float32Array(cols * nPos).fill(NaN);
  let vmax = 0;
  for (let c = 0; c < cols; c++) {
    const b0 = jA + Math.floor((c * nB) / cols), b1 = Math.max(b0 + 1, jA + Math.floor(((c + 1) * nB) / cols));
    for (let j = b0; j < b1; j++) {
      const r = binRow(j);
      if (!r || Number.isNaN(r.post[0]) || (blankInvalid && !r.valid)) continue;
      for (let p = 0; p < nPos; p++) {
        const v = r.post[p], o = (nPos - 1 - p) * cols + c;       // flip: position 0 (Wheel) at the bottom
        if (!(img[o] >= v)) img[o] = v;
        if (v > vmax) vmax = v;
      }
    }
  }
  const cl = clim === 'auto' ? Math.max(vmax, 1e-6) : clim;
  const id = new ImageData(cols, nPos);
  for (let i = 0; i < cols * nPos; i++) {
    const v = Number.isNaN(img[i]) ? 0 : img[i], o = i * 4;
    const li = Math.min(255, Math.max(0, Math.round((v / cl) * 255))) * 3;
    id.data[o] = lut[li]; id.data[o + 1] = lut[li + 1]; id.data[o + 2] = lut[li + 2]; id.data[o + 3] = 255;
  }
  const off = new OffscreenCanvas(cols, nPos);
  off.getContext('2d').putImageData(id, 0, 0);
  return { off, cols, nB, clim: cl };
}

function drawSegLines(ctx, x0, W, H, labels) {
  const { nPos, segBounds: sb, segNames } = lay();
  const yOf = (pos) => H - (pos / nPos) * H;
  ctx.strokeStyle = 'rgba(0,0,0,.55)'; ctx.lineWidth = Math.max(1, 0.75 * dpr);
  for (let i = 1; i < sb.length - 1; i++) { ctx.beginPath(); ctx.moveTo(x0, yOf(sb[i])); ctx.lineTo(x0 + W, yOf(sb[i])); ctx.stroke(); }
  if (labels) {
    ctx.fillStyle = '#333'; ctx.font = font(10); ctx.textAlign = 'right'; ctx.textBaseline = 'middle';
    segNames.forEach((nm, i) => ctx.fillText(nm, x0 - 3 * dpr, yOf((sb[i] + sb[i + 1]) / 2)));
  }
}

// ------------------------------------------------------------------ bottom strips (range + reticle)
// Big ranges are built in time slices across animation frames (frameDeadline), with a progress bar,
// so zooming far out with X never freezes the page; a new range simply restarts the build.
let frameDeadline = 0;
const busy = [];               // [label, progress] of layers still building this frame

function layeredAsync(cvId, key, label, makeJob) {
  const cv = $(cvId); fit(cv);
  const W = cv.width, H = cv.height, fullKey = `${key}|${W}|${H}`;
  let L = layerCache[cvId];
  if (!L || L.key !== fullKey) {
    // keep the last COMPLETE image (with the range it showed) to slide into place while the new one builds
    const prev = L ? (L.done ? L : L.prev) : null;
    const off = new OffscreenCanvas(W, H);
    L = layerCache[cvId] = { key: fullKey, off, job: makeJob(off.getContext('2d'), W, H), done: false, progress: 0,
      c0: st.c0, len: st.ctxLen, W, H, t0: performance.now(), prev: prev && prev.W === W && prev.H === H ? { off: prev.off, c0: prev.c0, len: prev.len } : null };
  }
  if (!L.done) {
    const until = Math.max(frameDeadline, performance.now() + 4);      // every layer gets >= 4 ms per frame
    do { L.progress = L.job.step(); } while (L.progress < 1 && performance.now() < until);
    if (L.job.paint) L.job.paint();
    if (L.progress >= 1) { L.done = true; if (L.job.finish) L.job.finish(); }
    else { busy.push([label, L.progress]); dirty = true; }
  }
  const ctx = cv.getContext('2d');
  ctx.clearRect(0, 0, W, H);
  if (!L.done && L.prev && L.prev.len === st.ctxLen) {
    // still building after a small scroll: show the previous image shifted to the new range (no flicker)
    ctx.drawImage(L.prev.off, ((L.prev.c0 - st.c0) / st.ctxLen) * W, 0);
  } else ctx.drawImage(L.off, 0, 0);
  if (!L.done && performance.now() - L.t0 > 350) drawProgress(ctx, W, H, label, L.progress);   // only for slow builds
  return { ctx, W, H };
}

function drawProgress(ctx, W, H, label, p) {
  const bw = Math.min(260 * dpr, W * 0.6), bh = 6 * dpr, x = (W - bw) / 2, y = H / 2;
  ctx.fillStyle = 'rgba(255,255,255,.85)'; ctx.fillRect(x - 10 * dpr, y - 20 * dpr, bw + 20 * dpr, 34 * dpr);
  ctx.strokeStyle = '#bbb'; ctx.lineWidth = dpr; ctx.strokeRect(x - 10 * dpr, y - 20 * dpr, bw + 20 * dpr, 34 * dpr);
  ctx.fillStyle = '#e6e6e9'; ctx.fillRect(x, y, bw, bh);
  ctx.fillStyle = '#d6336c'; ctx.fillRect(x, y, bw * p, bh);
  ctx.fillStyle = '#333'; ctx.font = font(11); ctx.textAlign = 'center'; ctx.textBaseline = 'bottom';
  ctx.fillText(`${label}… ${Math.floor(p * 100)}%`, W / 2, y - 3 * dpr);
}

const rangeLabel = () => (st.ctxLen >= 120 ? `${(st.ctxLen / 60).toFixed(1)} min` : `${st.ctxLen.toFixed(0)} s`);

// raster tick width = ~3 ms of time per tick, clamped to 1..4 CSS px: thin at wide ranges, chunky when zoomed in
// (Brian picked 'auto' from thin / medium / thick / auto, 2026-12-01)
function rasterTickW(W) {
  return Math.max(dpr, Math.min(4 * dpr, (W / st.ctxLen) * 0.003));
}

// ---------------- raster rows (PROTOTYPE stage 1): sort orders, row height + scroll, hover info, Option-drag reorder
const RS = {
  sort: ((s) => (s === 'shank' ? 'default' : s))(localStorage.getItem('swvp_rasterSort') || 'default'),
  rowPx: +(localStorage.getItem('swvp_rowPx') || 0),            // 0 = fit all rows
  scroll: 0,                                                     // first visible row (from the top) when rows don't fit
  custom: JSON.parse(localStorage.getItem('swvp_customOrder') || 'null'),   // the order being edited (custom mode)
  saved: JSON.parse(localStorage.getItem('swvp_savedOrder') || 'null'),     // order stored with the save button
  latency: JSON.parse(localStorage.getItem('swvp_latencyOrder') || 'null'), // snapshot from the last S / menu pick
  hover: -1, drag: null,                                         // drag = { unit, insert }
  tags: new Set(JSON.parse(localStorage.getItem('swvp_tags') || '[]')),   // ⌘-click tagged units
  onlyTagged: localStorage.getItem('swvp_onlyTagged') === '1',      // show only tagged rows
  fieldFilter: localStorage.getItem('swvp_fieldFilter') || 'all',   // 'all' | '<1|2|12>:<any|segIndex>'
  tagPaint: null,                                                   // ⌘-drag: true = tagging, false = untagging
  order: null, orderKey: '',
};
const SORTS = {
  default: 'default (unit 1 at bottom)', rate: 'firing rate (high on top)', type: 'type (interneurons on top)',
  peak: 'field peak (like the linear decode)', latency: 'latency in reticle (S re-sorts)',
  theta: 'theta modulation (high on top)', lock: 'theta phase locking (high on top)',
  prec: 'phase precession (strongest on top)',
  custom: 'custom: freeze this order (Option-drag rows)', saved: 'saved order',
};
let unitPeakCache = null;
/** per-unit peak of the all-lap linear map (std layout): position index, rate, segment name + bin */
function unitPeaks() {
  if (unitPeakCache) return unitPeakCache;
  const nP = M.maps.nPos, sb = M.maps.segBounds, out = [];
  for (let u = 0; u < M.nUnits; u++) {
    let bp = 0, bv = -1;
    for (let p = 0; p < nP; p++) { const v = D.maps_all[u * nP + p]; if (v > bv) { bv = v; bp = p; } }
    const si = sb.findIndex((v, k) => bp >= v && bp < sb[k + 1]);
    out.push({ pos: bp, rate: bv, seg: M.maps.segNames[si], bin: bp - sb[si] + 1 });
  }
  return (unitPeakCache = out);
}
/** row order, TOP to bottom (array of unit indices) */
function rasterOrder() {
  const key = `${RS.sort}|${RS.orderKey}|${RS.sort === 'peak' || RS.sort === 'prec' ? filterSeg() : ''}`;
  if (RS.order && RS.order.key === key) return RS.order.rows;
  const n = M.nUnits, idx = Array.from({ length: n }, (_, u) => u), U = M.units;
  let rows;
  if (RS.sort === 'rate') rows = idx.sort((a, b) => U[b].firingRate - U[a].firingRate || a - b);
  else if (RS.sort === 'type') rows = idx.sort((a, b) => (U[b].isIntern ? 1 : 0) - (U[a].isIntern ? 1 : 0) || b - a);
  else if ((RS.sort === 'theta' || RS.sort === 'lock' || RS.sort === 'prec') && FLD && FLD.tmi) {
    const v = new Float64Array(n).fill(NaN);
    for (let u = 0; u < n; u++) {
      if (RS.sort === 'theta') v[u] = FLD.tmi[u] ?? NaN;
      else if (RS.sort === 'lock') v[u] = FLD.ppc[u] ?? NaN;
      else v[u] = precScore(u);
    }
    const val = (u) => (Number.isFinite(v[u]) ? v[u] : -Infinity);        // missing values at the bottom
    rows = idx.sort((a, b) => val(b) - val(a) || b - a);
  }
  else if (RS.sort === 'peak') {
    const fs = filterSeg();
    if (fs >= 0) {                                                     // a single map is filtered: sort by the peak ON that map
      const sb = M.maps.segBounds, nP = M.maps.nPos, at = new Float64Array(n);
      for (let u = 0; u < n; u++) {
        let bp = 0, bv = -1;
        for (let q = sb[fs]; q < sb[fs + 1]; q++) { const v = D.maps_all[u * nP + q]; if (v > bv) { bv = v; bp = q; } }
        at[u] = bp;
      }
      rows = idx.sort((a, b) => at[b] - at[a] || b - a);
    } else {
      const pk = unitPeaks(), real = (u) => pk[u].rate >= 1;          // < 1 Hz peak = no real field -> bottom
      rows = idx.sort((a, b) => (real(b) - real(a)) || pk[b].pos - pk[a].pos || b - a);
    }
  } else if (RS.sort === 'custom' && RS.custom && RS.custom.length === n) rows = RS.custom.slice();
  else if (RS.sort === 'saved' && RS.saved && RS.saved.length === n) rows = RS.saved.slice();
  else if (RS.sort === 'latency' && RS.latency && RS.latency.length === n) rows = RS.latency.slice();
  else rows = idx.reverse();                                         // default: unit 1 at the bottom (as v10)
  RS.order = { key, rows };
  return rows;
}
/** rows actually shown, top to bottom: the full order, or only the tagged units in that order */
function visibleOrder() {
  let o = rasterOrder();
  if (RS.onlyTagged && RS.tags.size) o = o.filter((u) => RS.tags.has(u));
  if (st.noIntern) o = o.filter((u) => !M.units[u].isIntern);
  { const pu = probeUnits(PR.sel); if (pu) o = o.filter((u) => pu.has(u)); }
  if (FLD && RS.fieldFilter !== 'all') o = o.filter(passesFieldFilter);
  return o;
}
/** precession score of a unit: the excess fit of its strongest SIGNIFICANT (p <= .01) precessing arm field, or of
 *  its field on the filtered map when one arm map is filtered; NaN if none */
function precScore(u) {
  const fs = filterSeg(), cols = fs >= 1 ? [fs] : [1, 2, 3, 4, 5, 6];
  let best = NaN;
  for (const k of cols) {
    const x = FLD.precX[u][k], p = FLD.precP[u][k];
    if (x != null && p != null && p <= 0.01 && x > 0 && !(best >= x)) best = x;
  }
  return best;
}
/** map index the field filter is restricted to (-1 = none / any map) */
const filterSeg = () => { if (!FLD || RS.fieldFilter === 'all') return -1; const s = RS.fieldFilter.split(':')[1]; return s === 'any' || +s > 6 ? -1 : +s; };
/** labels of a unit's maps: the 7 std maps, then the context wheels WL WC WR (indices 7..9) if exported */
const fieldRow = (u) => (FLD.ctxLabel ? FLD.label[u].concat(FLD.ctxLabel[u]) : FLD.label[u]);
const fieldNames = () => (FLD.ctxNames ? FLD.segNames.concat(FLD.ctxNames.map((n) => `wheel after ${n.slice(1)}`)) : FLD.segNames);
/** field filter 'L:S': L = labels wanted ('1' stable, '2' unstable, '12' either), S = 'any' or a map index 0..6 */
function passesFieldFilter(u) {
  const [lab, seg] = RS.fieldFilter.split(':'), row = fieldRow(u);
  const ok = (l) => lab.includes(String(l));
  return seg === 'any' ? row.some(ok) : ok(row[+seg]);
}
const tagsKey = () => `${RS.onlyTagged && RS.tags.size ? `only:${[...RS.tags].sort((a, b) => a - b).join(',')}` : 'all'}|${FLD ? RS.fieldFilter : ''}|${st.noIntern ? 'pyr' : ''}|${PR.sel}`;
function saveTags() {
  if (GAL.open) { clearTimeout(GAL.t); GAL.t = setTimeout(renderGallery, 150); }
  if (DS.mode !== 'all') queueMicrotask(() => applyDecodeSubset());
  localStorage.setItem('swvp_tags', JSON.stringify([...RS.tags])); localStorage.setItem('swvp_onlyTagged', RS.onlyTagged ? '1' : '0');
  const n = RS.tags.size, b = $('rasterOnly');
  const filtered = (RS.onlyTagged && n) || (FLD && RS.fieldFilter !== 'all');
  $('rasterTagCount').textContent = filtered ? `${n} tagged · ${visibleOrder().length} shown` : `${n} tagged`;
  b.classList.toggle('on', RS.onlyTagged && n > 0); b.disabled = n === 0; $('rasterClear').disabled = n === 0;
}
function rasterGeom(H) {                                             // row height (device px), visible rows, first row
  const n = visibleOrder().length;
  if (!RS.rowPx) return { rowH: H / n, nVis: n, first: 0 };
  const rowH = RS.rowPx * dpr, nVis = Math.max(1, Math.floor(H / rowH));
  RS.scroll = Math.max(0, Math.min(n - nVis, RS.scroll));
  return { rowH, nVis: Math.min(n, nVis), first: RS.scroll };
}

function drawRaster() {
  rasterOrder();
  const order = visibleOrder(), nRows = order.length;
  const thR = st.theta && !!D.thTr && (0.12 / st.ctxLen) * $('rasterCv').width >= 3 * dpr;   // cycles visible
  const key = `${st.c0}|${st.ctxLen}|${RS.order.key}|${RS.rowPx}|${RS.scroll}|${tagsKey()}|${thR ? st.thetaColor + st.histCmap : ''}`;
  const { ctx, W, H } = layeredAsync('rasterCv', key, `drawing spikes for ${rangeLabel()}`, (b, W, H) => {
    const s0 = st.c0 * M.srateSpike, s1 = (st.c0 + st.ctxLen) * M.srateSpike, k = W / (s1 - s0);
    const { rowH, nVis, first } = rasterGeom(H), tickW = rasterTickW(W), sp = D.spikes;
    const tickH = RS.rowPx >= 4 ? Math.max(1, rowH - dpr) : Math.max(1, rowH);   // a 1 px gap between tall rows
    b.fillStyle = '#000';                                            // all units black (pyramidal + interneurons)
    let r = 0;
    return {
      step() {
        if (r < nVis) {
          const u = order[first + r];
          let a = M.unitOffsets[u], e = M.unitOffsets[u + 1];
          while (a < e) { const m = (a + e) >>> 1; if (sp[m] < s0) a = m + 1; else e = m; }
          const y = r * rowH;
          if (thR) {                                                 // theta: each spike in its bin's color (black outside cycles)
            let cur = '';
            for (let i = a; i < M.unitOffsets[u + 1] && sp[i] < s1; i++) {
              const tc = thetaRGB(Math.floor((sp[i] - 1) / 100)), cs = tc ? `rgb(${tc[0]},${tc[1]},${tc[2]})` : '#000';
              if (cs !== cur) { b.fillStyle = cs; cur = cs; }
              b.fillRect((sp[i] - s0) * k, y, tickW, tickH);
            }
            b.fillStyle = '#000';
          } else for (let i = a; i < M.unitOffsets[u + 1] && sp[i] < s1; i++) b.fillRect((sp[i] - s0) * k, y, tickW, tickH);
          r++;
        }
        return r / nVis;
      },
    };
  });
  // overlays: hovered row band, drag insertion line, scroll position
  const { rowH, nVis, first } = rasterGeom(H);
  if (RS.hover >= 0) {
    const r = order.indexOf(RS.hover) - first;
    if (r >= 0 && r < nVis) { ctx.fillStyle = 'rgba(214,51,108,.22)'; ctx.fillRect(0, r * rowH, W, Math.max(2 * dpr, rowH)); }
  }
  if (RS.drag && RS.drag.insert >= 0) {
    const y = (RS.drag.insert - first) * rowH;
    ctx.fillStyle = '#7048e8'; ctx.fillRect(0, y - 1.5 * dpr, W, 3 * dpr);
  }
  if (RS.tags.size) {                                                // tagged rows: purple marker on the left + light band
    for (let r = 0; r < nVis; r++) {
      if (!RS.tags.has(order[first + r])) continue;
      ctx.fillStyle = 'rgba(112,72,232,.10)'; ctx.fillRect(0, r * rowH, W, Math.max(dpr, rowH));
      ctx.fillStyle = '#7048e8'; ctx.fillRect(0, r * rowH, 5 * dpr, Math.max(dpr, rowH));
    }
  }
  if (nVis < nRows) {                                                // scroll indicator on the right edge
    ctx.fillStyle = 'rgba(0,0,0,.12)'; ctx.fillRect(W - 6 * dpr, 0, 6 * dpr, H);
    ctx.fillStyle = 'rgba(112,72,232,.8)'; ctx.fillRect(W - 6 * dpr, (first / nRows) * H, 6 * dpr, Math.max(6 * dpr, (nVis / nRows) * H));
  }
  drawReticle(ctx, W, H);
}


// ---------------- hover mini card (stage 3): replaces the text tooltip when fields.json is loaded
// Layout (CSS px, canvas 470 x 236): 2D map | the 10 linear maps as bars on ONE shared color scale (arms L C R,
// I then O, hub at the bottom; wheel W, WL, WC, WR below, 0 -> 10 s) + colorbar | ACG 1 ms (+/-30 ms, all spikes).
// Bar titles bold = stable field (fields.json rule), faint otherwise. Same maps as the MATLAB card (swv_cellCard).
const MC = { timer: null, unit: -1, acg: new Map(), full: localStorage.getItem('swvp_cardFull') === '1' };   // K toggles full / compact (default compact)
const MC_CODE = ['W', 'LO', 'LI', 'CO', 'CI', 'RO', 'RI'];
/** ACG +/-30 ms, 1 ms bins, all spikes (= swv_cellCard acgBar): counts[0..60] for lags -30..30 ms */
function narrowAcg(u) {
  if (MC.acg.has(u)) return MC.acg.get(u);
  const sp = D.spikes, a = M.unitOffsets[u], e = M.unitOffsets[u + 1], per = M.srateSpike / 1000, c = new Float64Array(61);
  for (let i = a; i < e; i++) {
    for (let j = i + 1; j < e; j++) {
      const d = (sp[j] - sp[i]) / per;
      if (d > 30.5) break;                                            // histcounts: last edge (30.5 ms) is inclusive
      const k = Math.min(60, Math.floor(d + 30.5)); c[k]++; c[60 - k]++;
    }
  }
  MC.acg.set(u, c); return c;
}
/** K: switch the hover card between the full card and the compact text (top line + stable fields) */
function toggleCardMode() {
  MC.full = !MC.full; localStorage.setItem('swvp_cardFull', MC.full ? '1' : '0');
  if (MC.unit >= 0 && $('miniCard').style.display === 'block') drawMiniCard(MC.unit);
  flashStatus(MC.full ? 'hover: full cell card (K for compact)' : 'hover: compact text (K for the full card)');
}
function hideMiniCard() { clearTimeout(MC.timer); MC.unit = -1; $('miniCard').style.display = 'none'; }
function showMiniCard(u, ev) {
  const el = $('miniCard');
  const place = () => {
    const w = el.offsetWidth, h = el.offsetHeight;
    let x = ev.clientX + 16, y = ev.clientY + 16;
    if (x + w > window.innerWidth - 8) x = ev.clientX - w - 16;
    if (y + h > window.innerHeight - 8) y = Math.max(8, ev.clientY - h - 16);
    el.style.left = `${x}px`; el.style.top = `${y}px`;
  };
  if (MC.unit === u) { place(); return; }
  clearTimeout(MC.timer); MC.unit = u;
  MC.timer = setTimeout(() => { if (MC.unit !== u) return; drawMiniCard(u); el.style.display = 'block'; place(); }, 100);
  if (!LAYOUTS.ctx3 && !ctx3Loading && M.mapsCtx3) loadCtx3().then(() => { if (MC.unit === u) drawMiniCard(u); });
}
/** draw unit u's card into el (.mcHead + canvas); full = the canvas part too (hover: K; gallery: always) */
function drawMiniCard(u, el = $('miniCard'), full = MC.full) {
  const U = M.units[u], ink = '#262626', faint = '#b0b0b0', lut = COLORMAPS.parula;
  const col = (v) => { const i = Math.max(0, Math.min(255, Math.round(v * 255))) * 3; return `rgb(${lut[i]},${lut[i + 1]},${lut[i + 2]})`; };
  // ---- header (a few key lines)
  const lab = FLD.label[u], ctx = FLD.ctxLabel ? FLD.ctxLabel[u] : [0, 0, 0];
  const stable = MC_CODE.filter((_, k) => lab[k] === 1).concat(['WL', 'WC', 'WR'].filter((_, k) => ctx[k] === 1));
  const f2 = (x, d) => (x == null ? 'n/a' : x.toFixed(d));
  const lock = FLD.ppc[u] == null ? 'n/a' : `${f2(FLD.ppc[u], 3)}${FLD.rayleighP[u] < 0.001 ? ` at ${FLD.phaseDeg[u]}°` : ' (not locked)'}`;
  el.querySelector('.mcHead').innerHTML =
    `<b style="font-size:15px">Unit ${u + 1}</b> &nbsp;${U.isIntern ? 'interneuron' : 'pyramidal'} · shank ${U.shank} · ${U.firingRate.toFixed(2)} Hz<br>` +
    `stable fields: <b>${stable.length ? stable.join(', ') : 'none'}</b>` +
    (full ? ` · theta mod <b>${f2(FLD.tmi[u], 2)}</b> · locking <b>${lock}</b>` : '');
  const cvEl = el.querySelector('canvas');
  cvEl.style.display = full ? 'block' : 'none';
  if (!full) return;                                            // compact: just the two text lines
  // ---- canvas
  const cv = cvEl, CW = 470, CH = 236;
  cv.width = CW * dpr; cv.height = CH * dpr; cv.style.width = `${CW}px`; cv.style.height = `${CH}px`;
  const g = cv.getContext('2d'); g.setTransform(dpr, 0, 0, dpr, 0, 0); g.clearRect(0, 0, CW, CH);
  const txt = (t, x, y, opt = {}) => { g.font = `${opt.bold ? '700 ' : ''}${opt.size || 11}px -apple-system, sans-serif`;
    g.fillStyle = opt.color || ink; g.textAlign = opt.align || 'center'; g.textBaseline = opt.base || 'alphabetic'; g.fillText(t, x, y); };
  // 2D map (visited cells, parula 0..own max)
  const [nR, nC] = M.maps2d.dims, nP2 = M.maps2d.nPos;
  let mx2 = 0; for (let p = 0; p < nP2; p++) mx2 = Math.max(mx2, D.maps2d[u * nP2 + p]);
  const bx = 6, by = 18, bw = 104, bh = 206, sc = Math.min(bw / nR, bh / nC), ox = bx + (bw - sc * nR) / 2, oy = by + (bh - sc * nC) / 2;
  g.fillStyle = '#e8e8e8'; g.fillRect(ox, oy, sc * nR, sc * nC);
  for (let p = 0; p < nP2; p++) {
    if (!bgMask2d[p]) continue;
    g.fillStyle = col(mx2 > 0 ? D.maps2d[u * nP2 + p] / mx2 : 0);
    g.fillRect(ox + (p % nR) * sc, oy + (nC - 1 - Math.floor(p / nR)) * sc, sc + 0.4, sc + 0.4);
  }
  const placeField = [1, 2, 3, 4, 5, 6].some((k) => lab[k] === 1);       // stable field on any arm
  txt(`${mx2.toFixed(1)} Hz`, bx + bw / 2, 12, { size: 12, bold: placeField, color: placeField ? ink : faint });
  // linear maps (shared scale)
  const sb = M.maps.segBounds, nP = M.maps.nPos, ctxMaps = LAYOUTS.ctx3 ? LAYOUTS.ctx3.dec.all.maps : null, nPc = M.mapsCtx3 ? M.mapsCtx3.nPos : 0;
  const seg = (k) => D.maps_all.subarray(u * nP + sb[k], u * nP + sb[k + 1]);
  const wheels = [seg(0)].concat(ctxMaps ? [0, 1, 2].map((c) => ctxMaps.subarray(u * nPc + c * 80, u * nPc + (c + 1) * 80)) : [null, null, null]);
  let mx = 0; for (let k = 1; k <= 6; k++) for (const v of seg(k)) mx = Math.max(mx, v);
  for (const w of wheels) if (w) for (const v of w) mx = Math.max(mx, v);
  const x0 = 128, barW = 14, pairGap = 3, armGap = 16, aTop = 20, aH = 128, armCols = [[2, 1], [4, 3], [6, 5]];   // std segs {In, Out}
  const grpW = 3 * (2 * barW + pairGap) + 2 * armGap;
  armCols.forEach((pair, ai) => pair.forEach((k, io) => {
    const x = x0 + ai * (2 * barW + pairGap + armGap) + io * (barW + pairGap), v = seg(k), n = v.length, h = aH / n;
    for (let b = 0; b < n; b++) { g.fillStyle = col(mx > 0 ? v[b] / mx : 0); g.fillRect(x, aTop + (n - 1 - b) * h, barW, h + 0.4); }
    g.strokeStyle = '#bbb'; g.lineWidth = 0.6; g.strokeRect(x, aTop, barW, aH);
    const on = lab[k] === 1;
    txt(io ? 'O' : 'I', x + barW / 2, aTop - 4, { bold: on, color: on ? ink : faint });
    const armOn = lab[pair[0]] === 1 || lab[pair[1]] === 1;              // arm letter: bold if I or O has a stable field
    if (io) txt('LCR'[ai], x - pairGap / 2, aTop + aH + 13, { bold: armOn, color: armOn ? ink : faint });
  }));
  const wName = ['W', 'WL', 'WC', 'WR'], wOn = [lab[0] === 1, ctx[0] === 1, ctx[1] === 1, ctx[2] === 1];
  wheels.forEach((v, w) => {
    const y = aTop + aH + 22 + w * 15 + (w > 0 ? 3 : 0), hh = 9;
    if (v) { const bwid = grpW / v.length; for (let b = 0; b < v.length; b++) { g.fillStyle = col(mx > 0 ? v[b] / mx : 0); g.fillRect(x0 + b * bwid, y, bwid + 0.4, hh); } }
    else { g.fillStyle = '#eee'; g.fillRect(x0, y, grpW, hh); }
    g.strokeStyle = '#bbb'; g.strokeRect(x0, y, grpW, hh);
    txt(wName[w], x0 + grpW + 6, y + hh - 1, { align: 'left', size: 10, bold: wOn[w], color: wOn[w] ? ink : faint });
  });
  // colorbar (shared): bold max + small 0
  const cbx = x0 + grpW + 8;
  for (let i = 0; i < 64; i++) { g.fillStyle = col(1 - i / 63); g.fillRect(cbx, aTop + (i * aH) / 64, 6, aH / 64 + 0.5); }
  txt(mx.toFixed(1), cbx + 9, aTop + 8, { align: 'left', bold: true, size: 12 });
  txt('0', cbx + 9, aTop + aH, { align: 'left', size: 9, color: '#777' });
  // ACGs stacked: 1 ms (+/-30 ms, all spikes) on top, 5 ms (+/-500 ms, running) below (= the MATLAB card's two)
  const ax = 330, aw = 132;
  const bars = (c, y, h, title, ticks) => {
    let cm = 0; for (const v of c) cm = Math.max(cm, v);
    g.fillStyle = ink; const n = c.length;
    for (let k = 0; k < n; k++) { const hgt = cm > 0 ? (c[k] / cm) * h : 0; g.fillRect(ax + (k * aw) / n, y + h - hgt, aw / n + 0.3, hgt); }
    g.strokeStyle = '#999'; g.lineWidth = 0.6; g.beginPath(); g.moveTo(ax, y + h + 0.5); g.lineTo(ax + aw, y + h + 0.5); g.stroke();
    txt(title, ax + aw / 2, y - 5, { size: 10, color: '#555' });
    ticks.forEach((t, i) => txt(t, ax + (i * aw) / (ticks.length - 1), y + h + 11, { size: 9, color: '#777' }));
  };
  bars(narrowAcg(u), 18, 72, 'ACG ±30 ms', ['−30', '0', '30']);
  const w = FLD.acgRun ? FLD.acgRun[u] : null;
  if (w && w.some((v) => v > 0)) bars(w.slice().reverse().concat(w), 126, 72, 'ACG ±500 ms (running)', ['−500', '0', '500']);
  else txt('ACG ±500 ms: too few spikes', ax + aw / 2, 160, { size: 10, color: faint });
  txt('bold = stable field · I/O = in/out', ax + aw / 2, 230, { size: 9, color: '#888' });
}
// ---------------- card gallery: the full card of every TAGGED cell, raster order (button 'cards' or Shift+K)
const GAL = { open: false, gen: 0 };
function galleryUnits() { return rasterOrder().filter((u) => RS.tags.has(u)); }
function openGallery() {
  if (!FLD || !M.maps2d) return;
  GAL.open = true; $('cardGallery').style.display = 'flex'; placeGallery(); renderGallery();
  if (!LAYOUTS.ctx3 && !ctx3Loading && M.mapsCtx3) loadCtx3().then(() => { if (GAL.open) renderGallery(); });
}
function closeGallery() { GAL.open = false; GAL.gen++; $('cardGallery').style.display = 'none'; }
function placeGallery() {                                          // over the top row of windows
  const r = $('top').getBoundingClientRect(), g = $('cardGallery');
  Object.assign(g.style, { left: `${r.left}px`, top: `${r.top}px`, width: `${r.width}px`, height: `${Math.max(320, r.height)}px` });
}
function renderGallery() {
  const units = galleryUnits(), grid = $('cardGallery').querySelector('.galGrid'), gen = ++GAL.gen;
  $('cardGallery').querySelector('.galTitle').textContent =
    units.length ? `${units.length} tagged cell${units.length > 1 ? 's' : ''} · raster order · bold = stable field` : 'no tagged cells: ⌘-click rows or press T to tag';
  grid.innerHTML = '';
  let i = 0;
  const step = () => {                                             // a few cards per frame keeps the page responsive
    if (gen !== GAL.gen) return;
    const t0 = performance.now();
    while (i < units.length && performance.now() - t0 < 12) {
      const d = document.createElement('div'); d.className = 'galCard'; d.innerHTML = '<div class="mcHead"></div><canvas></canvas>';
      grid.appendChild(d); drawMiniCard(units[i], d, true); i++;
    }
    if (i < units.length) requestAnimationFrame(step);
  };
  step();
}
window.SWV_DEBUG = Object.assign(window.SWV_DEBUG || {}, { narrowAcg });

/** unit under a pointer y (CSS px within the raster canvas) */
function rasterRowAt(clientY) {
  const cv = $('rasterCv'), r = cv.getBoundingClientRect(), H = cv.height, { rowH, nVis, first } = rasterGeom(H);
  const row = Math.floor(((clientY - r.top) * dpr) / rowH);
  return row >= 0 && row < nVis ? { row: first + row, unit: visibleOrder()[first + row] } : null;
}
function rasterHoverText(u) {
  const U = M.units[u], pk = unitPeaks()[u];
  let txt = `unit ${u + 1} · clu ${U.totClu} · shank ${U.shank} · ${U.isIntern ? 'interneuron' : 'pyramidal'} · ${U.firingRate.toFixed(1)} Hz` +
    ` · field peak ${pk.rate >= 1 ? `${pk.seg} ${pk.bin} (${pk.rate.toFixed(1)} Hz)` : 'none (< 1 Hz)'}`;
  if (FLD) {
    const seg = fieldNames(), lab = fieldRow(u);
    const prec = (k) => (FLD.precP && FLD.precP[u][k] != null && FLD.precP[u][k] <= 0.01 && FLD.precX[u][k] > 0
      ? `, precesses ${FLD.precSlope[u][k].toFixed(2)} cycles/field` : '');
    const pk = (k) => (k < 7 ? FLD.peak[u][k] : FLD.ctxPeak[u][k - 7]), ps = (k) => (k < 7 ? FLD.persist[u][k] : FLD.ctxPersist[u][k - 7]);
    const list = (l) => lab.map((x, k) => (x === l ? `${seg[k]} (${pk(k).toFixed(1)} Hz, persistence ${ps(k).toFixed(2)}${k < 7 ? prec(k) : ''})` : null)).filter(Boolean);
    const st = list(1), un = list(2);
    txt += `\nstable fields: ${st.length ? st.join(', ') : 'none'}` + (un.length ? `\nunstable fields (change over the session): ${un.join(', ')}` : '');
    if (FLD.tmi) {
      const f2 = (x) => (x == null ? 'n/a' : x.toFixed(2)), f3 = (x) => (x == null ? 'n/a' : x.toFixed(3));
      txt += `\ntheta: modulation ${FLD.tmi[u] == null ? 'n/a (too few spikes)' : f2(FLD.tmi[u])} · phase locking ${f3(FLD.ppc[u])}` +
        (FLD.phaseDeg[u] != null && FLD.rayleighP[u] < 0.001 ? ` at ${FLD.phaseDeg[u]}° (0° = LFP peak)` : ' (not locked)');
    }
  }
  return txt;
}
function setupRasterRows() {
  const cv = $('rasterCv'), tip = $('tip');
  const sortSel = $('rasterSort'), rowSel = $('rasterRows');
  const hasTheta = !!(FLD && FLD.tmi);
  sortSel.innerHTML = Object.entries(SORTS).filter(([k]) => hasTheta || !['theta', 'lock', 'prec'].includes(k))
    .map(([k, v]) => `<option value="${k}">${v}</option>`).join('');
  if (!hasTheta && ['theta', 'lock', 'prec'].includes(RS.sort)) RS.sort = 'default';
  sortSel.value = RS.sort; rowSel.value = String(RS.rowPx);
  for (const el of [sortSel, rowSel]) { el.onpointerdown = (e) => e.stopPropagation(); el.onclick = (e) => e.stopPropagation(); }
  const refreshSavedOpt = () => { sortSel.querySelector('option[value="saved"]').disabled = !RS.saved; };
  refreshSavedOpt();
  sortSel.onchange = (e) => {
    const v = e.target.value;
    if (v === 'custom') { setCustom(rasterOrder()); }                 // freeze the order shown right now; keep the scroll
    else if (v === 'latency') { sortByReticleLatency(); }               // snapshot of the current reticle
    else { RS.sort = v; localStorage.setItem('swvp_rasterSort', v); RS.scroll = 0; }
    redraw(); e.target.blur();
  };
  $('rasterSave').onclick = (e) => {                                  // store the current order; 'saved order' brings it back
    e.stopPropagation(); RS.saved = rasterOrder().slice(); localStorage.setItem('swvp_savedOrder', JSON.stringify(RS.saved));
    refreshSavedOpt(); const b = e.currentTarget; b.textContent = 'saved ✓'; setTimeout(() => { b.textContent = 'save'; }, 1200); b.blur();
  };
  $('rasterSave').onpointerdown = (e) => e.stopPropagation();
  for (const id of ['rasterOnly', 'rasterClear']) $(id).onpointerdown = (e) => e.stopPropagation();
  $('rasterOnly').onclick = (e) => { e.stopPropagation(); RS.onlyTagged = !RS.onlyTagged; RS.scroll = 0; saveTags(); redraw(); e.currentTarget.blur(); };
  // all / invert: over the cells the FIELD FILTER shows (all 315 when the filter is 'all cells')
  const filtered = () => { const a = []; for (let u = 0; u < M.nUnits; u++) if (!FLD || RS.fieldFilter === 'all' || passesFieldFilter(u)) a.push(u); return a; };
  for (const id of ['rasterTagAll', 'rasterInvert']) $(id).onpointerdown = (e) => e.stopPropagation();
  $('rasterTagAll').onclick = (e) => {
    e.stopPropagation(); const f = filtered(); RS.tags = new Set(f); saveTags(); redraw(); e.currentTarget.blur();
    flashStatus(`tagged all ${f.length} cells${f.length < M.nUnits ? ' passing the field filter' : ''}`);
  };
  $('rasterInvert').onclick = (e) => {
    e.stopPropagation(); const f = filtered(); RS.tags = new Set(f.filter((u) => !RS.tags.has(u))); saveTags(); redraw(); e.currentTarget.blur();
    flashStatus(`inverted: ${RS.tags.size} of ${f.length} cells tagged${f.length < M.nUnits ? ' (within the field filter)' : ''}`);
  };
  $('rasterCards').onpointerdown = (e) => e.stopPropagation();
  $('rasterCards').onclick = (e) => { e.stopPropagation(); GAL.open ? closeGallery() : openGallery(); e.currentTarget.blur(); };
  $('cardGallery').querySelector('.galClose').onclick = closeGallery;
  window.addEventListener('resize', () => { if (GAL.open) placeGallery(); });
  $('rasterClear').onclick = (e) => { e.stopPropagation(); RS.tags.clear(); RS.onlyTagged = false; saveTags(); redraw(); e.currentTarget.blur(); };
  // p buttons: show / hide a strip's controls (hidden by default; remembered per strip)
  for (const b of document.querySelectorAll('.ptog')) {
    const head = b.closest('.head'), k = `swvp_ctrls_${b.dataset.strip}`;
    const set = (on) => { head.classList.toggle('ctrlsOpen', on); b.classList.toggle('on', on); localStorage.setItem(k, on ? '1' : '0'); };
    set(localStorage.getItem(k) === '1');
    b.onpointerdown = (e) => e.stopPropagation();
    b.onclick = (e) => { e.stopPropagation(); set(!head.classList.contains('ctrlsOpen')); b.blur(); };
  }
  const dw = $('decWin');
  dw.value = String(DW.ms);
  dw.onpointerdown = (e) => e.stopPropagation(); dw.onclick = (e) => e.stopPropagation();
  dw.onchange = (e) => { setDecodeWindow(+e.target.value); e.target.blur(); };
  if (DW.ms !== 20) setDecodeWindow(DW.ms, false);
  const ps = $('probeSel');
  if (PR.map && ps) {
    ps.innerHTML = PR.opts.map((o) => `<option value="${o}">${o === 'all' ? 'probe: all' : `${o} (${probeUnits(o).size} cells)`}</option>`).join('');
    ps.value = PR.sel; ps.style.display = '';
    ps.onpointerdown = (e) => e.stopPropagation(); ps.onclick = (e) => e.stopPropagation();
    ps.onchange = (e) => { setProbe(e.target.value); e.target.blur(); };
  }
  const vr = $('validRule');
  vr.value = DS.valid;
  vr.onpointerdown = (e) => e.stopPropagation(); vr.onclick = (e) => e.stopPropagation();
  vr.onchange = (e) => { DS.valid = e.target.value; localStorage.setItem('swvp_validRule', DS.valid); applyDecodeSubset(true); e.target.blur(); };
  const ds = $('decodeSubset');
  ds.value = DS.mode;
  ds.onpointerdown = (e) => e.stopPropagation(); ds.onclick = (e) => e.stopPropagation();
  ds.onchange = (e) => { DS.mode = e.target.value; localStorage.setItem('swvp_decodeSubset', DS.mode); applyDecodeSubset(true); e.target.blur(); };
  if (DS.mode !== 'all') queueMicrotask(() => applyDecodeSubset(true));
  const ff = $('rasterFields');
  if (FLD) {
    const segs = fieldNames().map((n, k) => `<option value="1:${k}">stable field on ${n}</option>`).join('');
    ff.innerHTML = '<option value="all">all cells</option><option value="1:any">stable field (any map)</option>' + segs +
      '<option value="2:any">unstable field (any map)</option><option value="12:any">stable or unstable field</option>';
    ff.value = RS.fieldFilter; if (ff.value !== RS.fieldFilter) { RS.fieldFilter = 'all'; ff.value = 'all'; }
    ff.onpointerdown = (e) => e.stopPropagation(); ff.onclick = (e) => e.stopPropagation();
    ff.onchange = (e) => { RS.fieldFilter = e.target.value; localStorage.setItem('swvp_fieldFilter', RS.fieldFilter); RS.scroll = 0; saveTags(); redraw(); e.target.blur(); };
  } else ff.style.display = 'none';
  saveTags();
  rowSel.onchange = (e) => { RS.rowPx = +e.target.value; localStorage.setItem('swvp_rowPx', RS.rowPx); redraw(); e.target.blur(); };
  cv.addEventListener('pointermove', (e) => {
    if (RS.drag) return;
    const hit = rasterRowAt(e.clientY);
    const u = hit ? hit.unit : -1;
    if (u !== RS.hover) { RS.hover = u; redraw(); }
    if (u >= 0 && !e.buttons && FLD && M.maps2d) { tip.style.display = 'none'; showMiniCard(u, e); return; }
    hideMiniCard();
    if (u >= 0 && !e.buttons) {
      tip.textContent = rasterHoverText(u); tip.style.display = 'block';
      tip.style.left = `${Math.min(window.innerWidth - tip.offsetWidth - 8, e.clientX + 14)}px`; tip.style.top = `${e.clientY + 16}px`;
    } else tip.style.display = 'none';
  });
  cv.addEventListener('pointerleave', () => { RS.hover = -1; tip.style.display = 'none'; hideMiniCard(); redraw(); });
  cv.addEventListener('wheel', (e) => {                              // scroll rows when they don't all fit
    if (!RS.rowPx) return;
    e.preventDefault(); RS.scroll += Math.sign(e.deltaY) * Math.max(1, Math.round(Math.abs(e.deltaY) / 20)); redraw();
  }, { passive: false });
}
/** S (or the menu): order units by the time of their firing PEAK inside the reticle, earliest at the BOTTOM.
 *  Peak = the spike with the highest local density (Gaussian, sigma 10 ms, over that unit's spikes in the window);
 *  ties -> earliest. Units with no spikes in the window go to the bottom (default order among themselves).
 *  A snapshot: the order stays until S is pressed again. */
function sortByReticleLatency() {
  const { jA, jB } = reticle(), t0 = binT(jA), t1 = binT(jB + 1);
  const s0 = t0 * M.srateSpike, s1 = t1 * M.srateSpike, sp = D.spikes, sig = 0.010 * M.srateSpike;
  const peak = new Float64Array(M.nUnits).fill(Infinity);
  for (let u = 0; u < M.nUnits; u++) {
    let a = M.unitOffsets[u], e = M.unitOffsets[u + 1];
    while (a < e) { const m = (a + e) >>> 1; if (sp[m] < s0) a = m + 1; else e = m; }
    let b = a; while (b < M.unitOffsets[u + 1] && sp[b] < s1) b++;
    let best = -1, bestT = Infinity;
    for (let i = a; i < b; i++) {                                    // density at each spike (O(k^2), k is small)
      let d = 0;
      for (let q = a; q < b; q++) { const x = (sp[q] - sp[i]) / sig; if (x > -4 && x < 4) d += Math.exp(-0.5 * x * x); }
      if (d > best + 1e-9) { best = d; bestT = sp[i]; }
    }
    peak[u] = bestT;
  }
  // rows top -> bottom: LATEST peak at the top ... EARLIEST at the bottom (like the decoder: time runs upward along a
  // forward sequence), then the units silent in the window at the very bottom (as no-field cells in the peak sort)
  const fires = (u) => Number.isFinite(peak[u]);
  const order = Array.from({ length: M.nUnits }, (_, u) => u)
    .sort((a, b) => (fires(b) - fires(a)) || (fires(a) ? peak[b] - peak[a] : 0) || b - a);
  RS.latency = order; localStorage.setItem('swvp_latencyOrder', JSON.stringify(order));
  RS.sort = 'latency'; localStorage.setItem('swvp_rasterSort', 'latency'); $('rasterSort').value = 'latency';
  RS.orderKey = String(Date.now()); RS.scroll = 0; redraw();
  const nFire = [...peak].filter(Number.isFinite).length;
  flashStatus(`sorted by firing peak in the reticle (${Math.round((t1 - t0) * 1000)} ms): ${nFire} cells fire, earliest at the bottom`);
}

/** T / Shift+T: tag the units with >= 1 spike inside the reticle (exactly the black box: left edge to right edge),
 *  only among the cells the field filter shows (all cells when the filter is off).
 *  replace = true clears the existing tags first. Returns the number of units found. */
function tagReticleCells(replace) {
  const { jA, jB } = reticle(), t0 = binT(jA), t1 = binT(jB + 1);
  const s0 = t0 * M.srateSpike, s1 = t1 * M.srateSpike, sp = D.spikes;
  if (replace) RS.tags.clear();
  const filtered = !!(FLD && RS.fieldFilter !== 'all');             // only cells the field filter shows (as all / invert)
  let n = 0;
  for (let u = 0; u < M.nUnits; u++) {
    if (filtered && !passesFieldFilter(u)) continue;
    let a = M.unitOffsets[u], e = M.unitOffsets[u + 1];
    while (a < e) { const m = (a + e) >>> 1; if (sp[m] < s0) a = m + 1; else e = m; }   // first spike >= s0
    if (a < M.unitOffsets[u + 1] && sp[a] < s1) { RS.tags.add(u); n++; }
  }
  saveTags(); redraw();
  flashStatus(`${replace ? 'tagged' : 'added'} ${n} cells firing in the reticle (${Math.round((t1 - t0) * 1000)} ms)` +
    (filtered ? ' within the field filter' : '') +
    (replace ? '' : ` · ${RS.tags.size} tagged in all`));
  return n;
}
let flashTimer = null;
function flashStatus(msg) {                                         // short message in the toolbar's status spot
  clearTimeout(flashTimer); statusText_flash = msg; redraw();
  flashTimer = setTimeout(() => { statusText_flash = ''; redraw(); }, 3500);
}
let statusText_flash = '';
/** status text; parts wrapped in **…** are shown bold and black (e.g. the SWR source after E) */
function setStatusText(el, txt) {
  if (el._txt === txt) return; el._txt = txt;
  if (!txt.includes('**')) { el.textContent = txt; return; }
  el.textContent = '';
  txt.split('**').forEach((part, i) => {
    if (!part) return;
    if (i % 2) { const b = document.createElement('b'); b.style.color = '#000'; b.textContent = part; el.appendChild(b); }
    else el.appendChild(document.createTextNode(part));
  });
}

/** "go to" box in the top bar: seconds, m:ss(.s), h:mm:ss, or a range a–b (goes to its middle) */
function parseGotoTime(txt) {
  const one = (u) => {
    const p = u.trim().split(':').map(Number);
    if (!p.length || p.some((v) => !Number.isFinite(v))) return NaN;
    return p.reduce((a, v) => a * 60 + v, 0);
  };
  const parts = txt.replace(/s\b/g, '').split(/\s*(?:–|—|to|-(?=\s*\d))\s*/).filter((x) => x.trim() !== '');
  if (parts.length === 2) { const a = one(parts[0]), b = one(parts[1]); return Number.isFinite(a) && Number.isFinite(b) ? (a + b) / 2 : NaN; }
  return parts.length === 1 ? one(parts[0]) : NaN;
}
function initGoto() {
  const box = $('gotoT'), btn = $('gotoBtn');
  const go = () => {
    const t = parseGotoTime(box.value);
    if (!Number.isFinite(t) || t < 0 || t > M.durationSec) { flashStatus(`can't read "${box.value}" as a time in 0–${M.durationSec.toFixed(0)} s`); return; }
    unlock(); st.t = clampT(t); ensureRange(true); redraw(); flashStatus(`went to **${t.toFixed(2)} s**`); box.blur();
  };
  box.onkeydown = (e) => { if (e.key === 'Enter') { e.preventDefault(); go(); } };
  btn.onclick = (e) => { go(); e.currentTarget.blur(); };
}


/** ⌘-click toggles a row's tag; ⌘-drag paints the same state over the rows it crosses */
function rasterTagAt(e, start) {
  const hit = rasterRowAt(e.clientY); if (!hit) return;
  if (start) RS.tagPaint = !RS.tags.has(hit.unit);
  if (RS.tagPaint) RS.tags.add(hit.unit); else RS.tags.delete(hit.unit);
  saveTags(); redraw();
}
/** switch to custom mode with the given order (top to bottom) */
function setCustom(order) {
  RS.custom = order.slice(); localStorage.setItem('swvp_customOrder', JSON.stringify(RS.custom));
  RS.sort = 'custom'; localStorage.setItem('swvp_rasterSort', 'custom'); $('rasterSort').value = 'custom';
  RS.orderKey = String(Date.now());
}
/** Option-drag on the raster: move one row (called from the strip pointer handlers) */
function rasterDragStart(e) {
  const hit = rasterRowAt(e.clientY); if (!hit) return false;
  RS.drag = { unit: hit.unit, insert: hit.row }; $('tip').style.display = 'none'; redraw(); return true;
}
function rasterDragMove(e) {
  const cv = $('rasterCv'), r = cv.getBoundingClientRect(), { rowH, first, nVis } = rasterGeom(cv.height);
  RS.drag.insert = Math.max(0, Math.min(visibleOrder().length, first + Math.round(((e.clientY - r.top) * dpr) / rowH)));
  if (RS.rowPx && (e.clientY < r.top + 10 || e.clientY > r.bottom - 10)) RS.scroll += e.clientY < r.top + 10 ? -1 : 1;   // auto-scroll
  void nVis; redraw();
}
function rasterDragEnd() {
  // positions are in the VISIBLE list; translate to the full order: insert before the visible unit at the drop spot
  const vis = visibleOrder(), full = rasterOrder().slice(), u = RS.drag.unit;
  const before = vis.filter((x) => x !== u)[RS.drag.insert - (vis.indexOf(u) < RS.drag.insert ? 1 : 0)];
  full.splice(full.indexOf(u), 1);
  if (before === undefined) { const lastVis = vis.filter((x) => x !== u).pop(); full.splice(lastVis === undefined ? full.length : full.indexOf(lastVis) + 1, 0, u); }
  else full.splice(full.indexOf(before), 0, u);
  setCustom(full); RS.drag = null; redraw();
}

function traceLayer(cvId, key, getY, n, i0, tOf, yScale, color, zeroY) {
  const { ctx, W, H } = layered(cvId, key, (b, W, H) => {
    if (zeroY) { b.strokeStyle = '#e3e3e6'; b.lineWidth = dpr; b.beginPath(); b.moveTo(0, zeroY(H)); b.lineTo(W, zeroY(H)); b.stroke(); }
    b.strokeStyle = color; b.lineJoin = 'round'; b.beginPath();
    const iStart = Math.max(0, i0);
    const iEnd = Math.min(n - 1, iStart + Math.ceil((st.ctxLen + 1) / Math.max(1e-6, tOf(iStart + 1) - tOf(iStart))));
    if (iEnd - iStart <= W * 2) {
      b.lineWidth = 1.25 * dpr;                                    // sparse: plain connected line
      let started = false;
      for (let i = iStart; i <= iEnd; i++) {
        const v = getY(i);
        if (!Number.isFinite(v)) { started = false; continue; }
        const px = xCtx(tOf(i), W), py = yScale(v, H);
        if (!started) { b.moveTo(px, py); started = true; } else b.lineTo(px, py);
      }
    } else {
      b.lineWidth = Math.max(1, dpr);                              // dense: joined per-pixel min/max envelope
      const lo = new Float64Array(W).fill(Infinity), hi = new Float64Array(W).fill(-Infinity);
      for (let i = iStart; i <= iEnd; i++) {
        const v = getY(i), px = Math.floor(xCtx(tOf(i), W));
        if (!Number.isFinite(v) || px < 0 || px >= W) continue;
        if (v < lo[px]) lo[px] = v; if (v > hi[px]) hi[px] = v;
      }
      let pLo = null, pHi = null;
      for (let px = 0; px < W; px++) {
        if (lo[px] === Infinity) { pLo = pHi = null; continue; }
        const a = pHi === null ? lo[px] : Math.min(lo[px], pHi), c = pLo === null ? hi[px] : Math.max(hi[px], pLo);
        b.moveTo(px + 0.5, yScale(a, H)); b.lineTo(px + 0.5, yScale(c, H));
        pLo = lo[px]; pHi = hi[px];
      }
    }
    b.stroke();
  });
  drawReticle(ctx, W, H);
}

function drawMua() {
  const { ctx, W, H } = layered('muaCv', `${st.c0}|${st.ctxLen}`, (b, W, H) => {
    const jA = binOf(st.c0), jB = binOf(st.c0 + st.ctxLen), n = Math.max(1, jB - jA);
    const y = (v) => H - 2 * dpr - Math.min(1, v / muaMax) * (H - 4 * dpr);
    b.strokeStyle = '#333'; b.lineJoin = 'round';
    if (n <= W * 1.5) {
      // zoomed in (< ~1.5 bins per pixel): a connected line through every bin, thicker
      b.lineWidth = 1.5 * dpr; b.beginPath();
      for (let j = jA; j <= jB; j++) {
        const px = xCtx(binT(j), W), py = y(muaAt(j));
        if (j === jA) b.moveTo(px, py); else b.lineTo(px, py);
      }
      b.stroke();
    } else {
      // dense: per-pixel min/max, each column joined to its neighbor so the trace stays continuous
      b.lineWidth = Math.max(1, dpr); b.beginPath();
      let pLo = null, pHi = null;
      for (let px = 0; px < W; px++) {
        const j0 = jA + Math.floor((px * n) / W), j1 = Math.max(j0 + 1, jA + Math.floor(((px + 1) * n) / W));
        let lo = Infinity, hi = -Infinity;
        for (let j = j0; j < j1; j++) { const v = muaAt(j); if (v < lo) lo = v; if (v > hi) hi = v; }
        const a = pHi === null ? lo : Math.min(lo, pHi), c = pLo === null ? hi : Math.max(hi, pLo);
        b.moveTo(px + 0.5, y(a) + 0.5); b.lineTo(px + 0.5, y(c) - 0.5);
        pLo = lo; pHi = hi;
      }
      b.stroke();
    }
  });
  drawReticle(ctx, W, H);
}

function drawLfp() {
  traceLayer('lfpCv', `${st.c0}|${st.ctxLen}`, (i) => D.eeg[i], D.eeg.length, eegIdx(st.c0) - 1, (i) => (i + 1) / M.eegHz,
    (v, H) => H / 2 - (v / eegScale) * (H / 2), '#364fc7', (H) => H / 2);
}

function drawSpeed() {
  traceLayer('speedCv', `${st.c0}|${st.ctxLen}`, (i) => D.speed[i], D.speed.length, trackIdx(st.c0) - 1, trackTime,
    (v, H) => H - 3 * dpr - Math.min(1, v / speedMax) * (H - 6 * dpr), '#5c5c66', (H) => H - 3 * dpr);
}

function drawLinFull() {
  const clim = st.clim;
  const thOn = st.theta && !!D.thTr && (0.12 / st.ctxLen) * $('linCv').width >= 3 * dpr;   // cycles visible
  const key = `${st.c0}|${st.ctxLen}|${st.mapMode}|${st.perMap ? 'seg' : 'joint'}|${lay().key}|${thOn ? st.thetaColor + st.histCmap : ''}`;
  const { ctx, W, H } = layeredAsync('linCv', key, `decoding ${rangeLabel()}`, (b, W, H) => {
    // column-by-column: max over the bins in each pixel column, colored as it goes (Wheel at the bottom)
    const nPos = lay().nPos, lut = COLORMAPS.invbone;
    const jA = binOf(st.c0), jB = binOf(st.c0 + st.ctxLen), nB = Math.max(1, jB - jA), cols = Math.max(1, Math.min(nB, W));
    const img = new Float32Array(cols * nPos), own = thOn ? new Int32Array(cols * nPos).fill(-1) : null;   // bin shown per pixel
    const id = new ImageData(cols, nPos);
    id.data.fill(255);
    const small = new OffscreenCanvas(cols, nPos), sctx = small.getContext('2d');
    let c = 0, vmax = 0;
    const colorCol = (cc, cl) => {
      for (let q = 0; q < nPos; q++) {
        const i = q * cols + cc, o = i * 4;
        const tc = own && own[i] >= 0 ? thetaRGB(own[i]) : null;   // theta: white -> the bin's theta color
        if (tc) {
          const f = Math.min(1, Math.max(0, img[i] / cl));
          id.data[o] = 255 - f * (255 - tc[0]); id.data[o + 1] = 255 - f * (255 - tc[1]); id.data[o + 2] = 255 - f * (255 - tc[2]);
          continue;
        }
        const li = Math.min(255, Math.max(0, Math.round((img[i] / cl) * 255))) * 3;
        id.data[o] = lut[li]; id.data[o + 1] = lut[li + 1]; id.data[o + 2] = lut[li + 2];
      }
    };
    const paintAll = () => {
      sctx.putImageData(id, 0, 0);
      b.clearRect(0, 0, W, H);
      b.imageSmoothingEnabled = false;
      const x0 = xCtx(binT(jA), W);
      b.drawImage(small, x0, 0, xCtx(binT(jA + nB), W) - x0, H);
      drawSegLines(b, 0, W, H, false);
      b.font = font(10); b.textAlign = 'right'; b.textBaseline = 'middle';
      const { segBounds: sb, segNames } = lay();
      segNames.forEach((nm, i) => {
        const y = H - (((sb[i] + sb[i + 1]) / 2) / nPos) * H;
        b.fillStyle = 'rgba(255,255,255,.8)'; b.fillRect(W - 42 * dpr, y - 6 * dpr, 38 * dpr, 12 * dpr);
        b.fillStyle = '#333'; b.fillText(nm, W - 6 * dpr, y);
      });
    };
    const setLabel = (cl) => {
      $('linLabel').textContent = `linear decode${st.mapMode === 'cv' ? ' · CV' : ''}${st.perMap ? ' · per-map' : ''}${nWheelRings(lay()) === 3 ? ' · 3 wheels' : ''}${isBidir(lay()) ? ' · 3 arms (in + out)' : ''}${DW.ms !== 20 ? ` · ${DW.ms} ms window` : ''}`;
      $('linInfo').dataset.tip = `Linear decode (Poisson Bayes, 20 ms window, 5 ms step) with ${st.mapMode === 'all' ? 'all-lap maps' :
        '2-fold cross-validated maps (alternating 4-lap blocks)'}${st.perMap ? ', PER-MAP: each segment decoded on its own maps and normalized alone (MATLAB I key)' : ''}. Wheel at the bottom, R-in at the top. ` +
        `Colors white→black for posterior 0–${clim === 'auto' ? cl.toFixed(2) + ' (auto)' : clim}. ` +
        `Blank bins: fewer than ${minActive()} active units${DS.valid === 'auto' ? ' (auto: 4 with all cells, 1 with a subset)' : ''} or peak below ${PEAK_THRESH}.` +
        (cols < nB ? ` Zoomed out: ${(nB / cols).toFixed(0)} bins per pixel, the maximum is shown.` : '');
    };
    return {
      step() {
        if (c < cols) {
          const b0 = jA + Math.floor((c * nB) / cols), b1 = Math.max(b0 + 1, jA + Math.floor(((c + 1) * nB) / cols));
          for (let j = b0; j < b1; j++) {
            const r = binRow(j);
            if (!r || Number.isNaN(r.post[0]) || !r.valid) continue;
            for (let p = 0; p < nPos; p++) {
              const v = r.post[p], o = (nPos - 1 - p) * cols + c;
              if (v > img[o]) { img[o] = v; if (own) own[o] = j; }
              if (v > vmax) vmax = v;
            }
          }
          colorCol(c, clim === 'auto' ? Math.max(vmax, 1e-6) : clim);
          c++;
        }
        return c / cols;
      },
      paint: paintAll,
      finish() {
        const cl = clim === 'auto' ? Math.max(vmax, 1e-6) : clim;
        if (clim === 'auto') { for (let cc = 0; cc < cols; cc++) colorCol(cc, cl); paintAll(); }
        setLabel(cl);
      },
    };
  });
  drawReticle(ctx, W, H);
}

function drawAxis() {
  const cv = $('axisCv'); fit(cv);
  const ctx = cv.getContext('2d'), W = cv.width, H = cv.height;
  ctx.clearRect(0, 0, W, H);
  ctx.strokeStyle = '#555'; ctx.fillStyle = '#333'; ctx.lineWidth = Math.max(1, dpr);
  ctx.font = font(10); ctx.textAlign = 'center'; ctx.textBaseline = 'bottom';
  ctx.beginPath();
  forEachTick(W, (t, x, step) => {
    ctx.moveTo(Math.round(x) + 0.5, 0); ctx.lineTo(Math.round(x) + 0.5, 6 * dpr);
    ctx.fillText(fmtTick(t, step), Math.min(W - 24 * dpr, Math.max(24 * dpr, x)), H - 1 * dpr);
  });
  ctx.stroke();
  const xc = xCtx(st.t, W);                                        // reticle center marker
  ctx.fillStyle = '#d6336c'; ctx.beginPath();
  ctx.moveTo(xc - 5 * dpr, 0); ctx.lineTo(xc + 5 * dpr, 0); ctx.lineTo(xc, 7 * dpr); ctx.closePath(); ctx.fill();
}

// ------------------------------------------------------------------ top panels
/** v10 history coloring of the zoom panel: each time column = its time color (same colormap as the 2D
 *  history), intensity = posterior / boost (60th percentile of the window's positive values, at least 0.3 × max),
 *  on a 0.82 gray background; invalid bins stay gray. Wheel at the bottom. */
function zoomHistoryImage(jA, n, theta = false) {
  const nPos = lay().nPos, lut = COLORMAPS[st.histCmap];
  const rows = [], vals = [];
  let maxP = 0;
  for (let k = 0; k < n; k++) {
    const r = binRow(jA + k);
    const ok = r && r.valid && !Number.isNaN(r.post[0]);
    rows.push(ok ? r.post : null);
    if (ok) for (let p = 0; p < nPos; p++) { const v = r.post[p]; if (v > 0) { vals.push(v); if (v > maxP) maxP = v; } }
  }
  let boost = maxP > 0 ? maxP : 1;
  if (vals.length > 10) {
    vals.sort((a, b) => a - b);
    boost = Math.max(vals[Math.round(vals.length * 0.6) - 1], maxP * 0.3);
  }
  const bg = 0.82 * 255, id = new ImageData(n, nPos);
  for (let k = 0; k < n; k++) {
    const li = Math.round((k / Math.max(1, n - 1)) * 255) * 3;
    const tc = theta ? (thetaRGB(jA + k) || [70, 70, 70]) : [lut[li], lut[li + 1], lut[li + 2]];   // no cycle: dark gray
    for (let p = 0; p < nPos; p++) {
      const f = rows[k] ? Math.max(0, Math.min(1, rows[k][p] / boost)) : 0;
      const o = ((nPos - 1 - p) * n + k) * 4;
      id.data[o] = bg - f * (bg - tc[0]); id.data[o + 1] = bg - f * (bg - tc[1]); id.data[o + 2] = bg - f * (bg - tc[2]);
      id.data[o + 3] = 255;
    }
  }
  const off = new OffscreenCanvas(n, nPos);
  off.getContext('2d').putImageData(id, 0, 0);
  return off;
}

function drawZoom() {
  const cv = $('zoomCv'); fit(cv);
  const ctx = cv.getContext('2d'), W = cv.width, H = cv.height;
  ctx.clearRect(0, 0, W, H);
  ctx.font = font(10);                                                          // left margin fits the longest segment label
  const padL = Math.max(40 * dpr, Math.max(...lay().segNames.map((nm) => ctx.measureText(nm).width)) + 8 * dpr);
  const padT = 28 * dpr, padB = 18 * dpr, padR = 46 * dpr;                     // right margin holds the colorbar (with breathing room)
  const pw = W - padL - padR, ph = H - padT - padB;
  const { jA, jB, jc } = reticle(), n = jB - jA + 1;
  ctx.imageSmoothingEnabled = false;
  let barLut, barTop, barBot;
  const thetaOn = st.theta && !!D.thTr;
  if (thetaOn) {
    ctx.drawImage(zoomHistoryImage(jA, n, true), padL, padT, pw, ph);
  } else if (st.histMode) {
    ctx.drawImage(zoomHistoryImage(jA, n), padL, padT, pw, ph);
    barLut = COLORMAPS[st.histCmap]; barTop = `+${(jB - jc) * 5}`; barBot = `${(jA - jc) * 5}`;   // time in the reticle, ms
  } else {
    const im = posteriorImage(jA, jB + 1, pw, st.clim, COLORMAPS.invbone, true);
    ctx.drawImage(im.off, padL, padT, pw, ph);
    barLut = COLORMAPS.invbone; barTop = String(st.clim); barBot = '0';   // MATLAB fixedCLim [0 0.1]
  }
  // colorbar (right edge): instant = posterior 0..color max (white->black); range = time within the reticle
  if (thetaOn) drawThetaLegend(ctx, W - padR + 30 * dpr, padT, 10 * dpr, Math.min(ph * 0.45, 130 * dpr));
  else {
    const bx = W - padR + 14 * dpr, bw = 10 * dpr, bh = Math.min(ph * 0.45, 130 * dpr), by = padT;
    for (let k = 0; k < bh; k++) {
      const li = Math.round((1 - k / bh) * 255) * 3;
      ctx.fillStyle = `rgb(${barLut[li]},${barLut[li + 1]},${barLut[li + 2]})`; ctx.fillRect(bx, by + k, bw, 1);
    }
    ctx.strokeStyle = '#555'; ctx.lineWidth = dpr; ctx.strokeRect(bx, by, bw, bh);
    ctx.fillStyle = '#333'; ctx.font = font(9); ctx.textAlign = 'left';
    ctx.textBaseline = 'top'; ctx.fillText(barTop, bx + bw + 2 * dpr, by);
    ctx.textBaseline = 'bottom'; ctx.fillText(barBot, bx + bw + 2 * dpr, by + bh);
    ctx.textAlign = 'center'; ctx.textBaseline = 'bottom';
    ctx.fillText(st.histMode ? 'ms' : 'prob', bx + bw / 2 + 6 * dpr, by - 2 * dpr);
  }
  ctx.strokeStyle = '#999'; ctx.lineWidth = dpr; ctx.strokeRect(padL, padT, pw, ph);
  ctx.save(); ctx.translate(0, padT); drawSegLines(ctx, padL, pw, ph, true); ctx.restore();
  const xOfBin = (j) => padL + ((j - jA + 0.5) / n) * pw;

  // true position (magenta squares, as v10's track markers) — only when R is on (off at start)
  const nPos = lay().nPos;
  const yOfPos = (p) => padT + ph - ((p + 0.5) / nPos) * ph;
  ctx.strokeStyle = '#c000c0'; ctx.lineWidth = dpr;
  if (st.trail) for (let i = trackIdx(binT(jA)); i <= trackIdx(binT(jB)); i++) {
    const pIdx = truePosIndex(i);
    if (pIdx < 0) continue;
    const x = padL + ((trackTime(i) - binT(jA)) / (binT(jB + 1) - binT(jA))) * pw, y = yOfPos(pIdx);
    ctx.strokeRect(x - 2 * dpr, y - 2 * dpr, 4 * dpr, 4 * dpr);
  }
  // center line + ms ticks
  ctx.strokeStyle = '#888'; ctx.setLineDash([2 * dpr, 2 * dpr]);
  ctx.beginPath(); ctx.moveTo(xOfBin(jc), padT); ctx.lineTo(xOfBin(jc), padT + ph); ctx.stroke(); ctx.setLineDash([]);
  ctx.fillStyle = '#555'; ctx.font = font(9); ctx.textAlign = 'center'; ctx.textBaseline = 'top';
  const rel = (j) => { const v = (j - jc) * 5; return `${v > 0 ? '+' : ''}${v}`; };   // ms relative to the cursor
  ctx.fillText(rel(jA), xOfBin(jA) + 8 * dpr, padT + ph + 3 * dpr);
  if (jc - jA > n * 0.18 && jB - jc > n * 0.18) ctx.fillText('0', xOfBin(jc), padT + ph + 3 * dpr);   // skip if it would collide with an edge label
  ctx.fillText(rel(jB), xOfBin(jB) - 8 * dpr, padT + ph + 3 * dpr);
}

// ---- 2D panel geometry. Two backgrounds share one API, so both panels draw the same way:
//   drawBg(ctx) · fillCell(ctx, p) · cellCenter(p) · ratXY(k) (track sample k) · dotR
// 'grid'  (v10 layout): map grid transposed — trackY horizontal, trackX upward, so arms point up.
// 'video' : the current behavior frame (rot90, as v10), with every decode cell drawn as its WARPED quad and the
//           rat at its WARPED position; both come from MATLAB (swv_exportWarp: v10's tformRev pipeline).
const videoReady = () => !!(M.video?.available && M.warp && $('video').readyState >= 2);


function gridGeom(W, H) {
  const [nR, nC] = M.maps2d.dims;
  const pad = 10 * dpr, top = 18 * dpr;
  const s = Math.min((W - 2 * pad) / nR, (H - top - pad) / nC);
  const ox = (W - s * nR) / 2, oy = top + (H - top - pad - s * nC) / 2;
  const { cropOffset, divXY } = M.maps2d;
  const cellXY = (idx) => [ox + (idx % nR) * s, oy + (nC - 1 - Math.floor(idx / nR)) * s];   // top-left of cell
  return {
    dotR: Math.max(5 * dpr, 1.4 * s),
    drawBg(ctx) {
      ctx.fillStyle = 'rgb(242,242,242)'; ctx.fillRect(ox, oy, s * nR, s * nC);   // v10: 0.95
      ctx.fillStyle = 'rgb(153,153,153)';                                           // v10: visited 0.6
      for (let i = 0; i < bgMask2d.length; i++) if (bgMask2d[i]) { const [x, y] = cellXY(i); ctx.fillRect(x, y, s + 0.5, s + 0.5); }
    },
    fillCell(ctx, p) { const [x, y] = cellXY(p); ctx.fillRect(x, y, s + 0.5, s + 0.5); },
    cellCenter(p) { const [x, y] = cellXY(p); return [x + s / 2, y + s / 2]; },
    ratXY(k) {
      if (!(D.tx[k] > 0) || !(D.ty[k] > 0)) return null;
      return [ox + (D.ty[k] / divXY - cropOffset[0]) * s, oy + (nC - (D.tx[k] / divXY - cropOffset[1])) * s];
    },
  };
}

function videoGeom(W, H) {
  const [nR] = M.maps2d.dims, iw = M.warp.imgW, ih = M.warp.imgH;
  const pad = 6 * dpr, top = 18 * dpr;
  const s = Math.min((W - 2 * pad) / iw, (H - top - pad) / ih);
  const ox = (W - s * iw) / 2, oy = top + (H - top - pad - s * ih) / 2;
  const v2c = (vx, vy) => [ox + (vx - 0.5) * s, oy + (vy - 0.5) * s];      // 1-based video pixel -> canvas
  const R = nR + 1;                                                          // corners per grid column
  const corners = (p) => {
    const r = p % nR, c = Math.floor(p / nR);
    return [c * R + r, c * R + r + 1, (c + 1) * R + r + 1, (c + 1) * R + r].map((q) => v2c(D.gvx[q], D.gvy[q]));
  };
  return {
    dotR: 6 * dpr,
    drawBg(ctx) {
      ctx.fillStyle = '#111'; ctx.fillRect(ox, oy, s * iw, s * ih);
      ctx.drawImage($('video'), 0, 0, iw, ih, ox, oy, s * iw, s * ih);       // crop the MP4's padding column
    },
    fillCell(ctx, p) {
      const q = corners(p);
      ctx.beginPath(); ctx.moveTo(q[0][0], q[0][1]);
      for (let i = 1; i < 4; i++) ctx.lineTo(q[i][0], q[i][1]);
      ctx.closePath(); ctx.fill();
    },
    cellCenter(p) {
      const q = corners(p);
      return [(q[0][0] + q[1][0] + q[2][0] + q[3][0]) / 4, (q[0][1] + q[1][1] + q[2][1] + q[3][1]) / 4];
    },
    ratXY(k) { return Number.isFinite(D.tvx[k]) ? v2c(D.tvx[k], D.tvy[k]) : null; },
  };
}

/** magenta box on the true position; with withPath and R on, also a thin magenta line tracing the tracking over
 *  EXACTLY the reticle's time span (first bin .. end of last bin), matching what the window shows */
function drawRat(ctx, g, withPath = false) {
  const i = trackIdx(st.t);
  if (withPath && st.trail) {
    const { jA, jB } = reticle();
    ctx.strokeStyle = 'rgba(192,0,192,.85)'; ctx.lineWidth = 1.5 * dpr; ctx.lineJoin = 'round'; ctx.beginPath();
    let started = false;
    for (let k = trackIdx(binT(jA)); k <= trackIdx(binT(jB + 1)); k++) {
      const xy = g.ratXY(k);
      if (!xy) { started = false; continue; }
      if (!started) { ctx.moveTo(xy[0], xy[1]); started = true; } else ctx.lineTo(xy[0], xy[1]);
    }
    ctx.stroke();
  }
  const xy = g.ratXY(i);
  if (xy) {                                              // magenta square on the true position (v10 scat2DTrk)
    const m = 6 * dpr;
    ctx.strokeStyle = '#ff2bff'; ctx.lineWidth = 2.5 * dpr; ctx.strokeRect(xy[0] - m, xy[1] - m, 2 * m, 2 * m);
  }
}

function drawTimeColorbar(ctx, W, top, H, lut) {
  const bx = W - 14 * dpr, bh = Math.min(120 * dpr, H * 0.4), by = top + 4 * dpr;
  for (let i = 0; i < bh; i++) {
    const li = Math.round((1 - i / bh) * 255) * 3;
    ctx.fillStyle = `rgb(${lut[li]},${lut[li + 1]},${lut[li + 2]})`; ctx.fillRect(bx, by + i, 8 * dpr, 1);
  }
  // labels = the window's actual span relative to the cursor (when LOCKED the window is not centered on it)
  const { jA, jB, jc } = reticle(), ms = (j) => `${j > jc ? '+' : ''}${(j - jc) * 5}ms`;
  ctx.fillStyle = '#555'; ctx.font = font(9); ctx.textAlign = 'right'; ctx.textBaseline = 'middle';
  ctx.fillText(ms(jB), bx - 2 * dpr, by + 4 * dpr);
  ctx.fillText(ms(jA), bx - 2 * dpr, by + bh - 4 * dpr);
}

/** colorbar for instant mode: posterior per 2D cell, hot 0..max; cells <= MASK_THRESH not drawn */
function drawValueColorbar(ctx, W, top, H, lut, vmax, vmin = MASK_THRESH) {   // vmin = the window's draw cutoff
  const bx = W - 14 * dpr, bh = Math.min(120 * dpr, H * 0.4), by = top + 14 * dpr;
  for (let i = 0; i < bh; i++) {
    const li = Math.round((1 - i / bh) * 255) * 3;
    ctx.fillStyle = `rgb(${lut[li]},${lut[li + 1]},${lut[li + 2]})`; ctx.fillRect(bx, by + i, 8 * dpr, 1);
  }
  ctx.strokeStyle = '#999'; ctx.lineWidth = dpr; ctx.strokeRect(bx, by, 8 * dpr, bh);
  ctx.fillStyle = '#555'; ctx.font = font(9); ctx.textAlign = 'right'; ctx.textBaseline = 'middle';
  ctx.fillText(`≥${vmax}`, bx - 2 * dpr, by + 3 * dpr);
  ctx.fillText(`${vmax / 2}`, bx - 2 * dpr, by + bh / 2);
  ctx.fillText(`${vmin}`, bx - 2 * dpr, by + bh - 3 * dpr);            // just the number (Brian: '(min)' was wordy)
  ctx.textAlign = 'right'; ctx.textBaseline = 'bottom'; ctx.fillText('prob', W - 3 * dpr, by - 2 * dpr);
}

/** common state for both 2D panels: reticle, wheel suppression, the 2D decode of the window */
function twoDState() {
  const { jA, jB, jc } = reticle(), n = jB - jA + 1;
  const suppressed = st.hideWheel && D.seg[trackIdx(st.t)] === 1;
  return { jA, jB, jc, n, suppressed, res: suppressed ? null : decode2dWindow(jA, n) };
}

// ------------------------------------------------------------------ zoom wheel (Brian 2026-12-02)
// The wheel maps as a pixelated RING of 80 blocks (125 ms bins, 10 s), time 0 at 12 o'clock, clockwise; Shift+W = three
// rings (wheel after L / C / R). Values = the JOINT linear posterior restricted to the wheel positions and renormalized
// over all rings together (= decoding with the wheel maps only; with 3 rings they share one probability, so the
// context shows too). Instant / range (O) and theta colors (Y) as zoom 2d. H on: decode shown only while the rat is
// on the wheel. Magenta box = the rat's true wheel bin (ring center when off the wheel).
let RAT_SPRITES = null;                                             // 4 pixel frames, made on first use
const WHEEL_CLIM = 0.3, WHEEL_THR = 0.04;   // blocks drawn above 0.04 (3x uniform for 1 ring, 10x for 3; 2D uses 0.01 of 3726 cells)
function wheelPost(j, nW) {                                         // renormalized wheel posterior of bin j, or null
  const r = binRow(j);
  if (!r || !r.valid || Number.isNaN(r.joint[0])) return null;
  let sum = 0; for (let p = 0; p < nW; p++) sum += r.joint[p];
  if (!(sum > 0)) return null;
  const v = new Float32Array(nW); for (let p = 0; p < nW; p++) v[p] = r.joint[p] / sum;
  return v;
}
function wheelGeom(W, H, nRings) {
  const nB = 80, top = 22 * dpr, k = nB / (2 * Math.PI);          // radius in block units: circumference = 80 blocks
  const D = 2 * k + 6;                                             // ring diameter + room outside for the D marker, in blocks
  const layouts = nRings === 1 ? [[[0.5, 0.5]], 1, 1] : null;
  let best = null;
  const tryL = (cs, cols, rows) => {
    const s = Math.min(W / (cols * D), (H - top) / (rows * (D + 1.2)));
    if (!best || s > best.s) best = { s, centers: cs.map(([cx, cy]) => [cx * W, top + cy * (H - top)]) };
  };
  if (layouts) tryL(...layouts);
  else {
    tryL([[1 / 6, 0.5], [0.5, 0.5], [5 / 6, 0.5]], 3, 1);           // row
    tryL([[0.5, 1 / 6], [0.5, 0.5], [0.5, 5 / 6]], 1, 3);           // column
    tryL([[0.25, 0.27], [0.75, 0.27], [0.5, 0.75]], 2, 2);          // triangle
  }
  const { s, centers } = best, R = k * s;
  // block b of ring r: angle from 12 o'clock, clockwise on screen (canvas y points down, so -PI/2 is up)
  const at = (r, b) => { const a = -Math.PI / 2 + ((b + 0.5) / nB) * 2 * Math.PI, [cx, cy] = centers[r]; return [cx + R * Math.cos(a), cy + R * Math.sin(a)]; };
  return { s, R, centers, nB, at, fill(ctx, r, b) { const [x, y] = at(r, b), z = s * 1.18; ctx.fillRect(x - z / 2, y - z / 2, z, z); } };
}
function drawWheelPanel(cvId = 'wheelCv', labelId = 'wheelLabel', name = 'zoom 2d wheel') {
  const cv = $(cvId); fit(cv);
  const ctx = cv.getContext('2d'), W = cv.width, H = cv.height;
  ctx.clearRect(0, 0, W, H); ctx.fillStyle = '#fff'; ctx.fillRect(0, 0, W, H);
  const ctx3 = nWheelRings(lay()) === 3, nRings = ctx3 ? 3 : 1, nW = 80 * nRings, g = wheelGeom(W, H, nRings);
  // base ring(s) + labels + 0 / 5 s marks
  ctx.fillStyle = 'rgb(153,153,153)';
  for (let r = 0; r < nRings; r++) for (let b = 0; b < 80; b++) g.fill(ctx, r, b);
  ctx.font = font(10); ctx.textAlign = 'center'; ctx.textBaseline = 'middle';
  for (let r = 0; r < nRings; r++) {
    const [cx, cy] = g.centers[r];
    ctx.fillStyle = '#333'; ctx.font = `600 ${11 * dpr}px -apple-system, sans-serif`;
    ctx.fillText(ctx3 ? ['WL', 'WC', 'WR'][r] : 'W', cx, cy - g.R - 3.3 * g.s);
    ctx.font = font(9); ctx.fillStyle = '#777';
    ctx.fillText('0', cx, cy - g.R + 1.9 * g.s); ctx.fillText('5 s', cx, cy + g.R - 1.9 * g.s);   // inside: top / bottom
  }
  const onWheel = D.seg[trackIdx(st.t)] === 1, hidden = st.hideWheel && !onWheel;
  const { jA, jB, jc } = reticle(), n = jB - jA + 1, thr = WHEEL_THR, thetaOn = st.theta && !!D.thTr;
  if (hidden) {
    ctx.fillStyle = '#999'; ctx.font = font(10);
    ctx.fillText('rat off the wheel (H shows the decode anyway)', W / 2, H - 8 * dpr);
  } else if (st.histMode) {                                        // range: each block takes the time / theta color of its last bin
    const owner = new Int32Array(nW).fill(-1), nAccum = st.lock ? jc - jA + 1 : n;
    for (let k = 0; k < nAccum; k++) { const v = wheelPost(jA + k, nW); if (v) for (let p = 0; p < nW; p++) if (v[p] > thr) owner[p] = k; }
    const lut = COLORMAPS[st.histCmap];
    for (let p = 0; p < nW; p++) {
      if (owner[p] < 0) continue;
      const li = Math.round((owner[p] / Math.max(1, n - 1)) * 255) * 3;
      const c = thetaOn ? (thetaRGB(jA + owner[p]) || [90, 90, 90]) : [lut[li], lut[li + 1], lut[li + 2]];
      ctx.fillStyle = `rgb(${c[0]},${c[1]},${c[2]})`; g.fill(ctx, Math.floor(p / 80), p % 80);
    }
    if (thetaOn) drawThetaLegend(ctx, W - 14 * dpr, 22 * dpr, 8 * dpr, Math.min(120 * dpr, H * 0.4));
    else drawTimeColorbar(ctx, W, 18 * dpr, H, lut);
  } else {                                                         // instant: the cursor bin's wheel posterior
    const v = wheelPost(jc, nW), tc = thetaRGB(jc), lut = COLORMAPS.hot;
    if (v) for (let p = 0; p < nW; p++) {
      if (v[p] <= thr) continue;
      if (tc) { const f = 0.65 + 0.35 * Math.min(1, v[p] / WHEEL_CLIM), g0 = 153;
        ctx.fillStyle = `rgb(${Math.round(g0 + f * (tc[0] - g0))},${Math.round(g0 + f * (tc[1] - g0))},${Math.round(g0 + f * (tc[2] - g0))})`; }
      else { const li = Math.min(255, Math.round((v[p] / WHEEL_CLIM) * 255)) * 3; ctx.fillStyle = `rgb(${lut[li]},${lut[li + 1]},${lut[li + 2]})`; }
      g.fill(ctx, Math.floor(p / 80), p % 80);
    }
    if (thetaOn) drawThetaLegend(ctx, W - 14 * dpr, 22 * dpr, 8 * dpr, Math.min(120 * dpr, H * 0.4));
    else drawValueColorbar(ctx, W, 18 * dpr, H, lut, WHEEL_CLIM, WHEEL_THR);   // the wheel draws blocks above 0.04
  }
  // rat: magenta box on its true wheel bin (in a context layout: the previous arm's ring), else the ring center
  const tp = truePosIndex(trackIdx(st.t)), z = g.s * 1.9;
  // D: CYAN pixel chevron just OUTSIDE the ring pointing at the peak of the decoded wheel posterior (the 'mental' time);
  // the magenta box on the ring = the rat's true wheel time (always on)
  if (!hidden && st.vidDot) {
    const vc = wheelPost(jc, nW);
    if (vc) {
      let bp = 0; for (let p = 1; p < nW; p++) if (vc[p] > vc[bp]) bp = p;
      // pixel chevron '^' outside the ring, its point aimed inward at the peak bin: blocks at (u, v) in block units,
      // u = outward along the radius from the tip, v = sideways (tip + 2 blocks per arm), each block axis-aligned
      const [cx, cy] = g.centers[Math.floor(bp / 80)], a = -Math.PI / 2 + (((bp % 80) + 0.5) / 80) * 2 * Math.PI;
      const ux = Math.cos(a), uy = Math.sin(a), vx = -uy, vy = ux, b = 0.31 * g.s, tip = g.R + 1.3 * g.s;
      const cells = [[0, 0], [1, -1], [1, 1], [2, -2], [2, 2]];
      for (const pass of [0, 1]) for (const [u, v] of cells) {
        const r = tip + u * b, x = cx + r * ux + v * b * vx, y = cy + r * uy + v * b * vy;
        const q = b * 1.45;                                        // arm neighbors are up to ~1.4 b apart: no gaps
        if (pass === 0) { ctx.fillStyle = '#003a4d'; ctx.fillRect(x - q / 2 - dpr, y - q / 2 - dpr, q + 2 * dpr, q + 2 * dpr); }
        else { ctx.fillStyle = 'rgb(0,220,255)'; ctx.fillRect(x - q / 2, y - q / 2, q, q); }
      }
    }
  }
  if (onWheel) {                                                   // running Long Evans in the center of the rat's ring
    RAT_SPRITES = RAT_SPRITES || makeRatFrames(40);
    const ring = tp >= 0 && tp < nW ? Math.floor(tp / 80) : 0, [cx, cy] = g.centers[ring];
    const sz = Math.round(g.R * 1.25), fr = Math.floor(st.t * RAT_FPS) % RAT_SPRITES.length;
    ctx.imageSmoothingEnabled = false;
    ctx.drawImage(RAT_SPRITES[fr], Math.round(cx - sz / 2), Math.round(cy - sz / 2 + g.s * 0.6), sz, sz);
    ctx.imageSmoothingEnabled = true;
  }
  let x, y;
  if (tp >= 0 && tp < nW) [x, y] = g.at(Math.floor(tp / 80), tp % 80);
  else [x, y] = nRings === 1 ? g.centers[0] : [W / 2, (g.centers[0][1] + g.centers[nRings - 1][1]) / 2];
  ctx.strokeStyle = '#e000e0'; ctx.lineWidth = 4 * dpr; ctx.strokeRect(x - z / 2, y - z / 2, z, z);   // thicker (Brian)
  $(labelId).textContent = `${name} · ${st.histMode ? 'range' : 'instant'}`;
}

/** zoom 2d (dynamic, Brian 2026-12-03): the maze view while the rat is on the maze, the wheel ring while it is on the
 *  wheel (same drawing as 'zoom 2d maze' / 'zoom 2d wheel', which stay available, off by default) */
function drawDyn2D() {
  if (D.seg[trackIdx(st.t)] === 1) drawWheelPanel('dyn2dCv', 'dyn2dLabel', 'zoom 2d · wheel');
  else draw2D('dyn2dCv', 'dyn2dLabel', 'zoom 2d · maze');
}

function draw2D(cvId = 'twoDCv', labelId = 'twoDLabel', name = 'zoom 2d maze') {
  const cv = $(cvId); fit(cv);
  const ctx = cv.getContext('2d'), W = cv.width, H = cv.height;
  ctx.clearRect(0, 0, W, H);
  if (!dec2d) return;
  const onVideo = st.probOnVideo && videoReady();
  const g = onVideo ? videoGeom(W, H) : gridGeom(W, H);
  g.drawBg(ctx);
  const { jA, jc, n, suppressed, res } = twoDState(), nPos = M.maps2d.nPos;
  let title;
  if (suppressed) {
    title = 'probability (wheel — hidden, H to show)';
  } else if (st.histMode) {
    // v10 history: for each valid bin in time order, cells > 0.01 take that bin's time color (later overwrite)
    const owner = new Int32Array(nPos).fill(-1);
    const nAccum = st.lock ? jc - jA + 1 : n;      // locked: build up from the window start to the cursor
    for (let k = 0; k < nAccum; k++) {
      const r = binRow(jA + k);
      if (!r || !r.valid || Number.isNaN(res.post[k * nPos])) continue;
      for (let p = 0; p < nPos; p++) if (res.post[k * nPos + p] > MASK_THRESH) owner[p] = k;
    }
    const lut = COLORMAPS[st.histCmap], thetaOn = st.theta && !!D.thTr;
    ctx.globalAlpha = HIST_ALPHA;
    for (let p = 0; p < nPos; p++) {
      if (owner[p] < 0) continue;
      const li = Math.round((owner[p] / Math.max(1, n - 1)) * 255) * 3;
      const c = thetaOn ? (thetaRGB(jA + owner[p]) || [90, 90, 90]) : [lut[li], lut[li + 1], lut[li + 2]];
      ctx.fillStyle = `rgb(${c[0]},${c[1]},${c[2]})`;
      g.fillCell(ctx, p);
    }
    ctx.globalAlpha = 1;
    if (thetaOn) drawThetaLegend(ctx, W - 14 * dpr, 22 * dpr, 8 * dpr, Math.min(120 * dpr, H * 0.4));
    else drawTimeColorbar(ctx, W, 18 * dpr, H, lut);
    title = `probability · history (${n * 5} ms)`;
  } else {
    const k = jc - jA, r = binRow(jc);
    const tc = thetaRGB(jc);                              // theta mode: the heatmap takes the current bin's theta color
    if (r && r.valid && !Number.isNaN(res.post[k * nPos])) {
      const lut = COLORMAPS.hot;
      if (onVideo) ctx.globalAlpha = 0.75;                // let the video show through a little
      for (let p = 0; p < nPos; p++) {
        const v = res.post[k * nPos + p];
        if (v <= MASK_THRESH) continue;
        if (tc) {                                         // OPAQUE: map gray -> theta color by posterior (at least 65% color)
          const f = 0.65 + 0.35 * Math.min(1, v / INST_CLIM), g0 = 153;
          ctx.fillStyle = `rgb(${Math.round(g0 + f * (tc[0] - g0))},${Math.round(g0 + f * (tc[1] - g0))},${Math.round(g0 + f * (tc[2] - g0))})`;
        } else {
          const li = Math.min(255, Math.round((v / INST_CLIM) * 255)) * 3;
          ctx.fillStyle = `rgb(${lut[li]},${lut[li + 1]},${lut[li + 2]})`;
        }
        g.fillCell(ctx, p);
      }
      ctx.globalAlpha = 1;
    }
    if (st.theta && D.thTr) drawThetaLegend(ctx, W - 14 * dpr, 22 * dpr, 8 * dpr, Math.min(120 * dpr, H * 0.4));
    else drawValueColorbar(ctx, W, 18 * dpr, H, COLORMAPS.hot, INST_CLIM);
    title = 'probability · instant';
  }
  void title;
  // D: the cyan max dot (as the ref window) at the PEAK of the cursor bin's 2D posterior — both modes
  if (st.vidDot && !suppressed) {
    const k = jc - jA, r = binRow(jc);
    if (r && r.valid && !Number.isNaN(res.post[k * nPos]) && res.peak[k] >= 0) {
      const [x, y] = g.cellCenter(res.peak[k]);
      ctx.fillStyle = 'rgb(0,220,255)'; ctx.strokeStyle = '#003a4d'; ctx.lineWidth = 1.5 * dpr;
      ctx.beginPath(); ctx.arc(x, y, g.dotR, 0, 2 * Math.PI); ctx.fill(); ctx.stroke();
    }
  }
  $(labelId).textContent = `${name} · ${st.histMode ? 'range' : 'instant'}`;   // Brian 2026-12-01 / 12-03
  drawRat(ctx, g, st.histMode);                  // R path only in range mode (Brian); instant = box only
}

/** behavior video window: the synced frame, plus optional overlays (rat = magenta box, max dot = cyan peak) */
function drawVideoPanel() {
  if (!M.video?.available) return;
  const cv = $('vidCv'); fit(cv);
  const ctx = cv.getContext('2d'), W = cv.width, H = cv.height;
  ctx.clearRect(0, 0, W, H);
  if (!videoReady()) return;
  const g = videoGeom(W, H);
  g.drawBg(ctx);
  if (st.vidDot && dec2d) {
    const { jA, jc, suppressed, res } = twoDState(), nPos = M.maps2d.nPos, k = jc - jA, r = binRow(jc);
    if (!suppressed && r && r.valid && !Number.isNaN(res.post[k * nPos]) && res.peak[k] >= 0) {
      const [x, y] = g.cellCenter(res.peak[k]);
      ctx.fillStyle = 'rgb(0,220,255)'; ctx.strokeStyle = '#003a4d'; ctx.lineWidth = 1.5 * dpr;
      ctx.beginPath(); ctx.arc(x, y, g.dotR, 0, 2 * Math.PI); ctx.fill(); ctx.stroke();
    }
  }
  if (st.trail) drawRat(ctx, g);                  // R: magenta box (no path here; the reticle path lives in zoom 2d)
}

// v10 "Maximum Probability" panel (instant style): one cyan dot at the PEAK of the center bin's 2D posterior
// + magenta square on the true position. Shown regardless of the O (history/instant) setting.
function drawMaxProb() {
  const cv = $('maxCv'); fit(cv);
  const ctx = cv.getContext('2d'), W = cv.width, H = cv.height;
  ctx.clearRect(0, 0, W, H);
  if (!dec2d) return;
  const g = st.refOnVideo && videoReady() ? videoGeom(W, H) : gridGeom(W, H);   // binned maze, or the video ('vid')
  g.drawBg(ctx);
  const { jA, jc, n, suppressed, res } = twoDState(), nPos = M.maps2d.nPos;
  const dot = (p, fill) => {
    const [x, y] = g.cellCenter(p);
    ctx.fillStyle = fill; ctx.strokeStyle = '#003a4d'; ctx.lineWidth = 1.5 * dpr; ctx.beginPath();
    ctx.arc(x, y, g.dotR, 0, 2 * Math.PI); ctx.fill(); ctx.stroke();
  };
  // single dot = 2D posterior peak of the reticle's CENTER bin (Brian 2026-11-30: no history trail here)
  let title = 'max probability · center bin';
  if (suppressed) {
    title = 'max probability (wheel — hidden, H to show)';
  } else {
    const k = jc - jA, r = binRow(jc);
    if (r && r.valid && !Number.isNaN(res.post[k * nPos]) && res.peak[k] >= 0) {
      dot(res.peak[k], 'rgb(0,220,255)');
      title += ` (p=${res.post[k * nPos + res.peak[k]].toFixed(2)})`;
    } else title += ' (bin not valid)';
  }
  void title;   // window name is fixed ('ref window', Brian 2026-12-01)
  drawRat(ctx, g);
}

function drawOverview() {
  const key = 'ov';
  const { ctx, W, H } = layered('ovCv', key, (b, W, H) => {
    const T = M.durationSec, nPos = M.maps.nPos, sb = M.maps.segBounds;
    const top = 18 * dpr, h = H - top - 12 * dpr;
    for (const L of laps) {
      const xa = (L.startSec / T) * W, xb = (L.endSec / T) * W;
      b.fillStyle = ARM_COLORS[L.arm] + '30'; b.fillRect(xa, top, Math.max(1, xb - xa - 1), h);
      b.fillStyle = ARM_COLORS[L.arm]; b.fillRect(xa, top - 4 * dpr, Math.max(1, xb - xa - 1), 3 * dpr);
      if (!L.correct) {
        b.fillStyle = '#c92a2a'; b.font = `bold ${9 * dpr}px sans-serif`; b.textAlign = 'center';
        b.fillText('✕', (xa + xb) / 2, top - 6 * dpr);
      }
    }
    b.fillStyle = 'rgba(0,0,0,.55)';
    for (let i = 0; i < D.seg.length; i += 3) {
      const s = D.seg[i], bn = D.bin[i];
      if (s === 0 || !Number.isFinite(bn)) continue;
      b.fillRect((trackTime(i) / T) * W, top + h - ((sb[s - 1] + bn - 0.5) / nPos) * h, dpr, dpr);
    }
    b.fillStyle = '#888'; b.font = font(9); b.textAlign = 'left'; b.textBaseline = 'bottom';
    for (let m = 0; m <= T / 60; m += 5) b.fillText(`${m} min`, (m * 60 / T) * W + 2 * dpr, H - 1 * dpr);
  });
  const T = M.durationSec;
  ctx.strokeStyle = '#000'; ctx.lineWidth = 1.5 * dpr;
  ctx.strokeRect((st.c0 / T) * W, 1, Math.max(2 * dpr, (st.ctxLen / T) * W), H - 2);
  if (st.showMarks) {
    for (const m of marks) {                                       // small down-pointing ticks along the top
      const x = (((m.startSec + m.endSec) / 2) / T) * W, c = MARK_COL[m.grade] || MARK_COL.solid;
      ctx.fillStyle = `rgb(${c})`; ctx.beginPath();
      ctx.moveTo(x - 3.5 * dpr, 0); ctx.lineTo(x + 3.5 * dpr, 0); ctx.lineTo(x, 7 * dpr); ctx.closePath(); ctx.fill();
    }
  }
  ctx.fillStyle = '#d6336c'; ctx.fillRect((st.t / T) * W - dpr, 0, 2 * dpr, H);
}

// ---- bottom slider (v10's time slider): thumb = the bottom range within the whole session
function sliderGeom() {
  const tw = $('slTrack').clientWidth, T = M.durationSec;
  return { tw, w: Math.min(tw, Math.max(14, (st.ctxLen / T) * tw)), free: Math.max(0, T - st.ctxLen) };
}
function updateSlider() {
  const { tw, w, free } = sliderGeom();
  $('slThumb').style.left = `${free > 0 ? (st.c0 / free) * (tw - w) : 0}px`;   // c0 in [0, T-L] -> x in [0, tw-w]
  $('slThumb').style.width = `${w}px`;
}
/** move the range so it starts at c0; the reticle keeps its relative place in the range (v10 slider unlocks) */
function slideRangeTo(c0) {
  const rel = Math.max(0, Math.min(1, (st.t - st.c0) / st.ctxLen));
  st.c0 = Math.max(0, Math.min(M.durationSec - st.ctxLen, c0));
  st.t = clampT(st.c0 + rel * st.ctxLen);
  unlock(); redraw();
}
function setupSlider() {
  const track = $('slTrack'), thumb = $('slThumb');
  thumb.onpointerdown = (ev) => {
    ev.stopPropagation();
    const { tw, w, free } = sliderGeom(), x0 = ev.clientX, c00 = st.c0, scale = tw > w ? free / (tw - w) : 0;
    thumb.classList.add('drag'); thumb.setPointerCapture(ev.pointerId);
    thumb.onpointermove = (e) => slideRangeTo(c00 + (e.clientX - x0) * scale);
    thumb.onpointerup = () => { thumb.onpointermove = null; thumb.classList.remove('drag'); };
  };
  track.onpointerdown = (ev) => {
    const r = track.getBoundingClientRect();
    slideRangeTo(((ev.clientX - r.left) / r.width) * M.durationSec - st.ctxLen / 2);
  };
  $('slL').onclick = (ev) => { slideRangeTo(st.c0 - 0.1 * st.ctxLen); ev.target.blur(); };
  $('slR').onclick = (ev) => { slideRangeTo(st.c0 + 0.1 * st.ctxLen); ev.target.blur(); };
}

// ---- reticle tag: pops up over the reticle whenever it moves (lap · arm · correct · time), fades after 1.5 s
let tagLastT = null, tagTimer = null, moveSource = 'key';
// what moved the reticle last: the tag pops up only for MOUSE moves (slider, strips, overview, buttons), not keys/playback
window.addEventListener('pointerdown', () => { moveSource = 'mouse'; }, true);
window.addEventListener('pointermove', (e) => { if (e.buttons) moveSource = 'mouse'; }, true);
window.addEventListener('keydown', () => { moveSource = 'key'; }, true);
function updateRetTag() {
  const tag = $('retTag');
  const moved = tagLastT !== null && Math.abs(st.t - tagLastT) > 1e-9;
  tagLastT = st.t;
  if (moved && moveSource === 'mouse' && !st.playing) {
    clearTimeout(tagTimer);
    tag.classList.add('on');
    tagTimer = setTimeout(() => tag.classList.remove('on'), 1500);
  }
  if (!tag.classList.contains('on')) return;
  // anchored just above the whole-session overview, pointing at the current position there (Brian: keep it off
  // the top windows' images)
  const r = $('overview').getBoundingClientRect();
  const x = r.left + (st.t / M.durationSec) * r.width;
  const L = lapAt(st.t);
  tag.textContent = `lap ${L.lap} · ${ARM_NAMES[L.arm]} · ${fmtTime(st.t)}`;
  const half = tag.offsetWidth / 2;
  tag.style.left = `${Math.max(half + 4, Math.min(window.innerWidth - half - 4, x))}px`;
  tag.style.top = `${r.top - tag.offsetHeight - 7}px`;
}

/** where the rat is when it is off the linear track: the reward area at an arm end (mazeSection 7/8/9, measured
 *  in swv_exportZones), else a dash */
const REWARD_AREA = { 7: 'Left', 8: 'Right', 9: 'Center' };
function offTrackName(i) {
  const z = D.zone ? D.zone[i] : -1;
  return REWARD_AREA[z] ? `reward area · ${REWARD_AREA[z]}` : '—';
}

function fmtTime(t) {
  const m = Math.floor(t / 60), s = t - 60 * m;
  return `${m}:${s.toFixed(3).padStart(6, '0')}`;
}

function drawInfo() {
  const L = lapAt(st.t), i = trackIdx(st.t), s = D.seg[i], b = D.bin[i];
  const { jc, jA, jB } = reticle(), r = binRow(jc), { segBounds: sb, segNames } = lay();
  let decTxt = '—';
  if (r && !Number.isNaN(r.post[0])) {
    const p = r.peak, si = sb.findIndex((v, k) => p >= v && p < sb[k + 1]);
    decTxt = `${segNames[si]} ${p - sb[si] + 1} (p=${r.peakP.toFixed(2)})`;
  }
  let nValid = 0; for (let j = jA; j <= jB; j++) { const q = binRow(j); if (q && q.valid) nValid++; }
  let vidTxt = '';
  if (M.video?.available) vidTxt = `<div><span class="k">frame</span>${videoFrameAt(st.t)}</div>`;
  $('infoBody').innerHTML = `
    <div class="big">lap ${L.lap} · ${ARM_NAMES[L.arm]} · ${fmtTime(st.t)}</div>
    <div style="color:#888;margin:-2px 0 4px">${st.t.toFixed(3)} s · ${L.correct ? 'correct' : '<b style="color:#c92a2a">error</b>'}</div>
    <div><span class="k">true pos</span>${s === 0 ? offTrackName(i) : `${M.linSegNames[s]}${Number.isFinite(b) ? ' ' + b : ''}`}</div>
    <div><span class="k">speed</span>${Number.isFinite(D.speed[i]) ? D.speed[i].toFixed(0) : '—'}</div>
    <div><span class="k">decoded</span>${decTxt}</div>
    <div><span class="k">active</span>${r ? r.nActive : '—'} units (center)</div>
    <div><span class="k">valid</span>${nValid} / ${jB - jA + 1} bins (≥ ${minActive()} cell${minActive() > 1 ? 's' : ''})</div>
    <div><span class="k">reticle</span>${(2 * st.half + 1) * 5} ms <span style="color:#999">(±${st.half})</span> · step ${st.step * 1000} ms</div>
    <div><span class="k">range</span>${st.ctxLen >= 120 ? `${(st.ctxLen / 60).toFixed(1)} min` : `${st.ctxLen.toFixed(st.ctxLen < 10 ? 1 : 0)} s`}</div>
    ${vidTxt}
    ${markInfoHtml()}
    ${viewHtml()}`;
  fitInfo();
}

/** "view" section of the now box: every toggle with its key and current state, so key presses are visible */
/** shrink / grow the now box's text (12 -> 8 px) so its contents fit the window's current height */
let infoFs = 12;
function fitInfo() {
  const el = $('info');
  if (!el || el.clientHeight === 0) return;
  for (let i = 0; i < 10 && el.scrollHeight > el.clientHeight + 1 && infoFs > 8; i++) {
    infoFs = Math.max(8, infoFs - 0.5); el.style.fontSize = `${infoFs}px`;
  }
  for (let i = 0; i < 10 && infoFs < 12; i++) {                      // room again? grow back, one step at a time
    el.style.fontSize = `${infoFs + 0.5}px`;
    if (el.scrollHeight > el.clientHeight + 1) { el.style.fontSize = `${infoFs}px`; break; }
    infoFs += 0.5;
  }
}

function viewHtml() {
  const on = (v) => (v ? '<b class="von">on</b>' : '<span class="voff">off</span>');
  const items = [                                    // [key, label, value] — two per row
    ['R', 'pos', on(st.trail)], ['D', 'max dot', on(st.vidDot)],
    ['O', '2d', st.histMode ? '<b class="von">range</b>' : 'instant'], ['H', 'wheel hide', on(st.hideWheel)],
    ['', '2d vid', on(st.probOnVideo)], ['', 'ref vid', on(st.refOnVideo)],
    ['G', 'marks', on(st.showMarks)], ['L', 'lock', st.lock ? '<b style="color:#d9480f">on</b>' : '<span class="voff">off</span>'],
    ['', 'maps', st.mapMode === 'cv' ? '<b class="von">CV</b>' : 'all'], ['C', 'per-map', on(st.perMap)],
    ['⇧W', 'wheels', st.wheelCtx ? '<b class="von">3 ctx</b>' : '1'], ['[]', 'speed', `${st.speed}×`],
    ['⇧S', 'arm maps', st.bidir ? '<b class="von">3 (in+out)</b>' : '6'],
    ['I', 'interneurons', st.noIntern ? '<b class="von">out</b>' : 'in'], ['P', 'probe', PR.sel === 'all' ? 'all' : `<b class="von">${PR.sel.replace(/ \(.*\)/, '')}</b>`],
  ];
  let rows = '';
  for (let i = 0; i < items.length; i += 2) {
    rows += '<tr>' + items.slice(i, i + 2).map(([k, l, v]) => `<td class="vk">${k}</td><td class="vl">${l}</td><td class="vv">${v}</td>`).join('') + '</tr>';
  }
  return `<table class="view"><tr><th colspan="6">view</th></tr>${rows}</table>`;
}

function markInfoHtml() {
  if (!marks.length) return '';
  const i = markAt(binT(reticle().jc));
  if (i < 0) return '';
  const m = marks[i], sc = m.score || {}, c = m.center || {};
  const fmt = (a) => (Array.isArray(a) ? a : [a]).map((v) => (typeof v === 'number' ? v.toFixed(2) : v));
  const cv = sc.corval ? fmt(sc.corval) : [];
  const rng = (a) => (a.length ? (a[0] === a[a.length - 1] ? a[0] : `${a[0]}..${a[a.length - 1]}`) : '—');
  const ns = sc.numstep ? [].concat(sc.numstep) : [], pu = sc.purity ? fmt(sc.purity) : [];
  const sorted = (a) => [...a].sort((x, y) => x - y);
  return `<div style="margin-top:6px;padding:5px 6px;border-radius:5px;background:#e7f1fb;white-space:normal;line-height:1.45">
    <b>replay mark ${i + 1}/${marks.length}</b> · ${m.grade}<br>
    ${sc.cls || '—'} · ${sc.armName || ''} ${sc.direction || ''} · ${sc.nMaps ?? '—'}/4 maps<br>
    r ${rng(sorted(cv.map(Number)).map((v) => (v > 0 ? '+' : '') + v.toFixed(2)))} · n ${rng(sorted(ns))} · purity ${rng(sorted(pu.map(Number)).map((v) => v.toFixed(2)))}<br>
    ${c.counted ? `center → next: <span class="${c.hit ? 'hit' : 'miss'}">${c.hit ? 'HIT' : 'miss'}</span> (replayed ${c.replayArm}, next ${c.nextArm})` : '<span style="color:#888">not a center-prediction event</span>'}
  </div>`;
}

// ---- jump to a mark: lock the reticle EXACTLY onto the mark's bins (its first..last bin), cursor at its start.
// Mark times are bin times on the same 5 ms grid as the page (checked: all 49 within 1e-10 bins).
function jumpToMark(i) {
  if (!marks.length) return;
  i = ((i % marks.length) + marks.length) % marks.length;
  const m = marks[i];
  st.showMarks = true;
  st.playing = false;
  if (speedBeforeReplays === null) { speedBeforeReplays = st.speed; st.speed = REPLAY_SPEED; }
  st.lock = { jA: binOf(m.startSec), jB: binOf(m.endSec) };
  st.t = binT(binOf(m.startSec));
  ensureRange(true);
  redraw();
}
function nextMarkIndex(dir) {
  // on a mark (cursor anywhere inside it, e.g. after Space played it to the end) -> the neighboring mark;
  // otherwise -> the nearest mark ahead of / behind the cursor in time
  const t = binT(reticle().jc), cur = markAt(t);
  if (cur >= 0) return cur + dir;                    // jumpToMark wraps around the ends
  if (dir > 0) { const k = marks.findIndex((m) => m.startSec > t + 0.03); return k < 0 ? 0 : k; }
  let k = -1; marks.forEach((m, j) => { if (m.startSec < t - 0.03) k = j; });
  return k < 0 ? marks.length - 1 : k;
}

function buildMarksCard() {
  if (!MK) return;
  const cs = MK.centerSummary || {}, cls = {};
  marks.forEach((m) => { const c = m.score?.cls || 'none'; cls[c] = (cls[c] || 0) + 1; });
  const grades = {}; marks.forEach((m) => { grades[m.grade] = (grades[m.grade] || 0) + 1; });
  const pct = (a) => (a && a[1] ? `${a[0]}/${a[1]} (${Math.round((100 * a[0]) / a[1])}%)` : '—');
  $('marksSummary').innerHTML = `
    <div>${marks.length} replays marked by hand, <b>blind</b> to the rat's position, on the sorted-unit decode of the reward
    periods (${Object.entries(grades).map(([g, n]) => `${n} ${g}`).join(', ')}).</div>
    <div class="stat">automatic quality check: <b>${cls.CLEAR || 0}</b> CLEAR · <b>${cls.WEAK || 0}</b> WEAK</div><br>
    <div class="stat">center replay → next choice, these marks: <b>${pct(cs.solid)}</b></div>
    <div class="stat">lap vote: <b>${pct(cs.lapVoteSolid)}</b></div>
    <div class="stat">published count for this session (automated events): <b>${pct(cs.paper)}</b></div>
    <div class="note">Quality check = the browser's M key: each window is scored on 4 map variants; CLEAR = ≥3 of 4 agree on arm and
    direction with |r| ≥ 0.8, ≥ 8 steps and arm purity ≥ 0.7 (WEAK = a qualifying trajectory that misses one of these).
    Center rule (as in the paper): a correct center lap after a correct lap, an outbound replay of an edge arm (L or R) during the reward
    period, next trial to an edge arm; a hit = the replayed arm is the rat's next choice. The manual and published counts use different
    events, so they are not a like-for-like comparison. Click a row to jump to it.</div>`;
  const rows = marks.map((m, i) => {
    const sc = m.score || {}, c = m.center || {};
    return `<tr class="row" data-i="${i}"><td>${i + 1}</td><td>${fmtTime(m.startSec)}</td><td>${Math.round((m.endSec - m.startSec) * 1000)} ms</td>
      <td>${m.lap}</td><td>${sc.cls || '—'}</td><td>${sc.armName || ''} ${sc.direction || ''}</td><td>${sc.nMaps ?? ''}/4</td>
      <td>${c.counted ? `<span class="${c.hit ? 'hit' : 'miss'}">${c.hit ? 'HIT' : 'miss'}</span>` : ''}</td></tr>`;
  }).join('');
  $('marksList').innerHTML = `<table><tr><th>#</th><th>time</th><th>length</th><th>lap</th><th>check</th><th>content</th><th>maps</th><th>center</th></tr>${rows}</table>`;
  $('marksList').querySelectorAll('tr.row').forEach((tr) => {
    tr.onclick = () => { toggleMarksCard(false); jumpToMark(+tr.dataset.i); syncControls(); };
  });
}
function toggleMarksCard(force) {
  const c = $('marksCard'), show = force ?? c.style.display !== 'flex';
  c.style.display = show ? 'flex' : 'none';
}

/** video frame shown at session time t: the LATEST frame captured at or before t (sample-and-hold), so the video
 *  never shows the future; frame k (1-based) was captured at syncOffset + (k-1)/fps. (v10 uses the nearest frame,
 *  round(), which can run up to half a frame (~50 ms) ahead.) Brian 2026-12-01. */
function videoFrameAt(t) {
  return Math.floor((t - M.video.syncOffset) * M.video.fps + 1e-9) + 1;
}

function syncVideo() {
  if (!M.video?.available) return;
  const v = $('video');
  const fr = videoFrameAt(st.t);
  if (fr === lastVideoFrame || v.seeking || v.readyState < 1) return;
  lastVideoFrame = fr;
  const encFps = M.video.encodedFps || M.video.fps;
  v.currentTime = Math.max(0, (fr - 1 + 0.5) / encFps);
}

let statusText = '';
function render() {
  frameDeadline = performance.now() + 14;
  busy.length = 0;
  ensureRange();
  const sh = st.show;
  if (sh.raster) drawRaster(); if (sh.mua) drawMua(); if (sh.thmua) drawThMua(); if (sh.lfp) drawLfp();
  if (sh.lin) drawLinFull(); if (sh.speed) drawSpeed(); if (sh.axis) drawAxis();
  if (sh.zoom) drawZoom(); if (sh.dyn2d) drawDyn2D(); if (sh.prob) draw2D(); if (sh.wheel) drawWheelPanel(); if (sh.max) drawMaxProb(); if (sh.video) drawVideoPanel(); drawOverview(); updateSlider(); updateRetTag(); if (sh.info) drawInfo(); syncVideo();
  $('playBtn').textContent = st.playing ? '❚❚ Pause' : '▶ Play';
  $('lockBadge').style.display = st.lock ? '' : 'none';
  $('zoomCv').parentElement.classList.toggle('lockedPanel', !!st.lock);
  setStatusText($('status'), statusText_flash || (busy.length
    ? `computing view… ${Math.floor((100 * busy.reduce((a, x) => a + x[1], 0)) / busy.length)}%` : statusText));
}

// ?perf=1: console summary of main-thread render times every 3 s ([swv-perf] n / mean / p95 / max ms)
const PERF = params.get('perf') === '1';
let perfBuf = [], perfT = 0;
function perfLog(ms) {
  perfBuf.push(ms);
  const now = performance.now();
  if (now - perfT < 3000) return;
  perfT = now;
  const v = perfBuf.sort((a, b) => a - b), q = (f) => v[Math.min(v.length - 1, Math.floor(f * v.length))];
  console.log(`[swv-perf] renders ${v.length}, mean ${(v.reduce((a, b) => a + b, 0) / v.length).toFixed(1)} ms, p95 ${q(0.95).toFixed(1)} ms, max ${v[v.length - 1].toFixed(1)} ms, playing ${st.playing}`);
  perfBuf = [];
}

function frame(now) {
  if (st.playing) {
    if (lastFrameT !== null) {
      st.t = clampT(st.t + ((now - lastFrameT) / 1000) * st.speed);
      if (st.t >= M.durationSec) st.playing = false;
      if (st.lock && st.t >= binT(st.lock.jB)) { st.t = binT(st.lock.jB); st.playing = false; }
      dirty = true;
    }
    lastFrameT = now;
  } else lastFrameT = null;
  if (dirty) {
    dirty = false;
    const tr0 = performance.now();
    try { render(); $('status').dataset.err = ''; } catch (e) { console.error(e); $('status').textContent = 'render error: ' + e.message; }
    if (PERF) perfLog(performance.now() - tr0);
    scheduleHash();
  }
  requestAnimationFrame(frame);
}
const redraw = () => { dirty = true; };

function scheduleHash() {
  clearTimeout(hashTimer);
  hashTimer = setTimeout(() => {
    history.replaceState(null, '', `${location.pathname}${location.search}#t=${st.t.toFixed(3)}&h=${st.half}&r=${st.ctxLen}${st.mapMode === 'cv' ? '&m=cv' : ''}${st.histMode ? '&o=hist' : ''}${st.probOnVideo ? '&pv=1' : ''}${st.refOnVideo ? '&rv=1' : ''}${st.trail ? '&tp=1' : ''}${st.vidDot ? '&vd=1' : ''}${st.showMarks ? '&g=1' : ''}${st.perMap ? '&c=1' : ''}${st.wheelCtx ? '&w3=1' : ''}${st.bidir ? '&b3=1' : ''}${st.theta ? `&th=${st.thetaColor}` : ''}${st.hideWheel ? '' : '&hw=0'}`);
  }, 400);
}

function readHash() {
  const h = new URLSearchParams(location.hash.slice(1));
  if (h.has('t')) st.t = clampT(parseFloat(h.get('t')) || 0);
  if (h.has('h')) st.half = Math.max(1, Math.min(2000, parseInt(h.get('h'), 10) || 50));
  if (h.get('m') === 'cv' && dec.cvA) st.mapMode = 'cv';
  if (h.get('o') === 'hist') st.histMode = true;
  if (h.get('hw') === '0') st.hideWheel = false;                     // H off (wheel decode shown off the wheel)
  if (h.get('th')) { st.theta = true; st.thetaColor = h.get('th') === 'alt' ? 'alt' : 'ramp'; }
  st.probOnVideo = h.get('pv') === '1'; st.refOnVideo = h.get('rv') === '1'; st.trail = h.get('tp') === '1'; st.vidDot = h.get('vd') === '1';
  st.showMarks = h.get('g') === '1' && marks.length > 0;
  st.perMap = h.get('c') === '1';
  st.wheelCtx = h.get('w3') === '1' && !!M.mapsCtx3;
  st.bidir = h.get('b3') === '1' && !!M.mapsBidir;
  if (h.has('r')) st.ctxLen = Math.max(1, Math.min(M.durationSec, parseFloat(h.get('r')) || CTX_DEFAULT));
}

// ------------------------------------------------------------------ controls
function syncControls() {
  const ws = $('winSel');
  if (![...ws.options].some((o) => +o.value === st.half)) {
    ws.querySelector('option[data-custom]')?.remove();
    const o = document.createElement('option'); o.value = st.half; o.dataset.custom = '1';
    o.textContent = `±${st.half} bins (${(2 * st.half + 1) * 5} ms)`; ws.appendChild(o);
  }
  ws.value = String(st.half);
  const cs = $('ctxSel');
  if (![...cs.options].some((o) => +o.value === st.ctxLen)) {
    cs.querySelector('option[data-custom]')?.remove();
    const o = document.createElement('option'); o.value = st.ctxLen; o.dataset.custom = '1';
    o.textContent = `${st.ctxLen.toFixed(st.ctxLen < 10 ? 1 : 0)} s`; cs.appendChild(o);
  }
  cs.value = String(st.ctxLen);
  $('speedSel').value = String(st.speed);
  $('stepSel').value = String(st.step);
  $('cmapSel').value = st.histCmap;
  $('mapSel').value = st.mapMode;
  $('probVidChk').checked = $('dynVidChk').checked = st.probOnVideo; $('refVidChk').checked = st.refOnVideo;
}

function setCtxLen(L) {
  const center = st.c0 + st.ctxLen / 2;
  st.ctxLen = Math.max(1, Math.min(M.durationSec, L));   // zoom-in limit 1 s (Brian)
  st.c0 = center - st.ctxLen / 2;
  if (st.t < st.c0 || st.t > st.c0 + st.ctxLen) ensureRange(true);
}

function setupControls() {
  $('speedSel').innerHTML = SPEEDS.map((s) => `<option value="${s}">${s}×</option>`).join('');
  $('winSel').innerHTML = HALF_PRESETS.map((h) => `<option value="${h}">±${h} bins (${(2 * h + 1) * 5} ms)</option>`).join('');
  $('ctxSel').innerHTML = CTX_PRESETS.map((c) => `<option value="${c}">${c} s</option>`).join('');
  $('cmapSel').innerHTML = COLORMAP_ORDER.map((c) => `<option>${c}</option>`).join('');
  const on = (id, fn) => { $(id).onchange = (e) => { fn(e.target.value); syncControls(); redraw(); e.target.blur(); }; };
  on('speedSel', (v) => { st.speed = +v; });
  on('winSel', (v) => { unlock(); st.half = +v; });
  on('stepSel', (v) => { st.step = +v; });
  on('ctxSel', (v) => setCtxLen(+v));
  on('cmapSel', (v) => { st.histCmap = v; });
  on('mapSel', (v) => { st.mapMode = v; });
  // toolbar drop-down menus: click to open/close; clicking elsewhere or Esc closes them
  document.querySelectorAll('.menu').forEach((m) => {
    m.querySelector('.menuBtn').onclick = (e) => {
      const was = m.classList.contains('open');
      document.querySelectorAll('.menu.open').forEach((o) => o.classList.remove('open'));
      m.classList.toggle('open', !was); e.stopPropagation(); e.currentTarget.blur();
    };
    m.querySelector('.pop').onclick = (e) => e.stopPropagation();
  });
  document.addEventListener('click', () => document.querySelectorAll('.menu.open').forEach((o) => o.classList.remove('open')));
  for (const [id, key] of [['probVidChk', 'probOnVideo'], ['dynVidChk', 'probOnVideo'], ['refVidChk', 'refOnVideo']]) {
    $(id).onchange = (e) => {
      st[key] = e.target.checked; $('probVidChk').checked = $('dynVidChk').checked = st.probOnVideo;   // keep both in step
      redraw(); scheduleHash(); e.target.blur();
    };
    $(id).onclick = (e) => e.stopPropagation();          // don't let a click expand/collapse the panel
  }
  $('playBtn').onclick = (e) => { togglePlay(); redraw(); e.target.blur(); };
  $('helpBtn').onclick = (e) => { toggleHelp(); e.target.blur(); };
  $('help').onclick = () => toggleHelp(false);

  // overview: click/drag jumps (range recenters)
  const ov = $('ovCv');
  let ovDrag = false;
  const ovJump = (ev) => {
    unlock();
    const r = ov.getBoundingClientRect();
    st.t = clampT(((ev.clientX - r.left) / r.width) * M.durationSec); ensureRange(true); redraw();
  };
  ov.onpointerdown = (ev) => { ovDrag = true; ov.setPointerCapture(ev.pointerId); ovJump(ev); };
  ov.onpointermove = (ev) => { if (ovDrag) ovJump(ev); };
  ov.onpointerup = () => { ovDrag = false; };

  // bottom strips: click/drag puts the reticle there (range stays put)
  for (const id of ['rasterCv', 'muaCv', 'lfpCv', 'linCv', 'speedCv']) {
    const cv = $(id);
    let drag = false;
    const put = (ev) => {
      const r = cv.getBoundingClientRect();
      unlock(); st.t = clampT(st.c0 + Math.max(0, Math.min(1, (ev.clientX - r.left) / r.width)) * st.ctxLen); redraw();
    };
    let reorder = false;
    cv.onpointerdown = (ev) => {
      if (id === 'rasterCv' && ev.altKey && rasterDragStart(ev)) { reorder = true; cv.setPointerCapture(ev.pointerId); return; }
      if (id === 'rasterCv' && (ev.metaKey || ev.ctrlKey)) { rasterTagAt(ev, true); cv.setPointerCapture(ev.pointerId); return; }
      drag = true; cv.setPointerCapture(ev.pointerId); put(ev);
    };
    cv.onpointermove = (ev) => { if (reorder) rasterDragMove(ev); else if (RS.tagPaint !== null && id === 'rasterCv') rasterTagAt(ev, false); else if (drag) put(ev); };
    cv.onpointerup = () => { if (reorder) { reorder = false; rasterDragEnd(); } if (RS.tagPaint !== null) { RS.tagPaint = null; saveTags(); } drag = false; };
  }

  window.addEventListener('keydown', (ev) => {
    if (ev.target.tagName === 'SELECT' || (ev.target.tagName === 'INPUT' && ev.target.type !== 'checkbox') || ev.metaKey || ev.ctrlKey) return;
    const k = ev.key;
    let handled = true;
    const retSec = (2 * st.half + 1) * 0.005;
    const lockEdge = (j) => binT(j);
    if (st.lock && (k === 'ArrowRight' || k === 'ArrowLeft')) {
      // locked: the cursor moves inside the frozen window (Shift = jump to the window edge)
      const right = k === 'ArrowRight';
      if (ev.shiftKey) st.t = lockEdge(right ? st.lock.jB : st.lock.jA);
      else st.t = Math.max(lockEdge(st.lock.jA), Math.min(lockEdge(st.lock.jB), binT(reticle().jc) + (right ? st.step : -st.step)));
    }
    else if (k === 'ArrowRight') st.t = clampT(st.t + (ev.shiftKey ? retSec : st.step));
    else if (k === 'ArrowLeft') st.t = clampT(st.t - (ev.shiftKey ? retSec : st.step));
    else if (k === 'ArrowUp') { unlock(); st.half = Math.min(2000, st.half + (ev.shiftKey || ev.altKey ? 1 : 5)); }    // Shift: 1 bin
    else if (k === 'ArrowDown') { unlock(); st.half = Math.max(1, st.half - (ev.shiftKey || ev.altKey ? 1 : 5)); }
    else if (k === 'l' || k === 'L') toggleLock();
    else if (k === 'd' || k === 'D') st.vidDot = !st.vidDot;
    else if (k === 'K' && ev.shiftKey) { GAL.open ? closeGallery() : openGallery(); }   // Shift+K = cards of all tagged cells
    else if ((k === 'y' || k === 'Y') && D.thTr) {
      if (ev.shiftKey) { st.thetaColor = st.thetaColor === 'ramp' ? 'alt' : 'ramp'; if (!st.theta) st.theta = true; }
      else st.theta = !st.theta;
      flashStatus(st.theta ? `theta cycles on (running only) · coloring: ${st.thetaColor === 'ramp' ? 'phase ramp' : 'alternating cycles'} (Shift+Y switches)` : 'theta cycles off');
    }
    else if (k === '-' || k === '_' || k === '=' || k === '+') {                 // - / = : decode window down / up
      const W = [20, 40, 60, 100, 200, 400], i = Math.max(0, W.indexOf(DW.ms)), up = k === '=' || k === '+';
      const n = W[Math.min(W.length - 1, Math.max(0, i + (up ? 1 : -1)))];
      if (n !== DW.ms) setDecodeWindow(n); else flashStatus(`decode window already at its ${up ? 'largest' : 'smallest'}: **${n} ms**`);
    }
    else if (k === 'i' || k === 'I') toggleInterneurons();
    else if ((k === 'p' || k === 'P') && PR.opts.length > 1) setProbe(PR.opts[(PR.opts.indexOf(PR.sel) + 1) % PR.opts.length]);   // P = cycle probe subsets                        // I = pyramidal cells only / all cells                        // I = pyramidal cells only / all cells
    else if (k === 'k' || k === 'K') toggleCardMode();                             // K = full card / compact hover
    else if (k === 's' || (k === 'S' && !ev.shiftKey)) sortByReticleLatency();                       // S = sort rows by firing peak in the reticle
    else if (k === 't' || k === 'T') tagReticleCells(!ev.shiftKey);                 // T = tag reticle cells, Shift+T = add
    else if (k === 'f' || k === 'F') { if (RS.tags.size) { RS.onlyTagged = !RS.onlyTagged; RS.scroll = 0; saveTags(); } }
    else if (k === 'W' && ev.shiftKey && M.mapsCtx3) { st.wheelCtx = !st.wheelCtx; ensureLayoutLoaded(); }
    else if (k === 'S' && ev.shiftKey) {                                         // Shift+S = 3 bidirectional / 6 directional arm maps
      if (!M.mapsBidir) flashStatus('no bidirectional maps exported for this session (swv_exportBidirMaps)');
      else { st.bidir = !st.bidir; ensureLayoutLoaded(); flashStatus(st.bidir ? '**3 BIDIRECTIONAL ARM MAPS** (in + out combined) · Shift+S switches' : '**6 DIRECTIONAL ARM MAPS** · Shift+S switches'); }
    }
    else if ((k === 'g' || k === 'G') && marks.length) st.showMarks = !st.showMarks;
    else if ((k === 'n' || k === 'N') && marks.length) jumpToMark(nextMarkIndex(1));
    else if ((k === 'b' || k === 'B') && marks.length) jumpToMark(nextMarkIndex(-1));
    else if (k === '1') st.step = 0.005;
    else if (k === '2') st.step = 0.1;
    else if (k === '3') st.step = 0.5;
    else if (k === 'z' || k === 'Z') setCtxLen(st.ctxLen * 0.75);
    else if (k === 'x' || k === 'X') setCtxLen(st.ctxLen / 0.75);
    else if (k === 'a' || k === 'A') { setCtxLen(CTX_DEFAULT); ensureRange(true); }
    else if (k === 'o' || k === 'O') st.histMode = !st.histMode;
    else if (k === 'h' || k === 'H') st.hideWheel = !st.hideWheel;
    else if (k === 'j' || k === 'J') st.histCmap = COLORMAP_ORDER[(COLORMAP_ORDER.indexOf(st.histCmap) + 1) % COLORMAP_ORDER.length];
    else if (k === 'c' || k === 'C') st.perMap = !st.perMap;
    else if (k === 'r' || k === 'R') st.trail = !st.trail;
    else if (k === ' ') togglePlay();
    else if (k === ']') st.speed = SPEEDS[Math.min(SPEEDS.length - 1, SPEEDS.indexOf(st.speed) + 1)];
    else if (k === '[') st.speed = SPEEDS[Math.max(0, SPEEDS.indexOf(st.speed) - 1)];
    else if (k === '.') { unlock(); const L = laps.find((l) => l.startSec > st.t + 0.01); if (L) { st.t = L.startSec; ensureRange(true); } }
    else if (k === ',') { unlock(); const L = [...laps].reverse().find((l) => l.startSec < st.t - 0.01); if (L) { st.t = L.startSec; ensureRange(true); } }
    else if (k === '?') toggleHelp();
    else if (k === 'Escape') { closeGallery(); toggleHelp(false); toggleMarksCard(false); document.querySelectorAll('.menu.open').forEach((o) => o.classList.remove('open')); }
    else handled = false;
    if (handled) { ev.preventDefault(); syncControls(); redraw(); }
  });
  window.addEventListener('resize', redraw);
}


// ------------------------------------------------------------------ layout: resizable / collapsible strips
const LAYOUT_KEY = 'swv_layout_v1';
function saveLayout() {
  const strips = {};
  document.querySelectorAll('.strip').forEach((el) => {
    strips[el.dataset.key] = { grow: parseFloat(el.style.flexGrow) || parseFloat(el.dataset.grow), collapsed: el.classList.contains('collapsed') };
  });
  const tops = {};
  document.querySelectorAll('.tpanel').forEach((el) => { tops[el.dataset.key] = parseFloat(el.style.flexGrow) || parseFloat(el.dataset.grow); });
  localStorage.setItem(LAYOUT_KEY, JSON.stringify({ topPx: $('top').getBoundingClientRect().height, strips, tops,
    topCollapsed: [...document.querySelectorAll('.tpanel.tcollapsed')].map((el) => el.dataset.key), show: st.show,
    topOrder: groupItems('top').map((el) => el.dataset.key), stripOrder: groupItems('strips').map((el) => el.dataset.key) }));
}
function applyLayout(saved) {
  applyOrder('top', saved?.topOrder);
  applyOrder('strips', saved?.stripOrder);
  document.querySelectorAll('.strip').forEach((el) => {
    const cfg = saved?.strips?.[el.dataset.key];
    el.style.flexGrow = cfg?.grow ?? el.dataset.grow;
    el.classList.toggle('collapsed', !!cfg?.collapsed);
    el.querySelector('.collapse').textContent = el.classList.contains('collapsed') ? '+' : '–';
  });
  document.querySelectorAll('.tpanel').forEach((el) => { el.style.flexGrow = saved?.tops?.[el.dataset.key] ?? el.dataset.grow; });
  $('top').style.height = saved?.topPx ? `${saved.topPx}px` : '';
  document.querySelectorAll('.tpanel').forEach((el) => setTopCollapsed(el,
    (saved?.topCollapsed || (saved?.videoCollapsed ? ['video'] : [])).includes(el.dataset.key), false));
  st.show = { info: true, video: true, max: true, zoom: true, dyn2d: true, prob: false, wheel: false, raster: true, mua: true, thmua: false, lfp: true, lin: true, speed: true, axis: true, ...(saved?.show || {}) };
  applyShow();
}
/** checkbox row -> hide/show strips; a handle shows only between two visible strips */
function applyShow() {
  document.querySelectorAll('.strip, .tpanel').forEach((el) => el.classList.toggle('hidden', st.show[el.dataset.key] === false));
  $('axisPanel').classList.toggle('hidden', !st.show.axis);
  document.querySelectorAll('input[data-show]').forEach((cb) => { cb.checked = st.show[cb.dataset.show] !== false; });
  // a resize handle shows only between two visible windows (each group separately)
  for (const g of Object.keys(GROUPS)) {
    const box = $(GROUPS[g].box), rzCls = GROUPS[g].rz;
    box.querySelectorAll(`:scope > .${rzCls}`).forEach((r) => r.classList.add('hidden'));
    groupItems(g).filter((el) => !el.classList.contains('hidden')).slice(1).forEach((el) => {
      let r = el.previousElementSibling;
      while (r && !r.classList.contains(rzCls)) r = r.previousElementSibling;
      if (r) r.classList.remove('hidden');
    });
  }
  redraw();
}
/** video + max-probability panels collapse to a thin labeled vertical bar where they sit */
function setTopCollapsed(el, on, save = true) {
  el.classList.toggle('tcollapsed', on);
  const btn = el.querySelector('.tcollapse');
  if (btn) btn.textContent = on ? '+' : '–';
  if (save) saveLayout();
  redraw();
}
function setupTips() {
  const tip = $('tip');
  document.querySelectorAll('.info').forEach((el) => {
    el.onmouseenter = () => {
      if (!el.dataset.tip) return;
      tip.textContent = el.dataset.tip; tip.style.display = 'block';
      const r = el.getBoundingClientRect(), tw = tip.offsetWidth, th = tip.offsetHeight;
      tip.style.left = `${Math.min(window.innerWidth - tw - 8, r.left)}px`;
      tip.style.top = `${r.bottom + th + 10 > window.innerHeight ? r.top - th - 6 : r.bottom + 6}px`;
    };
    el.onmouseleave = () => { tip.style.display = 'none'; };
  });
}

// ---- window groups: top row (columns) and bottom strips (rows). Windows can be resized (gray handles between
// them), collapsed (–/+), and MOVED within their own group by dragging their title tag.
const GROUPS = {
  top: { box: 'top', item: '.tpanel', rz: 'vresizer', horizontal: true },
  strips: { box: 'strips', item: '.strip', rz: 'resizer', horizontal: false },
};
const DEFAULT_ORDER = {};
const groupItems = (g) => [...$(GROUPS[g].box).querySelectorAll(`:scope > ${GROUPS[g].item}`)];

// handles between windows: dragging trades pixels between the nearest OPEN neighbors; every open item's
// flex-grow is first frozen at its current pixel size
function hookResizer(rz, itemSel, horizontal) {
  rz.onpointerdown = (ev) => {
    const items = [...document.querySelectorAll(itemSel)];
    const isOpen = (el) => !el.classList.contains('collapsed') && !el.classList.contains('hidden') && !el.classList.contains('tcollapsed');
    const before = [...items].reverse().find((el) => el.compareDocumentPosition(rz) & Node.DOCUMENT_POSITION_FOLLOWING && isOpen(el));
    const after = items.find((el) => rz.compareDocumentPosition(el) & Node.DOCUMENT_POSITION_FOLLOWING && isOpen(el));
    if (!before || !after) return;
    const size = (el) => (horizontal ? el.getBoundingClientRect().width : el.getBoundingClientRect().height);
    const sz = new Map(items.map((el) => [el, size(el)]));
    items.forEach((el) => { if (isOpen(el)) el.style.flexGrow = sz.get(el); });
    const p0 = horizontal ? ev.clientX : ev.clientY, sa = sz.get(before), sb = sz.get(after), MIN = horizontal ? 60 : 30;
    rz.classList.add('drag'); rz.setPointerCapture(ev.pointerId);
    rz.onpointermove = (e) => {
      const d = Math.max(MIN - sa, Math.min(sb - MIN, (horizontal ? e.clientX : e.clientY) - p0));
      before.style.flexGrow = sa + d; after.style.flexGrow = sb - d; redraw();
    };
    rz.onpointerup = () => { rz.onpointermove = null; rz.classList.remove('drag'); saveLayout(); redraw(); };
  };
}

/** remove a group's resize handles and put a fresh one between every pair of neighboring windows */
function rebuildResizers(g) {
  const G = GROUPS[g], box = $(G.box);
  box.querySelectorAll(`:scope > .${G.rz}`).forEach((r) => r.remove());
  groupItems(g).slice(1).forEach((el) => {
    const r = document.createElement('div');
    r.className = G.rz;
    box.insertBefore(r, el);
    hookResizer(r, G.item, G.horizontal);
  });
}

/** put a group's windows in the given key order (unknown/new keys keep their default place at the end) */
function applyOrder(g, keys) {
  const box = $(GROUPS[g].box), items = groupItems(g);
  const byKey = new Map(items.map((el) => [el.dataset.key, el]));
  // saved order; windows the save doesn't know (added later, e.g. theta MUA) go right after their default neighbor
  const order = (keys || []).filter((k) => byKey.has(k));
  DEFAULT_ORDER[g].forEach((k, i) => {
    if (order.includes(k)) return;
    const prev = DEFAULT_ORDER[g].slice(0, i).reverse().find((p) => order.includes(p));
    order.splice(prev ? order.indexOf(prev) + 1 : 0, 0, k);
  });
  order.forEach((k) => box.appendChild(byKey.get(k)));
  rebuildResizers(g);
}

/** drag a window by its title tag to a new place in its own group (a pink line shows where it will land) */
function setupMoveDrag() {
  const line = document.createElement('div');
  line.id = 'dropLine';
  document.body.appendChild(line);
  const handles = document.querySelectorAll('.tpanel > .label, .tpanel > .head > .label, .strip > .head > .label');
  handles.forEach((h) => {
    h.classList.add('dragHandle');
    h.title = 'drag to move this window';
    h.onpointerdown = (ev) => {
      ev.preventDefault(); ev.stopPropagation();
      const el = h.closest('.tpanel, .strip'), g = el.classList.contains('tpanel') ? 'top' : 'strips';
      const horiz = GROUPS[g].horizontal, x0 = ev.clientX, y0 = ev.clientY;
      let dragging = false, target;
      h.setPointerCapture(ev.pointerId);
      h.onpointermove = (e) => {
        if (!dragging && Math.hypot(e.clientX - x0, e.clientY - y0) < 6) return;     // a click is not a drag
        dragging = true; el.classList.add('moving');
        const sibs = groupItems(g).filter((s) => s !== el && !s.classList.contains('hidden'));
        target = sibs.find((s) => { const r = s.getBoundingClientRect(); return horiz ? e.clientX < r.left + r.width / 2 : e.clientY < r.top + r.height / 2; }) || null;
        const box = $(GROUPS[g].box).getBoundingClientRect();
        const ref = target ? target.getBoundingClientRect() : sibs.length ? sibs[sibs.length - 1].getBoundingClientRect() : box;
        Object.assign(line.style, horiz
          ? { display: 'block', left: `${(target ? ref.left : ref.right) - 3}px`, top: `${box.top}px`, width: '4px', height: `${box.height}px` }
          : { display: 'block', left: `${box.left}px`, top: `${(target ? ref.top : ref.bottom) - 3}px`, width: `${box.width}px`, height: '4px' });
      };
      h.onpointerup = () => {
        h.onpointermove = null; h.onpointerup = null;
        line.style.display = 'none'; el.classList.remove('moving');
        if (!dragging) return;
        const box = $(GROUPS[g].box);
        if (target) box.insertBefore(el, target); else box.appendChild(el);
        rebuildResizers(g); applyShow(); saveLayout(); redraw();
      };
    };
  });
}

function setupLayout() {
  for (const g of Object.keys(GROUPS)) DEFAULT_ORDER[g] = groupItems(g).map((el) => el.dataset.key);
  let saved = null;
  try { saved = JSON.parse(localStorage.getItem(LAYOUT_KEY)); } catch { saved = null; }
  if (saved?.show && !('dyn2d' in saved.show)) {                    // 2026-12-03: dynamic zoom 2d replaces maze / wheel
    Object.assign(saved.show, { dyn2d: true, prob: false, wheel: false });
  }
  applyLayout(saved);
  document.querySelectorAll('.strip .collapse').forEach((btn) => {
    btn.onclick = (ev) => {
      const el = btn.closest('.strip');
      el.classList.toggle('collapsed');
      btn.textContent = el.classList.contains('collapsed') ? '+' : '–';
      saveLayout(); redraw(); ev.stopPropagation(); btn.blur();
    };
  });
  document.querySelectorAll('input[data-show]').forEach((cb) => {
    cb.onchange = () => { st.show[cb.dataset.show] = cb.checked; applyShow(); saveLayout(); cb.blur(); };
  });
  document.querySelectorAll('.tcollapse').forEach((btn) => {
    const el = btn.closest('.tpanel');
    btn.onclick = (ev) => { setTopCollapsed(el, !el.classList.contains('tcollapsed')); ev.stopPropagation(); btn.blur(); };
    el.addEventListener('click', () => { if (el.classList.contains('tcollapsed')) setTopCollapsed(el, false); });
  });
  $('resetLayoutBtn').onclick = (ev) => { localStorage.removeItem(LAYOUT_KEY); applyLayout(null); redraw(); ev.target.blur(); };

  // handle between the top row and the strips
  const tr = $('topResizer');
  tr.onpointerdown = (ev) => {
    const y0 = ev.clientY, h0 = $('top').getBoundingClientRect().height;
    tr.classList.add('drag'); tr.setPointerCapture(ev.pointerId);
    tr.onpointermove = (e) => {
      $('top').style.height = `${Math.max(140, Math.min(window.innerHeight - 260, h0 + e.clientY - y0))}px`; redraw();
    };
    tr.onpointerup = () => { tr.onpointermove = null; tr.classList.remove('drag'); saveLayout(); redraw(); };
  };

  // any panel size change -> redraw (canvases re-fit themselves)
  const ro = new ResizeObserver(() => redraw());
  document.querySelectorAll('.panel').forEach((el) => ro.observe(el));
}

function toggleHelp(force) {
  const h = $('help'), show = force ?? h.style.display !== 'flex';
  h.style.display = show ? 'flex' : 'none';
}

function setupVideo() {
  if (!M.video?.available) return;
  const v = $('video');
  v.src = DATA + M.video.file + V;
  $('vidCv').style.display = 'block';
  $('novideo').style.display = 'none';
  v.addEventListener('loadedmetadata', () => { lastVideoFrame = -1; redraw(); });
  v.addEventListener('seeked', redraw);              // new frame -> repaint the video window + video backgrounds
  v.addEventListener('loadeddata', redraw);
}

// ------------------------------------------------------------------ start
(async () => {
  dpr = window.devicePixelRatio || 1;
  const tLoad0 = performance.now();
  try {
    await load();
    console.log(`[swv] data loaded in ${Math.round(performance.now() - tLoad0)} ms (${(loadProg.got / 1e6).toFixed(2)} MB fetched, ${M.packed ? 'packed' : 'raw'})`);
  } catch (e) {
    $('loading').innerHTML = `Could not load <code>${DATA}</code>:<br>${e.message}`;
    console.error(e);
    return;
  }
  $('title').textContent = `${M.animal} ${M.date.replace('_', '/')}`;
  document.title = `TADS session browser · ${M.animal} ${M.date.replace('_', '/')}`;
  initGoto();
  // default view = v10's launch for laps 66–69 (Fig 2): range from just before lap 66, reticle in the middle
  const startHere = laps[65] ? laps[65].startSec - 3 : 0;
  st.t = startHere + CTX_DEFAULT / 2;
  readHash();
  ensureLayoutLoaded();
  if (location.hash.includes('t=')) ensureRange(true); else st.c0 = startHere;
  setupLayout(); setupMoveDrag(); setupTips(); setupSlider(); setupControls(); setupRasterRows();
  if (marks.length) {
    $('marksBtn').style.display = '';
    $('marksBtn').textContent = `replays (${marks.length})`;
    $('marksBtn').onclick = (e) => { toggleMarksCard(); e.target.blur(); };
    $('marksClose').onclick = () => toggleMarksCard(false);
    $('marksCard').onclick = (e) => { if (e.target.id === 'marksCard') toggleMarksCard(false); };
    buildMarksCard();
  } syncControls(); setupVideo();
  statusText = `${M.nUnits} units · ${laps.length} laps · ${(M.durationSec / 60).toFixed(1)} min`;
  $('status').textContent = statusText;
  $('loading').style.display = 'none';
  requestAnimationFrame(frame);
})();
