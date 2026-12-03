// decoder.js — memoryless Poisson Bayesian decoder, a line-by-line port of
// neuralanalysis/na_binSpikes.m + na_decodeBayes.m (as used by na_launchBrowserSmart).
// Works in the browser and in Node (ES module, no dependencies).
//
// BINNING (na_binSpikes, windowMs=20, stepMs=5):
//   edges E_j = edgeStart + step*j   (20 kHz samples; edgeStart = 1, step = 100), j = 0,1,2,...
//   hist_j    = #spikes in [E_j, E_{j+1})                       (histc)
//   count_j   = hist_{j-1} + hist_j + hist_{j+1} + hist_{j+2}   (conv(hist, ones(1,4), 'same'))
//             = #spikes in [E_{j-1}, E_{j+3})
//   time_j    = E_j / 20000 s
//   General: windowRatio w = round(windowMs/stepMs); conv 'same' with an even/odd kernel
//   of length w covers hist_{j - floor((w-1)/2)} .. hist_{j + ceil((w-1)/2)}... see lo/hi below.
//
// DECODE (na_decodeBayes, minActive=1):
//   logLambda[u,p] = log(rate[u,p]*dt), -450 where rate == 0
//   logPost[p]     = sum_u n_u * logLambda[u,p] - dt*sum_u rate[u,p]
//   posterior      = exp(logPost - max) / sum;   NaN row if fewer than minActive units fired.

export class BayesDecoder {
  /**
   * @param {Float32Array} maps   nUnits*nPos, row-major (one row per unit), NaN already 0
   * @param {number} nUnits
   * @param {number} nPos
   * @param {Uint32Array} spikes  all spike times (20 kHz samples), grouped by unit
   * @param {number[]} unitOffsets  length nUnits+1
   * @param {object} p  {srateSpike, edgeStartSample, windowMs, stepMs, minActive, logZeroCap}
   */
  constructor(maps, nUnits, nPos, spikes, unitOffsets, p) {
    this.nUnits = nUnits;
    this.nPos = nPos;
    this.spikes = spikes;
    this.unitOffsets = unitOffsets;
    this.srate = p.srateSpike ?? 20000;
    this.edgeStart = p.edgeStartSample ?? 1;
    this.minActive = p.minActive ?? 1;
    this.logZeroCap = p.logZeroCap ?? -450;
    this.maps = maps;
    this.setBinning(p.windowMs ?? 20, p.stepMs ?? 5);
  }

  setMaps(maps) { this.maps = maps; this._prepLambda(); }

  /** Decode from a SUBSET of units: mask[u] = 1 keeps unit u (null = all units). Excluded units add neither spikes
   *  nor expected spikes, so this equals na_decodeBayes given only the kept units' counts + maps (validated:
   *  test/validate_decode.mjs linsub). nActive counts kept units only. */
  setUnitMask(mask) {
    const key = mask ? Array.from(mask).join('') : '';
    if (key === (this._maskKey || '')) return;
    this.unitMask = mask; this._maskKey = key; this._prepLambda();
  }

  setBinning(windowMs, stepMs) {
    this.windowMs = windowMs;
    this.stepMs = stepMs;
    this.step = Math.round((stepMs / 1000) * this.srate);
    this.w = Math.round(windowMs / stepMs);
    // conv(x, ones(1,w), 'same'): same(i) = full(i + floor(w/2)) = sum x(i+floor(w/2)-w+1 .. i+floor(w/2))
    this.hi = Math.floor(this.w / 2);          // last hist bin included, relative to j
    this.lo = this.hi - this.w + 1;            // first hist bin included, relative to j
    this.dt = windowMs / 1000;
    this._prepLambda();
  }

  _prepLambda() {
    const { nUnits, nPos, maps, dt } = this;
    this.logLambda = new Float64Array(nUnits * nPos);
    this.sumLambda = new Float64Array(nPos);
    const keep = (u) => !this.unitMask || this.unitMask[u];
    for (let u = 0; u < nUnits; u++) {
      for (let p = 0; p < nPos; p++) {
        const r = maps[u * nPos + p];
        const v = Math.log(r * dt);
        this.logLambda[u * nPos + p] = Number.isFinite(v) ? v : this.logZeroCap;
        if (keep(u)) this.sumLambda[p] += r;   // summed first, scaled below (as dt*sum(rateMaps,1))
      }
    }
    for (let p = 0; p < nPos; p++) this.sumLambda[p] *= dt;
    // positions where EVERY unit's rate is 0 (2D: cells never visited) all get the SAME log-posterior,
    // sum_u n_u * logZeroCap (their expected-spike term is 0). So they are scored once per bin, analytically, and
    // filled with that one value — exact (they CAN win: when every real position has a spiking zero-rate unit).
    // ~2.6x less work for the 2D maps.
    const act = [], empty = [];
    for (let p = 0; p < nPos; p++) {
      let any = false;
      for (let u = 0; u < nUnits && !any; u++) any = keep(u) && maps[u * nPos + p] > 0;
      (any ? act : empty).push(p);
    }
    this.activePos = empty.length ? Int32Array.from(act) : null;
    this.emptyPos = empty.length ? Int32Array.from(empty) : null;
  }

  /** index of first bin j with E_j >= sample */
  binAtOrAfterSample(s) { return Math.max(0, Math.ceil((s - this.edgeStart) / this.step)); }
  binTimeSec(j) { return (this.edgeStart + this.step * j) / this.srate; }
  /** first bin whose time is >= tSec */
  binAtOrAfterSec(tSec) { return this.binAtOrAfterSample(tSec * this.srate - 1e-9); }

  _lowerBound(arr, a, b, x) {   // first index in [a,b) with arr[i] >= x
    while (a < b) { const m = (a + b) >>> 1; if (arr[m] < x) a = m + 1; else b = m; }
    return a;
  }

  /**
   * Spike counts for bins j0..j0+nBins-1.
   * @returns {{counts: Uint16Array, nActive: Uint16Array}} counts is nBins*nUnits (bin-major)
   */
  countWindow(j0, nBins) {
    const { nUnits, spikes, unitOffsets, step, edgeStart, lo, hi } = this;
    const counts = new Uint16Array(nBins * nUnits);
    const nActive = new Uint16Array(nBins);
    // window of bin j = [E_{j+lo}, E_{j+hi+1}); hist bins below 0 are conv zero-padding
    for (let u = 0; u < nUnits; u++) {
      if (this.unitMask && !this.unitMask[u]) continue;             // excluded unit: no spikes counted
      const a = unitOffsets[u], b = unitOffsets[u + 1];
      // histogram the 5 ms bins touched by this window, then slide the w-wide sum
      const h0 = j0 + lo, nH = nBins + this.w - 1;
      const hist = new Uint32Array(nH);
      const sFirst = edgeStart + step * Math.max(h0, 0);
      let i = this._lowerBound(spikes, a, b, sFirst);
      const sEnd = edgeStart + step * (h0 + nH);
      for (; i < b && spikes[i] < sEnd; i++) {
        const k = Math.floor((spikes[i] - edgeStart) / step) - h0;
        if (k >= 0) hist[k]++;
      }
      let run = 0;
      for (let k = 0; k < this.w - 1; k++) run += hist[k];
      for (let j = 0; j < nBins; j++) {
        run += hist[j + this.w - 1];
        if (run > 0) { counts[j * nUnits + u] = run; nActive[j]++; }
        run -= hist[j];
      }
    }
    return { counts, nActive };
  }

  /**
   * Decode bins j0..j0+nBins-1.
   * @returns {{post: Float32Array, nActive: Uint16Array, peak: Int32Array}}
   *   post is nBins*nPos (bin-major); NaN rows where nActive < minActive; peak = -1 there
   */
  /**
   * Decode bins j0..j0+nBins-1.
   * segBounds (optional, e.g. [0,80,132,...,392]): ALSO return `postSeg`, each segment normalized on its own =
   * na_decodeBayes run on that segment's maps alone, concatenated (MATLAB browser's "individual maps", I key).
   * Same log-likelihoods, so no extra decoding: only the max-subtraction and normalization are per segment.
   * @returns {{post, nActive, peak, postSeg?}} post / postSeg are nBins*nPos (bin-major); NaN rows where
   *   nActive < minActive; peak = joint MAP bin (-1 there)
   */
  decodeWindow(j0, nBins, segBounds = null) {
    const { nUnits, nPos, logLambda, sumLambda } = this;
    const { counts, nActive } = this.countWindow(j0, nBins);
    const post = new Float32Array(nBins * nPos);
    const postSeg = segBounds ? new Float32Array(nBins * nPos) : null;
    const peak = new Int32Array(nBins);
    const lp = new Float64Array(nPos), ex = new Float64Array(nPos);
    for (let j = 0; j < nBins; j++) {
      const row = j * nPos;
      if (nActive[j] < this.minActive) {
        post.fill(NaN, row, row + nPos); if (postSeg) postSeg.fill(NaN, row, row + nPos);
        peak[j] = -1; continue;
      }
      const AP = segBounds ? null : this.activePos;      // sparse path (2D maps): visited positions only
      if (AP) {
        const m = AP.length, EP = this.emptyPos, cap = this.logZeroCap;
        let lpE = -0;                                    // shared log-posterior of every all-zero-rate position
        for (let q = 0; q < m; q++) lp[AP[q]] = -sumLambda[AP[q]];
        for (let u = 0; u < nUnits; u++) {
          const n = counts[j * nUnits + u];
          if (n === 0) continue;
          const L = u * nPos;
          for (let q = 0; q < m; q++) { const p = AP[q]; lp[p] += n * logLambda[L + p]; }
          lpE += n * cap;
        }
        let mx = lpE;
        for (let q = 0; q < m; q++) if (lp[AP[q]] > mx) mx = lp[AP[q]];
        const eE = Math.exp(lpE - mx);
        let s = 0;
        for (let q = 0; q < m; q++) { const p = AP[q]; ex[p] = Math.exp(lp[p] - mx); s += ex[p]; }
        s += eE * EP.length;
        if (s === 0) s = 1;
        const vE = eE / s;
        if (vE !== 0) for (let q = 0; q < EP.length; q++) post[row + EP[q]] = vE;   // else they stay 0
        let best = -1, bv = -1;
        for (let q = 0; q < m; q++) { const p = AP[q], v = ex[p] / s; post[row + p] = v; if (v > bv) { bv = v; best = p; } }
        // MATLAB max -> FIRST index among equal maxima
        if (vE > bv || (vE === bv && EP[0] < best)) best = EP[0];
        peak[j] = best;
        continue;
      }
      for (let p = 0; p < nPos; p++) lp[p] = -sumLambda[p];
      for (let u = 0; u < nUnits; u++) {
        const n = counts[j * nUnits + u];
        if (n === 0) continue;
        const L = u * nPos;
        for (let p = 0; p < nPos; p++) lp[p] += n * logLambda[L + p];
      }
      // joint posterior (na_decodeBayes on all maps)
      let mx = -Infinity;
      for (let p = 0; p < nPos; p++) if (lp[p] > mx) mx = lp[p];
      let s = 0;
      for (let p = 0; p < nPos; p++) { ex[p] = Math.exp(lp[p] - mx); s += ex[p]; }
      if (s === 0) s = 1;
      let best = 0, bv = -1;
      for (let p = 0; p < nPos; p++) {
        const v = ex[p] / s;
        post[row + p] = v;
        if (v > bv) { bv = v; best = p; }
      }
      peak[j] = best;
      // per-segment posterior (na_decodeBayes on each segment's maps separately)
      if (postSeg) {
        for (let g = 0; g + 1 < segBounds.length; g++) {
          const a = segBounds[g], b = segBounds[g + 1];
          let m2 = -Infinity;
          for (let p = a; p < b; p++) if (lp[p] > m2) m2 = lp[p];
          let s2 = 0;
          for (let p = a; p < b; p++) { ex[p] = Math.exp(lp[p] - m2); s2 += ex[p]; }
          if (s2 === 0) s2 = 1;
          for (let p = a; p < b; p++) postSeg[row + p] = ex[p] / s2;
        }
      }
    }
    return postSeg ? { post, nActive, peak, postSeg } : { post, nActive, peak };
  }
}
