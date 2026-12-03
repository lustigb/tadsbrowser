// colormaps.js — 256-entry RGB lookup tables (Uint8Array, 3*256) for the posterior.
// Names follow the MATLAB browser's J key (jet / turbo / parula); the web cycle is turbo / parula (no jet),
// plus 'gray' (white -> black), which prints well.

function fromAnchors(anchors) {
  const lut = new Uint8Array(256 * 3);
  const n = anchors.length - 1;
  for (let i = 0; i < 256; i++) {
    const x = (i / 255) * n, k = Math.min(Math.floor(x), n - 1), f = x - k;
    for (let c = 0; c < 3; c++) {
      lut[i * 3 + c] = Math.round(255 * (anchors[k][c] * (1 - f) + anchors[k + 1][c] * f));
    }
  }
  return lut;
}

function jet() {
  const lut = new Uint8Array(256 * 3);
  for (let i = 0; i < 256; i++) {
    const x = i / 255;
    lut[i * 3] = Math.round(255 * Math.max(0, Math.min(1, 1.5 - Math.abs(4 * x - 3))));
    lut[i * 3 + 1] = Math.round(255 * Math.max(0, Math.min(1, 1.5 - Math.abs(4 * x - 2))));
    lut[i * 3 + 2] = Math.round(255 * Math.max(0, Math.min(1, 1.5 - Math.abs(4 * x - 1))));
  }
  return lut;
}

function turbo() {
  // Polynomial approximation of Google's Turbo (Mikhailov 2019)
  const lut = new Uint8Array(256 * 3);
  for (let i = 0; i < 256; i++) {
    const x = i / 255;
    const r = 0.13572138 + x * (4.61539260 + x * (-42.66032258 + x * (132.13108234 + x * (-152.94239396 + x * 59.28637943))));
    const g = 0.09140261 + x * (2.19418839 + x * (4.84296658 + x * (-14.18503333 + x * (4.27729857 + x * 2.82956604))));
    const b = 0.10667330 + x * (12.64194608 + x * (-60.58204836 + x * (110.36276771 + x * (-89.90310912 + x * 27.34824973))));
    lut[i * 3] = Math.round(255 * Math.max(0, Math.min(1, r)));
    lut[i * 3 + 1] = Math.round(255 * Math.max(0, Math.min(1, g)));
    lut[i * 3 + 2] = Math.round(255 * Math.max(0, Math.min(1, b)));
  }
  return lut;
}

// MATLAB parula sampled at 9 points (close approximation)
const PARULA = [[0.2422, 0.1504, 0.6603], [0.2803, 0.2782, 0.9221], [0.2440, 0.4358, 0.9988],
  [0.1540, 0.5902, 0.9218], [0.0297, 0.7082, 0.8163], [0.1938, 0.7758, 0.6251],
  [0.5044, 0.7993, 0.3480], [0.8634, 0.7406, 0.1596], [0.9769, 0.9839, 0.0805]];

// MATLAB's 1 - bone: white at 0 -> near-black at 1 (the browser's linear-posterior colormap)
function invBone() {
  const lut = new Uint8Array(256 * 3);
  const cl = (v) => Math.max(0, Math.min(1, v));
  for (let i = 0; i < 256; i++) {
    const x = i / 255;
    const hr = cl(x * 8 / 3), hg = cl(x * 8 / 3 - 1), hb = cl(x * 4 - 3);    // hot
    const r = (7 * x + hb) / 8, g = (7 * x + hg) / 8, b = (7 * x + hr) / 8;  // bone = (7*gray + fliplr(hot))/8
    lut[i * 3] = Math.round(255 * (1 - r)); lut[i * 3 + 1] = Math.round(255 * (1 - g)); lut[i * 3 + 2] = Math.round(255 * (1 - b));
  }
  return lut;
}

export const COLORMAPS = {
  invbone: invBone(),
  jet: jet(),
  turbo: turbo(),
  parula: fromAnchors(PARULA),
  gray: fromAnchors([[1, 1, 1], [0, 0, 0]]),
  hot: fromAnchors([[0.0416, 0, 0], [1, 0, 0], [1, 1, 0], [1, 1, 1]]),   // instant-mode 2D, as in v10
};
export const COLORMAP_ORDER = ['turbo', 'parula'];   // J key cycle (range / theta colors); jet dropped (Brian 2026-12-02: turbo instead)
