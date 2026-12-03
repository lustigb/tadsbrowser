// theta.js — the MUA theta filter of na_browseDecode_v10 / swv_exportTheta, ported exactly:
//   [b, a] = butter(3, [6 10] / 100, 'bandpass');  y = filtfilt(b, a, mua)   (mua at 200 Hz = 5 ms decode bins)
// filtfilt (MATLAB R2025b ffOneChanCat): pad 18 samples (3 x filter order) at each end by odd reflection,
// filter forward with steady-state initial conditions zi * first sample, reverse, filter again, reverse, trim.
// Coefficients + zi printed from MATLAB (%.17g). Checked: test/validate_theta.mjs vs MATLAB's filtfilt output.
export const THETA_B = [0.00021960621122536279, 0, -0.00065881863367608842, 0, 0.00065881863367608842, 0, -0.00021960621122536279];
export const THETA_A = [1, -5.5792349065316751, 13.13376752725279, -16.691333868087447, 12.077078233157337, -4.7177344021526677, 0.77763856023807831];
export const THETA_ZI = [-0.00021960621122559649, -0.00021960621122429254, 0.00043921242244872641, 0.00043921242245262726, -0.0002196062112262836, -0.00021960621122518105];

/** MATLAB filter(b, a, x, z0) (direct form II transposed), in place into y */
function filt(b, a, x, z0, y) {
  const m = b.length, z = Float64Array.from(z0);
  for (let n = 0; n < x.length; n++) {
    const xn = x[n], yn = b[0] * xn + z[0];
    for (let i = 1; i < m - 1; i++) z[i - 1] = b[i] * xn + z[i] - a[i] * yn;
    z[m - 2] = b[m - 1] * xn - a[m - 1] * yn;
    y[n] = yn;
  }
  return y;
}

/** zero-phase 6-10 Hz band-pass of x (Float64Array-like), = MATLAB filtfilt(THETA_B, THETA_A, x) */
export function filtfiltTheta(x) {
  const L = 18, n = x.length, N = n + 2 * L, xp = new Float64Array(N);
  for (let i = 0; i < L; i++) xp[i] = 2 * x[0] - x[L - i];                  // 2*x(1) - x(L+1:-1:2)
  for (let i = 0; i < n; i++) xp[L + i] = x[i];
  for (let i = 0; i < L; i++) xp[L + n + i] = 2 * x[n - 1] - x[n - 2 - i];  // 2*x(end) - x(end-1:-1:end-L)
  const y1 = filt(THETA_B, THETA_A, xp, THETA_ZI.map((z) => z * xp[0]), new Float64Array(N));
  y1.reverse();
  const y2 = filt(THETA_B, THETA_A, y1, THETA_ZI.map((z) => z * y1[0]), new Float64Array(N));
  y2.reverse();
  return y2.subarray(L, L + n);
}
