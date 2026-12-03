// ratsprite.js — the running Long Evans rat for the center of the wheel ring (design L3 from
// design/rat_wheel_contact_sheet_v2.html, picked by Brian 2026-12-03): hooded coat (black head + shoulders, white body,
// black stripe down the back), pink nose / inner ear / tail, 4-frame gait, pixel art at 40 px, FACING RIGHT (a rat
// running right turns its wheel clockwise, like the time ring).

const LEG = [   // per frame: foot x offsets [near, far] + lifts [near, far] for front (f) and hind (h) legs; body bob
  { f: [-9, -5], fl: [0, 1.5], h: [8, 4], hl: [0, 1.5], bob: 0 },     // stretched
  { f: [2, 4], fl: [3.5, 3], h: [-3, -1], hl: [3.5, 3], bob: -2.5 },  // gathered, all feet up
  { f: [7, 4], fl: [0, 1.5], h: [-9, -5], hl: [0, 1.5], bob: 0 },     // push
  { f: [-2, 1], fl: [2.5, 0.5], h: [3, 0], hl: [0.5, 2.5], bob: 1 },  // land
];

/** draw the rat (facing LEFT, 100 x 100 units) for gait frame fr */
function longEvans(g, fr, dy = -8) {
  const L = LEG[fr % LEG.length], by = 70 + L.bob + dy, bx = 52, dark = '#1f1f22', white = '#f6f6f6', pink = '#f2a0b6';
  g.lineCap = 'round'; g.lineJoin = 'round';
  const floor = by + 15.5 - L.bob;
  const leg = (x0, y0, dx, lift, col, w) => { g.strokeStyle = col; g.lineWidth = w; g.beginPath(); g.moveTo(x0, y0);
    g.quadraticCurveTo(x0 + dx * 0.25, y0 + 5, x0 + dx, floor - lift); g.stroke(); };
  leg(bx - 10, by + 5, L.f[1], L.fl[1], '#cfcfd4', 2.6); leg(bx + 9, by + 5, L.h[1], L.hl[1], '#cfcfd4', 2.6);
  const wave = [3, -2, 2, -1][fr % 4];
  g.strokeStyle = pink; g.lineWidth = 3.8; g.beginPath(); g.moveTo(bx + 15, by + 2);
  g.bezierCurveTo(bx + 25, by - 2 + wave, bx + 31, by + 8 - wave, bx + 41, by + 3 + wave); g.stroke();
  const bodyPath = () => { g.beginPath(); g.ellipse(bx, by, 17, 10.5, -0.05, 0, Math.PI * 2); };
  g.fillStyle = white; bodyPath(); g.fill();
  g.save(); bodyPath(); g.clip();
  g.fillStyle = dark; g.fillRect(bx - 20, by - 12, 11, 24);                                  // hood over the shoulders
  g.beginPath(); g.ellipse(bx + 3, by - 8.5, 17, 4.6, -0.04, 0, Math.PI * 2); g.fill();       // stripe along the back
  g.restore();
  g.fillStyle = dark; g.beginPath();                                                          // head
  g.moveTo(bx - 10, by - 8); g.quadraticCurveTo(bx - 22, by - 9, bx - 31, by + 2); g.quadraticCurveTo(bx - 20, by + 8, bx - 9, by + 7);
  g.closePath(); g.fill();
  g.fillStyle = dark; g.beginPath(); g.ellipse(bx - 14, by - 9, 4.4, 5.2, -0.4, 0, Math.PI * 2); g.fill();   // ear
  g.fillStyle = pink; g.beginPath(); g.ellipse(bx - 14, by - 9, 2.4, 3.1, -0.4, 0, Math.PI * 2); g.fill();
  g.fillStyle = '#d9d9e6'; g.beginPath(); g.arc(bx - 21, by - 2.8, 1.5, 0, Math.PI * 2); g.fill();          // eye glint
  g.fillStyle = pink; g.beginPath(); g.arc(bx - 31, by + 2, 2, 0, Math.PI * 2); g.fill();                    // nose
  leg(bx - 8, by + 6, L.f[0], L.fl[0], '#e4e4e8', 3); leg(bx + 11, by + 6, L.h[0], L.hl[0], '#e4e4e8', 3);
}

/** the 4 gait frames as crisp pixel sprites (n x n, facing right); draw them scaled with imageSmoothingEnabled = false */
export function makeRatFrames(n = 40) {
  const out = [];
  for (let fr = 0; fr < LEG.length; fr++) {
    const c = new OffscreenCanvas(n, n), g = c.getContext('2d');
    g.translate(n, 0); g.scale(-n / 100, n / 100);                // facing right = mirrored
    longEvans(g, fr);
    const id = g.getImageData(0, 0, n, n);
    for (let i = 3; i < id.data.length; i += 4) id.data[i] = id.data[i] > 110 ? 255 : 0;   // hard pixel edges
    g.putImageData(id, 0, 0);
    out.push(c);
  }
  return out;
}
export const RAT_FPS = 8;   // gait frames per second of SESSION time (animates as the browser moves; still when stopped)
