// packing.js — lossless packing used for the published copy (dist/), shared by the page, tools/pack.mjs
// and test/validate_pack.mjs (browser + Node, no dependencies).
//
//  * every binary file is gzipped ahead of time (hosts like GitHub Pages don't compress binary types);
//    gunzip() checks the gzip magic bytes, so a host that already decompressed the response is also fine
//  * spikes are stored per unit as GAPS between consecutive spike times (20 kHz samples, first gap from 0),
//    each gap as a LEB128 varint (7 bits per byte, high bit = "more bytes follow"), then gzipped:
//    8.6 MB -> 4.6 MB for TinyTim 12_07, with every spike time recovered exactly.
//  * format 'varint-planes' (default since 2026-12-01): the same varint bytes, regrouped by position — all 1st bytes,
//    then all 2nd bytes, ... — before gzip: 4.63 -> 4.18 MB (a rough entropy floor is ~4.12 MB). Header: 4 x uint32
//    plane lengths (little-endian), then the planes.

export const isGzip = (u8) => u8.length > 2 && u8[0] === 0x1f && u8[1] === 0x8b;

/** gunzip an ArrayBuffer if it is gzip data (browser DecompressionStream, or Node zlib) */
export async function gunzip(buf) {
  const u8 = new Uint8Array(buf);
  if (!isGzip(u8)) return buf;
  if (typeof DecompressionStream !== 'undefined') {
    const stream = new Blob([u8]).stream().pipeThrough(new DecompressionStream('gzip'));
    return await new Response(stream).arrayBuffer();
  }
  const { gunzipSync } = await import('node:zlib');
  const out = gunzipSync(u8);
  return out.buffer.slice(out.byteOffset, out.byteOffset + out.byteLength);
}

/** encode spike times (Uint32Array, grouped by unit per unitOffsets) as varint gaps -> Uint8Array */
export function encodeSpikeGaps(spikes, unitOffsets) {
  const out = new Uint8Array(spikes.length * 5);       // worst case 5 bytes per uint32
  let n = 0;
  for (let u = 0; u + 1 < unitOffsets.length; u++) {
    let prev = 0;
    for (let i = unitOffsets[u]; i < unitOffsets[u + 1]; i++) {
      let v = spikes[i] - prev;
      if (v < 0) throw new Error(`spikes of unit ${u} not sorted at index ${i}`);
      prev = spikes[i];
      while (v >= 0x80) { out[n++] = (v & 0x7f) | 0x80; v = Math.floor(v / 128); }
      out[n++] = v;
    }
  }
  return out.slice(0, n);
}

/** decode varint gaps back to absolute spike times (Uint32Array, nSpikes = unitOffsets[last]) */
export function decodeSpikeGaps(bytes, unitOffsets) {
  const nSpk = unitOffsets[unitOffsets.length - 1];
  const sp = new Uint32Array(nSpk);
  let p = 0;
  for (let u = 0; u + 1 < unitOffsets.length; u++) {
    let prev = 0;
    for (let i = unitOffsets[u]; i < unitOffsets[u + 1]; i++) {
      let v = 0, mul = 1, b;
      do { b = bytes[p++]; v += (b & 0x7f) * mul; mul *= 128; } while (b & 0x80);
      prev += v;
      sp[i] = prev;
    }
  }
  if (p !== bytes.length) throw new Error(`spike stream: used ${p} of ${bytes.length} bytes`);
  return sp;
}

/** varint gaps regrouped into byte planes (plane k = the k-th byte of every gap that has one); 16-byte header */
export function encodeSpikeGapPlanes(spikes, unitOffsets) {
  const planes = [[], [], [], [], []];
  for (let u = 0; u + 1 < unitOffsets.length; u++) {
    let prev = 0;
    for (let i = unitOffsets[u]; i < unitOffsets[u + 1]; i++) {
      let v = spikes[i] - prev, k = 0;
      if (v < 0) throw new Error(`spikes of unit ${u} not sorted at index ${i}`);
      prev = spikes[i];
      while (v >= 0x80) { planes[k++].push((v & 0x7f) | 0x80); v = Math.floor(v / 128); }
      planes[k].push(v);
    }
  }
  if (planes[4].length) throw new Error('gap needs 5 varint bytes (> 2^28 samples)');
  const n = planes.slice(0, 4).map((p) => p.length), out = new Uint8Array(16 + n.reduce((a, b) => a + b, 0));
  new DataView(out.buffer).setUint32(0, n[0], true); new DataView(out.buffer).setUint32(4, n[1], true);
  new DataView(out.buffer).setUint32(8, n[2], true); new DataView(out.buffer).setUint32(12, n[3], true);
  let o = 16; for (let k = 0; k < 4; k++) { out.set(planes[k], o); o += n[k]; }
  return out;
}

/** inverse of encodeSpikeGapPlanes -> absolute spike times (Uint32Array) */
export function decodeSpikeGapPlanes(bytes, unitOffsets) {
  const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const n = [dv.getUint32(0, true), dv.getUint32(4, true), dv.getUint32(8, true), dv.getUint32(12, true)];
  const ptr = [16, 16 + n[0], 16 + n[0] + n[1], 16 + n[0] + n[1] + n[2]];
  const end = ptr[3] + n[3];
  if (end !== bytes.length) throw new Error(`spike planes: header says ${end} bytes, got ${bytes.length}`);
  const sp = new Uint32Array(unitOffsets[unitOffsets.length - 1]);
  for (let u = 0; u + 1 < unitOffsets.length; u++) {
    let prev = 0;
    for (let i = unitOffsets[u]; i < unitOffsets[u + 1]; i++) {
      let v = 0, mul = 1, k = 0, b;
      do { b = bytes[ptr[k]++]; v += (b & 0x7f) * mul; mul *= 128; k++; } while (b & 0x80);
      prev += v; sp[i] = prev;
    }
  }
  return sp;
}
