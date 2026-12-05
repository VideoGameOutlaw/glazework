// The rasterizer's coverage maths, mirrored from src/clip.cpp and
// src/raster.cpp: 8-bit sub-pixel snapping, integer edge functions and the
// D3D/GL top-left fill rule. web/test/raster.test.ts checks this file against
// coverage masks produced by the C++ pipeline.

export const SUBPIXEL_BITS = 8;
export const SUBPIXEL = 1 << SUBPIXEL_BITS;

export interface Vec2 {
  x: number;
  y: number;
}

export interface SamplePattern {
  x: number[];
  y: number[];
}

// Sample offsets inside a pixel in 1/256 pixel units (D3D standard patterns).
export const PATTERN_1X: SamplePattern = { x: [128], y: [128] };
export const PATTERN_4X: SamplePattern = { x: [96, 224, 32, 160], y: [32, 96, 160, 224] };

export function pattern(samples: number): SamplePattern {
  return samples === 4 ? PATTERN_4X : PATTERN_1X;
}

// A snapped triangle with positive area (clockwise on a y-down screen).
export interface Tri {
  x: number[];
  y: number[];
  area: number; // twice the area, in 1/256^2 pixel units
  dx: number[];
  dy: number[];
  topLeft: boolean[];
  bias: number[];
  swapped: boolean; // input winding was reversed to make the area positive
}

export function snap(v: number): number {
  return Math.floor(v * SUBPIXEL + 0.5);
}

export function setup(v: Vec2[]): Tri | null {
  let x = v.map((p) => snap(p.x));
  let y = v.map((p) => snap(p.y));
  let area = (x[1] - x[0]) * (y[2] - y[0]) - (y[1] - y[0]) * (x[2] - x[0]);
  if (area === 0) return null;
  const swapped = area < 0;
  if (swapped) {
    x = [x[0], x[2], x[1]];
    y = [y[0], y[2], y[1]];
    area = -area;
  }
  const dx: number[] = [];
  const dy: number[] = [];
  const topLeft: boolean[] = [];
  const bias: number[] = [];
  for (let e = 0; e < 3; e++) {
    const n = (e + 1) % 3;
    dx.push(x[n] - x[e]);
    dy.push(y[n] - y[e]);
    // Top edge: horizontal and running right. Left edge: running up.
    const tl = dy[e] < 0 || (dy[e] === 0 && dx[e] > 0);
    topLeft.push(tl);
    bias.push(tl ? 0 : -1);
  }
  return { x, y, area, dx, dy, topLeft, bias, swapped };
}

// Edge function of edge e at a sample position given in 1/256 pixel units.
export function edge(t: Tri, e: number, sx: number, sy: number): number {
  return t.dx[e] * (sy - t.y[e]) - t.dy[e] * (sx - t.x[e]);
}

export function covers(t: Tri, sx: number, sy: number): boolean {
  for (let e = 0; e < 3; e++) {
    if (edge(t, e, sx, sy) + t.bias[e] < 0) return false;
  }
  return true;
}

// Per-pixel bit masks (bit s = sample s covered), row-major.
export function coverage(t: Tri | null, width: number, height: number, samples: number): number[] {
  const out = new Array<number>(width * height).fill(0);
  if (!t) return out;
  const p = pattern(samples);
  for (let py = 0; py < height; py++) {
    for (let px = 0; px < width; px++) {
      let mask = 0;
      for (let s = 0; s < p.x.length; s++) {
        if (covers(t, px * SUBPIXEL + p.x[s], py * SUBPIXEL + p.y[s])) mask |= 1 << s;
      }
      out[py * width + px] = mask;
    }
  }
  return out;
}

// Tiles whose rectangle the triangle can touch: bounding box, minus tiles that
// one edge function proves are entirely outside (same test as the binner).
export function binnedTiles(t: Tri, width: number, height: number, tile: number): number[] {
  const tilesX = Math.ceil(width / tile);
  const minx = Math.max(0, Math.min(...t.x) >> SUBPIXEL_BITS);
  const maxx = Math.min(width - 1, Math.max(...t.x) >> SUBPIXEL_BITS);
  const miny = Math.max(0, Math.min(...t.y) >> SUBPIXEL_BITS);
  const maxy = Math.min(height - 1, Math.max(...t.y) >> SUBPIXEL_BITS);
  const out: number[] = [];
  if (minx > maxx || miny > maxy) return out;
  for (let ty = Math.floor(miny / tile); ty <= Math.floor(maxy / tile); ty++) {
    for (let tx = Math.floor(minx / tile); tx <= Math.floor(maxx / tile); tx++) {
      const x0 = tx * tile * SUBPIXEL;
      const x1 = (tx + 1) * tile * SUBPIXEL;
      const y0 = ty * tile * SUBPIXEL;
      const y1 = (ty + 1) * tile * SUBPIXEL;
      let outside = false;
      for (let e = 0; e < 3 && !outside; e++) {
        const cx = t.dy[e] > 0 ? x0 : x1;
        const cy = t.dx[e] > 0 ? y1 : y0;
        if (edge(t, e, cx, cy) + t.bias[e] < 0) outside = true;
      }
      if (!outside) out.push(ty * tilesX + tx);
    }
  }
  return out;
}
