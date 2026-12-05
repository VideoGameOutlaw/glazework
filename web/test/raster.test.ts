// Checks the TypeScript coverage maths against masks rendered by the C++
// pipeline (web/test/fixture.json, regenerate with `glazework fixture`).
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { coverage, setup, binnedTiles, type Vec2 } from "../src/raster.ts";

interface Fixture {
  width: number;
  height: number;
  samples: number;
  triangles: { v: number[][]; masks: number[] }[];
}

const fixture: Fixture = JSON.parse(readFileSync(new URL("./fixture.json", import.meta.url), "utf8"));

test("TypeScript coverage equals the C++ rasterizer on every fixture triangle", () => {
  assert.ok(fixture.triangles.length >= 8);
  for (const [i, tri] of fixture.triangles.entries()) {
    const v: Vec2[] = tri.v.map(([x, y]) => ({ x, y }));
    const got = coverage(setup(v), fixture.width, fixture.height, fixture.samples);
    assert.deepEqual(got, tri.masks, `triangle ${i}`);
  }
});

test("shared edges are covered exactly once (watertight)", () => {
  const W = 24;
  const H = 16;
  const pts: Vec2[] = [
    { x: 0, y: 0 }, { x: 11.5, y: 0 }, { x: 24, y: 0 },
    { x: 0, y: 7.5 }, { x: 12.5, y: 8.5 }, { x: 24, y: 6.5 },
    { x: 0, y: 16 }, { x: 10.5, y: 16 }, { x: 24, y: 16 },
  ];
  const tris = [[0, 1, 4], [0, 4, 3], [1, 2, 5], [1, 5, 4], [3, 4, 7], [3, 7, 6], [4, 5, 8], [4, 8, 7]];
  for (const samples of [1, 4]) {
    const counts = new Array<number>(W * H * samples).fill(0);
    for (const [a, b, c] of tris) {
      const masks = coverage(setup([pts[a], pts[b], pts[c]]), W, H, samples);
      masks.forEach((m, p) => {
        for (let s = 0; s < samples; s++) if (m & (1 << s)) counts[p * samples + s]++;
      });
    }
    assert.ok(counts.every((n) => n === 1), `samples=${samples}: every sample covered exactly once`);
  }
});

test("top-left rule on a rectangle through pixel centres", () => {
  const a = { x: 1.5, y: 1.5 };
  const b = { x: 3.5, y: 1.5 };
  const c = { x: 3.5, y: 3.5 };
  const d = { x: 1.5, y: 3.5 };
  const m1 = coverage(setup([a, b, c]), 6, 5, 1);
  const m2 = coverage(setup([a, c, d]), 6, 5, 1);
  const covered: string[] = [];
  m1.forEach((m, i) => {
    if (m | m2[i]) covered.push(`${i % 6},${Math.floor(i / 6)}`);
  });
  assert.deepEqual(covered, ["1,1", "2,1", "1,2", "2,2"]);
});

test("binning never drops a tile that has covered samples", () => {
  const t = setup([{ x: 2.2, y: 30.1 }, { x: 60.3, y: 3.7 }, { x: 33.9, y: 61.2 }]);
  assert.ok(t);
  const tiles = new Set(binnedTiles(t, 64, 64, 8));
  const masks = coverage(t, 64, 64, 4);
  masks.forEach((m, p) => {
    if (m) assert.ok(tiles.has(Math.floor(Math.floor(p / 64) / 8) * 8 + Math.floor((p % 64) / 8)));
  });
  assert.ok(tiles.size < 64, "some tiles rejected");
});
