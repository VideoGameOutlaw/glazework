// Interactive Canvas 2D explainer for tile binning, edge functions, sample
// patterns and the top-left fill rule. All coverage comes from raster.ts.
import { binnedTiles, coverage, pattern, setup, SUBPIXEL, type Tri, type Vec2 } from "./raster.ts";

const GRID_W = 16;
const GRID_H = 12;
const TILE = 4; // tile size in the explainer (the renderer uses 32)

interface State {
  tris: Vec2[][];
  samples: number;
  showTiles: boolean;
  drag: { t: number; v: number } | null;
}

const PRESETS: Record<string, Vec2[][]> = {
  single: [[{ x: 2.3, y: 1.6 }, { x: 13.4, y: 4.2 }, { x: 5.1, y: 10.7 }]],
  shared: [
    [{ x: 1.5, y: 1.5 }, { x: 12.5, y: 2.5 }, { x: 4.5, y: 10.5 }],
    [{ x: 12.5, y: 2.5 }, { x: 14.5, y: 10.5 }, { x: 4.5, y: 10.5 }],
  ],
  rect: [
    [{ x: 3.5, y: 2.5 }, { x: 11.5, y: 2.5 }, { x: 11.5, y: 8.5 }],
    [{ x: 3.5, y: 2.5 }, { x: 11.5, y: 8.5 }, { x: 3.5, y: 8.5 }],
  ],
  sliver: [[{ x: 0.7, y: 1.2 }, { x: 15.3, y: 9.9 }, { x: 14.6, y: 10.4 }]],
};

const COLORS = ["#c2410c", "#1d4ed8"];

export function mountExplainer(root: HTMLElement): void {
  const canvas = root.querySelector("canvas") as HTMLCanvasElement;
  const info = root.querySelector("[data-info]") as HTMLElement;
  const ctx = canvas.getContext("2d") as CanvasRenderingContext2D;
  const state: State = { tris: clone(PRESETS.shared), samples: 4, showTiles: true, drag: null };

  const presetSel = root.querySelector("select[name=preset]") as HTMLSelectElement;
  const samplesSel = root.querySelector("select[name=samples]") as HTMLSelectElement;
  const tilesBox = root.querySelector("input[name=tiles]") as HTMLInputElement;
  presetSel.addEventListener("change", () => {
    state.tris = clone(PRESETS[presetSel.value]);
    draw();
  });
  samplesSel.addEventListener("change", () => {
    state.samples = Number(samplesSel.value);
    draw();
  });
  tilesBox.addEventListener("change", () => {
    state.showTiles = tilesBox.checked;
    draw();
  });

  let scale = 20;
  function resize(): void {
    const cssW = Math.max(200, Math.floor(canvas.parentElement!.clientWidth));
    scale = cssW / GRID_W;
    const cssH = scale * GRID_H;
    const dpr = window.devicePixelRatio || 1;
    canvas.style.width = `${cssW}px`;
    canvas.style.height = `${cssH}px`;
    canvas.width = Math.round(cssW * dpr);
    canvas.height = Math.round(cssH * dpr);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    draw();
  }

  function toGrid(ev: PointerEvent): Vec2 {
    const r = canvas.getBoundingClientRect();
    // Snap to 1/16 pixel so exact ties (edges through sample points) are easy to hit.
    const q = (v: number, max: number) => Math.round(Math.min(Math.max(v, 0), max) * 16) / 16;
    return {
      x: q(((ev.clientX - r.left) / r.width) * GRID_W, GRID_W),
      y: q(((ev.clientY - r.top) / r.height) * GRID_H, GRID_H),
    };
  }

  canvas.addEventListener("pointerdown", (ev) => {
    const p = toGrid(ev);
    let best: { t: number; v: number } | null = null;
    let bestD = 0.8;
    state.tris.forEach((tri, t) =>
      tri.forEach((v, i) => {
        const d = Math.hypot(v.x - p.x, v.y - p.y);
        if (d < bestD) {
          bestD = d;
          best = { t, v: i };
        }
      }),
    );
    if (best) {
      state.drag = best;
      canvas.setPointerCapture(ev.pointerId);
      ev.preventDefault();
    }
  });
  canvas.addEventListener("pointermove", (ev) => {
    if (!state.drag) return;
    const p = toGrid(ev);
    const moved = state.tris[state.drag.t][state.drag.v];
    // Move every vertex at the same spot so shared edges stay shared.
    const ox = moved.x;
    const oy = moved.y;
    for (const tri of state.tris) for (const v of tri) if (v.x === ox && v.y === oy) { v.x = p.x; v.y = p.y; }
    draw();
  });
  const end = () => {
    state.drag = null;
  };
  canvas.addEventListener("pointerup", end);
  canvas.addEventListener("pointercancel", end);

  function draw(): void {
    const W = GRID_W * scale;
    const H = GRID_H * scale;
    ctx.clearRect(0, 0, W, H);
    ctx.fillStyle = "#fbfaf7";
    ctx.fillRect(0, 0, W, H);
    const setups: (Tri | null)[] = state.tris.map((t) => setup(t));
    const counts = new Array<number>(GRID_W * GRID_H * state.samples).fill(0);
    const owner = new Array<number>(GRID_W * GRID_H * state.samples).fill(-1);
    setups.forEach((t, ti) => {
      coverage(t, GRID_W, GRID_H, state.samples).forEach((m, p) => {
        for (let s = 0; s < state.samples; s++) {
          if (m & (1 << s)) {
            counts[p * state.samples + s]++;
            owner[p * state.samples + s] = ti;
          }
        }
      });
    });

    // Tiles touched by each triangle.
    const tileSets = setups.map((t) => (t ? new Set(binnedTiles(t, GRID_W, GRID_H, TILE)) : new Set<number>()));
    if (state.showTiles) {
      const tilesX = Math.ceil(GRID_W / TILE);
      for (let ty = 0; ty < Math.ceil(GRID_H / TILE); ty++) {
        for (let tx = 0; tx < tilesX; tx++) {
          const used = tileSets.some((s) => s.has(ty * tilesX + tx));
          if (used) {
            ctx.fillStyle = "rgba(250, 204, 21, 0.16)";
            ctx.fillRect(tx * TILE * scale, ty * TILE * scale, TILE * scale, TILE * scale);
          }
        }
      }
    }

    // Pixel coverage shading.
    for (let py = 0; py < GRID_H; py++) {
      for (let px = 0; px < GRID_W; px++) {
        let covered = 0;
        for (let s = 0; s < state.samples; s++) if (counts[(py * GRID_W + px) * state.samples + s] > 0) covered++;
        if (covered) {
          ctx.fillStyle = `rgba(30, 41, 59, ${(0.22 * covered) / state.samples})`;
          ctx.fillRect(px * scale, py * scale, scale, scale);
        }
      }
    }

    // Pixel grid and tile grid.
    ctx.lineWidth = 1;
    ctx.strokeStyle = "#d6d3d1";
    ctx.beginPath();
    for (let x = 0; x <= GRID_W; x++) { ctx.moveTo(x * scale + 0.5, 0); ctx.lineTo(x * scale + 0.5, H); }
    for (let y = 0; y <= GRID_H; y++) { ctx.moveTo(0, y * scale + 0.5); ctx.lineTo(W, y * scale + 0.5); }
    ctx.stroke();
    if (state.showTiles) {
      ctx.strokeStyle = "#a16207";
      ctx.lineWidth = 2;
      ctx.beginPath();
      for (let x = 0; x <= GRID_W; x += TILE) { ctx.moveTo(x * scale, 0); ctx.lineTo(x * scale, H); }
      for (let y = 0; y <= GRID_H; y += TILE) { ctx.moveTo(0, y * scale); ctx.lineTo(W, y * scale); }
      ctx.stroke();
    }

    // Samples: hollow = uncovered, filled = covered once, red ring = double hit.
    const pat = pattern(state.samples);
    const r = Math.max(2, scale * (state.samples === 4 ? 0.09 : 0.12));
    let doubles = 0;
    for (let py = 0; py < GRID_H; py++) {
      for (let px = 0; px < GRID_W; px++) {
        for (let s = 0; s < state.samples; s++) {
          const i = (py * GRID_W + px) * state.samples + s;
          const cx = (px + pat.x[s] / SUBPIXEL) * scale;
          const cy = (py + pat.y[s] / SUBPIXEL) * scale;
          ctx.beginPath();
          ctx.arc(cx, cy, r, 0, Math.PI * 2);
          if (counts[i] === 0) {
            ctx.strokeStyle = "#a8a29e";
            ctx.lineWidth = 1;
            ctx.stroke();
          } else {
            ctx.fillStyle = COLORS[owner[i] % COLORS.length];
            ctx.fill();
            if (counts[i] > 1) {
              doubles++;
              ctx.strokeStyle = "#dc2626";
              ctx.lineWidth = 3;
              ctx.stroke();
            }
          }
        }
      }
    }

    // Triangle outlines: top/left edges solid and thick, others dashed.
    setups.forEach((t, ti) => {
      if (!t) return;
      for (let e = 0; e < 3; e++) {
        const n = (e + 1) % 3;
        ctx.beginPath();
        ctx.setLineDash(t.topLeft[e] ? [] : [6, 5]);
        ctx.lineWidth = t.topLeft[e] ? 3 : 1.5;
        ctx.strokeStyle = COLORS[ti % COLORS.length];
        ctx.moveTo((t.x[e] / SUBPIXEL) * scale, (t.y[e] / SUBPIXEL) * scale);
        ctx.lineTo((t.x[n] / SUBPIXEL) * scale, (t.y[n] / SUBPIXEL) * scale);
        ctx.stroke();
      }
      ctx.setLineDash([]);
    });
    state.tris.forEach((tri, ti) =>
      tri.forEach((v) => {
        ctx.beginPath();
        ctx.arc(v.x * scale, v.y * scale, Math.max(5, scale * 0.28), 0, Math.PI * 2);
        ctx.fillStyle = "#ffffff";
        ctx.fill();
        ctx.lineWidth = 2;
        ctx.strokeStyle = COLORS[ti % COLORS.length];
        ctx.stroke();
      }),
    );

    // Text summary.
    const lines: string[] = [];
    setups.forEach((t, ti) => {
      const name = ti === 0 ? "Orange" : "Blue";
      if (!t) {
        lines.push(`${name}: zero area after snapping, dropped`);
        return;
      }
      const kinds = t.topLeft.map((tl, e) => {
        const kind = t.dy[e] === 0 ? (t.dx[e] > 0 ? "top" : "bottom") : t.dy[e] < 0 ? "left" : "right";
        return `${kind}${tl ? " (owns ties)" : ""}`;
      });
      let n = 0;
      for (let i = 0; i < owner.length; i++) if (owner[i] === ti) n++;
      lines.push(
        `${name}: area ${(t.area / (2 * SUBPIXEL * SUBPIXEL)).toFixed(3)} px², ` +
          `edges ${kinds.join(", ")}; binned to ${tileSets[ti].size} tiles; owns ${n} samples`,
      );
    });
    const covered = counts.filter((c) => c > 0).length;
    lines.push(`Samples covered: ${covered} of ${counts.length}; covered twice: ${doubles}`);
    info.textContent = lines.join("\n");
  }

  window.addEventListener("resize", resize);
  resize();
}

function clone(t: Vec2[][]): Vec2[][] {
  return t.map((tri) => tri.map((v) => ({ x: v.x, y: v.y })));
}
