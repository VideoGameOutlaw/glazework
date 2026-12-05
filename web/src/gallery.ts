// Gallery of frames recorded by `glazework record`, with the per-stage
// frame-time breakdown and pipeline counters for each frame.

interface Stats {
  threads: number;
  tiles: number;
  vertex_ms: number;
  clip_ms: number;
  bin_ms: number;
  raster_ms: number;
  resolve_ms: number;
  vertices: number;
  triangles_in: number;
  triangles_clipped: number;
  triangles_culled: number;
  triangles_setup: number;
  bin_entries: number;
  quads_shaded: number;
  samples_written: number;
}

interface Frame {
  scene: string;
  frame: number;
  file: string;
  width: number;
  height: number;
  stats: Stats;
}

interface Recording {
  note: string;
  frames: Frame[];
}

const STAGES: [keyof Stats, string, string][] = [
  ["vertex_ms", "Vertex shading", "#0f766e"],
  ["clip_ms", "Clip + setup", "#1d4ed8"],
  ["bin_ms", "Binning", "#a16207"],
  ["raster_ms", "Raster + fragment", "#c2410c"],
  ["resolve_ms", "MSAA resolve", "#6d28d9"],
];

export async function mountGallery(root: HTMLElement): Promise<void> {
  const res = await fetch("frames/stats.json");
  const rec: Recording = await res.json();
  const scenes = [...new Set(rec.frames.map((f) => f.scene))];
  const tabs = root.querySelector("[data-tabs]") as HTMLElement;
  const img = root.querySelector("img") as HTMLImageElement;
  const slider = root.querySelector("input[name=frame]") as HTMLInputElement;
  const play = root.querySelector("button[name=play]") as HTMLButtonElement;
  const frameLabel = root.querySelector("[data-frame-label]") as HTMLElement;
  const bars = root.querySelector("[data-bars]") as HTMLElement;
  const counters = root.querySelector("[data-counters]") as HTMLElement;
  (root.querySelector("[data-note]") as HTMLElement).textContent = rec.note;

  let scene = scenes[0];
  let index = 0;
  let timer: number | undefined;

  const framesOf = (s: string) => rec.frames.filter((f) => f.scene === s);

  for (const s of scenes) {
    const b = document.createElement("button");
    b.type = "button";
    b.textContent = s;
    b.setAttribute("aria-pressed", String(s === scene));
    b.addEventListener("click", () => {
      scene = s;
      index = 0;
      stop();
      for (const other of tabs.querySelectorAll("button")) other.setAttribute("aria-pressed", String(other === b));
      show();
    });
    tabs.appendChild(b);
  }

  slider.addEventListener("input", () => {
    index = Number(slider.value);
    show();
  });
  play.addEventListener("click", () => {
    if (timer !== undefined) {
      stop();
      return;
    }
    play.textContent = "Pause";
    timer = window.setInterval(() => {
      index = (index + 1) % framesOf(scene).length;
      show();
    }, 180);
  });

  function stop(): void {
    if (timer !== undefined) window.clearInterval(timer);
    timer = undefined;
    play.textContent = "Play";
  }

  function show(): void {
    const list = framesOf(scene);
    const f = list[Math.min(index, list.length - 1)];
    img.src = `frames/${f.file}`;
    img.alt = `${f.scene} scene, frame ${f.frame}, rendered by the software rasterizer`;
    img.width = f.width;
    img.height = f.height;
    slider.max = String(list.length - 1);
    slider.value = String(index);
    slider.disabled = list.length < 2;
    play.disabled = list.length < 2;
    frameLabel.textContent = `Frame ${index + 1} of ${list.length} (${f.width}x${f.height}, 4x MSAA)`;

    const s = f.stats;
    const total = STAGES.reduce((acc, [k]) => acc + (s[k] as number), 0);
    bars.replaceChildren();
    for (const [key, label, color] of STAGES) {
      const ms = s[key] as number;
      const row = document.createElement("div");
      row.className = "bar-row";
      const name = document.createElement("span");
      name.className = "bar-label";
      name.textContent = label;
      const track = document.createElement("span");
      track.className = "bar-track";
      const fill = document.createElement("span");
      fill.className = "bar-fill";
      fill.style.width = `${total > 0 ? (100 * ms) / total : 0}%`;
      fill.style.background = color;
      track.appendChild(fill);
      const val = document.createElement("span");
      val.className = "bar-value";
      val.textContent = `${ms.toFixed(2)} ms`;
      row.append(name, track, val);
      bars.appendChild(row);
    }
    const totalRow = document.createElement("p");
    totalRow.className = "bar-total";
    totalRow.textContent = `Total ${total.toFixed(1)} ms on ${s.threads} threads, ${s.tiles} tiles`;
    bars.appendChild(totalRow);

    const items: [string, number][] = [
      ["Vertices shaded", s.vertices],
      ["Triangles in", s.triangles_in],
      ["Triangles clipped", s.triangles_clipped],
      ["Triangles culled", s.triangles_culled],
      ["Triangles set up", s.triangles_setup],
      ["Bin entries", s.bin_entries],
      ["2x2 quads shaded", s.quads_shaded],
      ["Samples written", s.samples_written],
    ];
    counters.replaceChildren();
    for (const [k, v] of items) {
      const dt = document.createElement("dt");
      dt.textContent = k;
      const dd = document.createElement("dd");
      dd.textContent = v.toLocaleString("en-US");
      counters.append(dt, dd);
    }
  }

  show();
}
