// Browser check for the static page (not run in CI; needs Playwright with a
// cached Chromium). Usage:
//   node web/test/e2e.mjs http://127.0.0.1:8765/ [screenshot-dir]
// Checks at 375, 1024 and 1280 px, with every font replaced by Verdana: no
// sideways overflow, controls stay inside their boxes, the explainer canvas
// draws, every scene's recorded frame loads, dragging a vertex updates the
// coverage summary, and the console stays free of errors.
import { chromium } from "playwright";

const base = process.argv[2] || "http://127.0.0.1:8765/";
const shots = process.argv[3];
const browser = await chromium.launch();
let failed = 0;
const check = (ok, msg) => {
  console.log(`${ok ? "ok  " : "FAIL"} ${msg}`);
  if (!ok) failed++;
};

for (const width of [375, 1024, 1280]) {
  const page = await browser.newPage({ viewport: { width, height: 900 } });
  const errors = [];
  page.on("console", (m) => { if (m.type() === "error") errors.push(m.text()); });
  page.on("pageerror", (e) => errors.push(String(e)));
  await page.goto(base);
  await page.addStyleTag({ content: "* { font-family: Verdana !important; }" });
  await page.waitForFunction(() => document.querySelectorAll("#gallery [data-tabs] button").length > 0);
  await page.waitForTimeout(200);

  const overflow = await page.evaluate(() => document.documentElement.scrollWidth - window.innerWidth);
  check(overflow <= 0, `${width}px: no horizontal overflow (${overflow})`);

  const escaped = await page.evaluate(() => {
    const bad = [];
    for (const el of document.querySelectorAll("input, select, button, canvas, img")) {
      const r = el.getBoundingClientRect();
      const p = el.parentElement.getBoundingClientRect();
      if (r.right > p.right + 1 || r.left < p.left - 1 || r.right > window.innerWidth) bad.push(el.outerHTML.slice(0, 60));
    }
    return bad;
  });
  check(escaped.length === 0, `${width}px: controls inside their boxes ${escaped.join(" | ")}`);

  const drawn = await page.evaluate(() => {
    const c = document.querySelector("#explainer canvas");
    const d = c.getContext("2d").getImageData(0, 0, c.width, c.height).data;
    const colours = new Set();
    for (let i = 0; i < d.length; i += 4 * 97) colours.add(`${d[i]},${d[i + 1]},${d[i + 2]}`);
    // Non-blank: opaque pixels that differ from the top-left (background) pixel.
    let ink = 0;
    for (let i = 0; i < d.length; i += 4)
      if (d[i + 3] > 0 && (d[i] !== d[0] || d[i + 1] !== d[1] || d[i + 2] !== d[2])) ink++;
    return { colours: colours.size, ink: ink / (d.length / 4), w: c.width, h: c.height };
  });
  check(drawn.colours > 5 && drawn.ink > 0.05,
    `${width}px: explainer canvas ${drawn.w}x${drawn.h} draws (${drawn.colours} colours sampled, ${(drawn.ink * 100).toFixed(1)}% non-background pixels)`);

  for (const scene of ["cube", "terrain", "courtyard"]) {
    await page.getByRole("button", { name: scene, exact: true }).click();
    await page.waitForFunction(() => {
      const img = document.querySelector("#gallery img");
      return img.complete && img.naturalWidth > 0;
    });
    const bars = await page.locator("#gallery .bar-row").count();
    check(bars === 5, `${width}px: ${scene} frame loads with 5 stage bars`);
  }
  await page.getByRole("button", { name: "cube", exact: true }).click();
  await page.getByRole("slider", { name: "Frame" }).fill("5");
  const caption = await page.locator("#gallery figcaption").textContent();
  check(/Frame 6 of 8/.test(caption), `${width}px: frame slider selects frame 6 (${caption})`);

  await page.getByRole("combobox", { name: "Preset" }).selectOption("rect");
  const before = await page.locator("#explainer [data-info]").textContent();
  check(/covered twice: 0/.test(before), `${width}px: rectangle preset has no double hits`);
  await page.locator("#explainer canvas").scrollIntoViewIfNeeded();
  const box = await page.locator("#explainer canvas").boundingBox();
  // First vertex of the rectangle preset sits at (3.5, 2.5) on a 16x12 grid.
  const sx = box.x + (3.5 / 16) * box.width, sy = box.y + (2.5 / 12) * box.height;
  await page.mouse.move(sx, sy);
  await page.mouse.down();
  await page.mouse.move(sx - box.width / 8, sy + box.height / 10, { steps: 4 });
  await page.mouse.up();
  const after = await page.locator("#explainer [data-info]").textContent();
  check(after !== before && /covered twice: 0/.test(after), `${width}px: dragging a shared vertex keeps the mesh watertight`);

  if (shots) await page.screenshot({ path: `${shots}/page-${width}.png`, fullPage: true });
  check(errors.length === 0, `${width}px: no console errors ${errors.join(" | ")}`);
  await page.close();
}
await browser.close();
if (failed) {
  console.log(`${failed} check(s) failed`);
  process.exit(1);
}
console.log("all browser checks passed");
