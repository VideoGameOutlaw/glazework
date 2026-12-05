// Builds web/dist without dependencies: strips TypeScript types with Node's
// built-in stripper (Node 22.18+), rewrites .ts import specifiers to .js and
// copies the page, styles and recorded frames.
import { stripTypeScriptTypes } from "node:module";
import { cpSync, mkdirSync, readdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const here = dirname(fileURLToPath(import.meta.url));
const out = join(here, "dist");
rmSync(out, { recursive: true, force: true });
mkdirSync(out, { recursive: true });

for (const file of readdirSync(join(here, "src"))) {
  if (!file.endsWith(".ts")) continue;
  const src = readFileSync(join(here, "src", file), "utf8");
  const js = stripTypeScriptTypes(src, { mode: "strip" }).replace(/(from\s+["']\.\/[\w-]+)\.ts(["'])/g, "$1.js$2");
  writeFileSync(join(out, file.replace(/\.ts$/, ".js")), js);
}
cpSync(join(here, "index.html"), join(out, "index.html"));
cpSync(join(here, "style.css"), join(out, "style.css"));
cpSync(join(here, "frames"), join(out, "frames"), { recursive: true });
console.log(`built ${out}`);
