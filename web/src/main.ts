import { mountExplainer } from "./explainer.ts";
import { mountGallery } from "./gallery.ts";

mountExplainer(document.getElementById("explainer") as HTMLElement);
mountGallery(document.getElementById("gallery") as HTMLElement).catch((err: unknown) => {
  const el = document.querySelector("#gallery [data-note]");
  if (el) el.textContent = `Could not load the recorded frames: ${String(err)}`;
});
