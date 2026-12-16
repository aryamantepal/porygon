import { contentBox, ditherOnto, isFadeFrame } from "./dither";

export interface StillCandidate {
  step: number;
  url: string;
}

export function loadImage(url: string): Promise<HTMLImageElement | null> {
  return new Promise((resolve) => {
    const img = new Image();
    img.decoding = "async";
    img.onload = () => resolve(img.naturalWidth > 0 ? img : null);
    img.onerror = () => resolve(null);
    img.src = url;
  });
}

/** Original colours, with a black margin trimmed. Not a dither. */
export async function paintCrisp(canvas: HTMLCanvasElement, url: string): Promise<boolean> {
  const img = await loadImage(url);
  if (!img || !canvas.isConnected) return false;
  const pixels = document.createElement("canvas");
  pixels.width = img.naturalWidth;
  pixels.height = img.naturalHeight;
  const read = pixels.getContext("2d", { willReadFrequently: true });
  if (!read) return false;
  read.imageSmoothingEnabled = false;
  read.drawImage(img, 0, 0);
  const box = contentBox(read.getImageData(0, 0, img.naturalWidth, img.naturalHeight));
  canvas.width = box.w;
  canvas.height = box.h;
  const ctx = canvas.getContext("2d");
  if (!ctx) return false;
  ctx.imageSmoothingEnabled = false;
  ctx.drawImage(img, box.x, box.y, box.w, box.h, 0, 0, box.w, box.h);
  return true;
}

/** Dither `url` onto `canvas`. Returns false when the file is missing or the canvas has been removed. */
export async function paintDither(canvas: HTMLCanvasElement, url: string): Promise<boolean> {
  const img = await loadImage(url);
  if (!img || !canvas.isConnected) return false;
  ditherOnto(canvas, img, img.naturalWidth, img.naturalHeight);
  return canvas.width > 0;
}

/**
 * Dither the first candidate that is not a fade. A door transition (almost black) is skipped
 * so the still shows the screen the level arrived on. Falls back to the first file that loads.
 */
export async function paintClearStill(canvas: HTMLCanvasElement, candidates: readonly StillCandidate[]): Promise<number | null> {
  for (const candidate of candidates) {
    const img = await loadImage(candidate.url);
    if (!canvas.isConnected) return null;
    if (!img) continue;
    if (isFadeFrame(img, img.naturalWidth, img.naturalHeight)) continue;
    ditherOnto(canvas, img, img.naturalWidth, img.naturalHeight);
    return candidate.step;
  }
  for (const candidate of candidates) {
    if (await paintDither(canvas, candidate.url)) return candidate.step;
    if (!canvas.isConnected) return null;
  }
  return null;
}
