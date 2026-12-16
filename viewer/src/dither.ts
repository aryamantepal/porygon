// One-ink stills. The playable frame never comes through here: it stays an <img> of the original file.

const INK = [31, 45, 143] as const;
const PAPER = [250, 249, 246] as const;

/** A warp or fade: the mean luminance of step 43 in the first-badge run is ~0.03, and a real screen is above ~0.3. */
const FADE_MEAN = 0.15;

function readPixels(source: CanvasImageSource, width: number, height: number): ImageData | null {
  if (width < 1 || height < 1) return null;
  const scratch = document.createElement("canvas");
  scratch.width = width;
  scratch.height = height;
  const ctx = scratch.getContext("2d", { willReadFrequently: true });
  if (!ctx) return null;
  ctx.imageSmoothingEnabled = false;
  ctx.drawImage(source, 0, 0, width, height);
  return ctx.getImageData(0, 0, width, height);
}

export interface FrameBox {
  x: number;
  y: number;
  w: number;
  h: number;
}

/** Drop a black margin around the scene. The pixels inside are unchanged. A full-bleed frame is left alone. */
export function contentBox(pixels: ImageData): FrameBox {
  const { width, height, data } = pixels;
  let minX = width;
  let minY = height;
  let maxX = -1;
  let maxY = -1;
  for (let y = 0; y < height; y += 1) {
    for (let x = 0; x < width; x += 1) {
      const i = (y * width + x) * 4;
      const lum = 0.2126 * data[i] + 0.7152 * data[i + 1] + 0.0722 * data[i + 2];
      if (lum <= 12) continue;
      if (x < minX) minX = x;
      if (y < minY) minY = y;
      if (x > maxX) maxX = x;
      if (y > maxY) maxY = y;
    }
  }
  if (maxX < 0) return { x: 0, y: 0, w: width, h: height };
  const box = { x: minX, y: minY, w: maxX - minX + 1, h: maxY - minY + 1 };
  const margin = box.x > 3 || box.y > 3 || width - (box.x + box.w) > 3 || height - (box.y + box.h) > 3;
  return margin ? box : { x: 0, y: 0, w: width, h: height };
}

export function isFadeFrame(source: CanvasImageSource, width: number, height: number): boolean {
  const pixels = readPixels(source, width, height);
  if (!pixels) return false;
  let sum = 0;
  const data = pixels.data;
  for (let i = 0; i < data.length; i += 4) {
    sum += 0.2126 * data[i] + 0.7152 * data[i + 1] + 0.0722 * data[i + 2];
  }
  return sum / (pixels.width * pixels.height) / 255 < FADE_MEAN;
}

function spill(lum: Float32Array, width: number, height: number, x: number, y: number, amount: number): void {
  if (x < 0 || y < 0 || x >= width || y >= height) return;
  const i = y * width + x;
  const v = lum[i] + amount;
  lum[i] = v < 0 ? 0 : v > 1 ? 1 : v;
}

/** Floyd–Steinberg, serpentine, into ultramarine on the page's paper. A black margin is trimmed first; the playable frame does not use this. */
export function ditherOnto(canvas: HTMLCanvasElement, source: CanvasImageSource, width: number, height: number): void {
  const pixels = readPixels(source, width, height);
  if (!pixels) return;
  const box = contentBox(pixels);
  const lum = new Float32Array(box.w * box.h);
  for (let y = 0; y < box.h; y += 1) {
    for (let x = 0; x < box.w; x += 1) {
      const p = ((box.y + y) * width + (box.x + x)) * 4;
      lum[y * box.w + x] = (0.2126 * pixels.data[p] + 0.7152 * pixels.data[p + 1] + 0.0722 * pixels.data[p + 2]) / 255;
    }
  }
  width = box.w;
  height = box.h;
  const out = new ImageData(width, height);
  for (let y = 0; y < height; y += 1) {
    const leftToRight = y % 2 === 0;
    for (let x = leftToRight ? 0 : width - 1; leftToRight ? x < width : x >= 0; x += leftToRight ? 1 : -1) {
      const i = y * width + x;
      const old = lum[i];
      const inkOn = old < 0.5;
      const err = old - (inkOn ? 0 : 1);
      lum[i] = inkOn ? 0 : 1;
      const dir = leftToRight ? 1 : -1;
      spill(lum, width, height, x + dir, y, err * (7 / 16));
      spill(lum, width, height, x - dir, y + 1, err * (3 / 16));
      spill(lum, width, height, x, y + 1, err * (5 / 16));
      spill(lum, width, height, x + dir, y + 1, err * (1 / 16));
      const p = i * 4;
      const c = inkOn ? INK : PAPER;
      out.data[p] = c[0];
      out.data[p + 1] = c[1];
      out.data[p + 2] = c[2];
      out.data[p + 3] = 255;
    }
  }
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext("2d");
  if (!ctx) return;
  ctx.putImageData(out, 0, 0);
}
