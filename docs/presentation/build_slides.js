// Builds Group8_Presentation.pptx (+ script.md) from figures and outputs/final/summary.json.
//   node docs/presentation/build_slides.js        (run from the repo root)
const fs = require("fs");
const path = require("path");
const pptxgen = require("pptxgenjs");

const ROOT = path.resolve(__dirname, "../..");
const OUTDIR = __dirname;
const FIG = (p) => path.join(ROOT, "outputs/figures", p);
const SUMMARY = path.join(ROOT, "outputs/final/summary.json");
const readJSON = (p) => (fs.existsSync(p) ? JSON.parse(fs.readFileSync(p, "utf8")) : {});
const S = readJSON(SUMMARY);
// extra test sets, addressed as {{v2_full.psnr}} (LOL-v2 unseen) and {{nq_full.niqe}} (unpaired NIQE)
for (const [prefix, file] of [["v2_", "summary_lolv2.json"], ["nq_", "summary_niqe.json"]]) {
  const X = readJSON(path.join(ROOT, "outputs/final", file));
  for (const k of Object.keys(X)) S[prefix + k] = X[k];
}
for (const k of Object.keys(S)) if (k.includes(".")) S[k.replace(".", "")] = S[k]; // exp0.5 -> exp05 for tokens
const PROPOSED = process.env.PROPOSED || "full";

const NAVY = "002452", GOLD = "FABD0F", RED = "B90E31", INK = "1B2430", MUTED = "5F6B7A", TINT = "EEF2F8", WHITE = "FFFFFF";
const HEAD = "Cambria", BODY = "Calibri";

// ---------- numbers ----------
function num(cfg, key, digits = 2, withStd = true) {
  const v = S[cfg] && S[cfg][key];
  if (!v) return "TBD";
  const [m, s] = v;
  const f = (x) => x.toFixed(digits);
  return withStd && s != null ? `${f(m)} ± ${f(s)}` : f(m);
}
// Results-dependent prose (takeaways, notes) lives in narrative.json, written once the numbers are in.
const NARR_FILE = path.join(__dirname, "narrative.json");
const NARR = fs.existsSync(NARR_FILE) ? JSON.parse(fs.readFileSync(NARR_FILE, "utf8")) : {};
function fill(text) {
  return text
    .replace(/\{\{([A-Z0-9_]+)\}\}/g, (_, k) => (k in NARR ? NARR[k] : `[${k} pending]`))
    .replace(/\{\{(\w+)\.(\w+)(?::(\d))?(!)?\}\}/g, (_, cfg, key, d, nostd) => num(cfg, key, d ? +d : 2, !nostd));
}

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE"; // 13.33 x 7.5 in
pres.title = "NA-DCE: Noise-Aware Zero-Reference Low-Light Enhancement";
pres.author = "Bella Xu, Mark Nistor";
pres.theme = { headFontFace: HEAD, bodyFontFace: BODY };

const W = 13.333, H = 7.5, M = 0.6;

pres.defineSlideMaster({
  title: "LIGHT",
  background: { color: WHITE },
  objects: [
    { text: { text: "NA-DCE  ·  CISC 473 Group 8", options: { x: M, y: H - 0.45, w: 5, h: 0.3, fontFace: BODY, fontSize: 10, color: MUTED } } },
  ],
  slideNumber: { x: W - M - 0.6, y: H - 0.45, w: 0.6, h: 0.3, fontFace: BODY, fontSize: 10, color: MUTED, align: "right" },
});
pres.defineSlideMaster({ title: "DARK", background: { color: NAVY }, objects: [] });

const script = [];
let clock = 0;

function chip(slide, who, dark) {
  if (!who) return;
  slide.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: W - M - 1.6, y: 0.38, w: 1.6, h: 0.36, rectRadius: 0.18,
    fill: { color: dark ? GOLD : NAVY }, line: { color: dark ? GOLD : NAVY } });
  slide.addText(who, { x: W - M - 1.6, y: 0.38, w: 1.6, h: 0.36, align: "center", valign: "middle", fontFace: BODY,
    fontSize: 12, bold: true, color: dark ? NAVY : WHITE, isTextBox: true, margin: 0 });
}

function title(slide, text, dark) {
  slide.addText(text, { x: M, y: 0.32, w: W - 2 * M - 1.9, h: 0.8, fontFace: HEAD, fontSize: 32, bold: true,
    color: dark ? WHITE : NAVY, valign: "middle", isTextBox: true, margin: 0 });
}

function img(slide, file, x, y, w, h, opts = {}) {
  if (fs.existsSync(file)) {
    const sizing = opts.contain === false ? undefined : { type: "contain", w, h };
    slide.addImage({ path: file, x, y, w, h, sizing, altText: opts.alt || path.basename(file) });
  } else {
    slide.addShape(pres.shapes.RECTANGLE, { x, y, w, h, fill: { color: TINT }, line: { color: "B8C2D0", dashType: "dash" } });
    slide.addText(`[figure pending: ${path.basename(file)}]`, { x, y, w, h, align: "center", valign: "middle",
      fontSize: 14, color: MUTED, isTextBox: true });
  }
}

function bullets(slide, items, x, y, w, h, size = 18, color = INK) {
  const runs = items.map((t, i) => {
    const parts = Array.isArray(t) ? t : [{ text: t }];
    return parts.map((p, j) => ({ text: fill(p.text), options: { bullet: j === 0 ? { indent: 18 } : undefined,
      bold: !!p.bold, color: p.color || color, breakLine: j === parts.length - 1 && i < items.length - 1,
      paraSpaceAfter: 10 } }));
  }).flat();
  slide.addText(runs, { x, y, w, h, fontFace: BODY, fontSize: size, valign: "top", isTextBox: true, margin: 2 });
}

function stat(slide, big, label, x, y, w, color = NAVY) {
  slide.addText(fill(big), { x, y, w, h: 0.9, fontFace: HEAD, fontSize: 40, bold: true, color, isTextBox: true, margin: 0 });
  slide.addText(fill(label), { x, y: y + 0.9, w, h: 0.7, fontFace: BODY, fontSize: 14, color: MUTED, valign: "top", isTextBox: true, margin: 0 });
}

function card(slide, x, y, w, h, head, body, accent = NAVY, fill_ = TINT) {
  slide.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, rectRadius: 0.12, fill: { color: fill_ }, line: { color: fill_ } });
  slide.addText(fill(head), { x: x + 0.25, y: y + 0.18, w: w - 0.5, h: 0.45, fontFace: HEAD, fontSize: 18, bold: true, color: accent, isTextBox: true, margin: 0 });
  slide.addText(fill(body), { x: x + 0.25, y: y + 0.68, w: w - 0.5, h: h - 0.85, fontFace: BODY, fontSize: 15, color: INK, valign: "top", isTextBox: true, margin: 0 });
}

function add(spec) {
  const dark = spec.dark;
  const slide = pres.addSlide({ masterName: dark ? "DARK" : "LIGHT" });
  if (spec.title) title(slide, spec.title, dark);
  chip(slide, spec.who, dark);
  spec.draw(slide);
  const notes = fill(spec.notes.trim().replace(/\s+\n/g, "\n"));
  slide.addNotes(`[${spec.who || "Both"} · ${spec.time}s]\n${notes}`);
  const words = notes.split(/\s+/).length;
  clock += spec.time;
  script.push({ n: script.length + 1, title: spec.title || spec.scriptTitle, who: spec.who || "Both", time: spec.time,
    clock, words, notes });
}

function table(slide, rows, x, y, w, colW, opts = {}) {
  const head = rows[0].map((t) => ({ text: t, options: { bold: true, color: WHITE, fill: { color: NAVY }, fontSize: 14 } }));
  const body = rows.slice(1).map((r, i) => r.map((t, j) => ({ text: fill(String(t)), options: {
    fontSize: 14, color: INK, bold: opts.boldRow === i, fill: { color: opts.boldRow === i ? "FFF4D1" : (i % 2 ? WHITE : TINT) },
    align: j === 0 ? "left" : "center" } })));
  slide.addTable([head, ...body], { x, y, w, colW, fontFace: BODY, border: { type: "solid", pt: 0.5, color: "D5DCE6" },
    rowH: 0.42, valign: "middle", margin: 0.06 });
}

// ======================= SLIDES =======================
add({ dark: true, scriptTitle: "Title and introductions", who: "Both", time: 40,
  draw: (s) => {
    s.addText("NA-DCE", { x: M, y: 1.4, w: 9, h: 1.2, fontFace: HEAD, fontSize: 66, bold: true, color: GOLD, isTextBox: true, margin: 0 });
    s.addText("Noise-Aware Zero-Reference Low-Light Image Enhancement", { x: M, y: 2.6, w: 7.6, h: 1.2, valign: "top", fontFace: HEAD, fontSize: 28, color: WHITE, isTextBox: true, margin: 0 });
    s.addText("Bella Xu   ·   Mark Nistor", { x: M, y: 4.2, w: 8, h: 0.5, fontFace: BODY, fontSize: 22, color: WHITE, bold: true, isTextBox: true, margin: 0 });
    s.addText("CISC 473 Deep Learning  ·  Group 8  ·  Project P02  ·  Queen's University, Fall 2026", { x: M, y: 4.75, w: 11, h: 0.4, fontFace: BODY, fontSize: 16, color: "B9C4D6", isTextBox: true, margin: 0 });
    img(s, FIG("final/hero.png"), 8.6, 1.1, 4.2, 3.3);
  },
  notes: `
BELLA: Hi everyone, I'm Bella Xu.
MARK: And I'm Mark Nistor. We're Group 8, and our project is NA-DCE: noise-aware, zero-reference low-light image enhancement.
BELLA: In the next twenty minutes we'll show how a tiny network can brighten dark photos without ever seeing a well-lit example, why that makes noise much worse, and what happened when we tried to fix it with three new training losses. I'll start with the problem and the data, Mark will take the model and our method, and we'll split the results.` });

add({ title: "Dark photos are a noise problem, not just a brightness problem", who: "Bella", time: 55,
  draw: (s) => {
    img(s, FIG("final/motivation.png"), M, 1.35, 7.6, 5.4);
    card(s, 8.6, 1.45, 4.1, 2.35, "Why it matters", "Phones, dashcams and security cameras shoot at night; detectors and segmenters are trained on well-lit images.");
    card(s, 8.6, 4.05, 4.1, 2.6, "The catch", "Brightening multiplies everything, including sensor noise. Lift a pixel 20× and its noise grows 20×.", RED, "FBEAEC");
  },
  notes: `
Low-light images are dark, low-contrast, and above all noisy. On the left is a real image from the LOL dataset: the input is almost black, and when you simply brighten it, you can see the image, but you also see grain everywhere, especially in the darkest parts.
This matters beyond looks. Night-time images come from phones, dashcams and security cameras, and the vision models that consume them were mostly trained on daylight data.
The key point for our project is on the right: brightening is a multiplication. If a pixel's value is multiplied by twenty to bring it up to a normal level, its noise is multiplied by twenty as well. So the darker the region, the worse the noise after enhancement.` });

add({ title: "Zero-DCE: enhancement without reference images", who: "Bella", time: 70,
  draw: (s) => {
    img(s, FIG("diagrams/pipeline.png"), M, 1.3, 7.9, 3.2);
    card(s, M, 4.75, 3.85, 1.95, "Research question", "Can noise amplification be reduced with lightweight, noise-aware losses, without clean references and without a denoising network?", NAVY);
    card(s, M + 4.05, 4.75, 3.85, 1.95, "Success criteria", "Darkest-region excess noise ≤ official checkpoint (3.3×)\nPSNR within 0.5 dB of our baseline", NAVY);
    bullets(s, [
      [{ text: "No paired data: ", bold: true }, { text: "trains on dark images only" }],
      [{ text: "Tiny: ", bold: true }, { text: "79k parameters, real time" }],
      [{ text: "Blind spot: ", bold: true, color: RED }, { text: "no loss term knows about noise" }],
    ], 8.9, 1.5, 3.9, 3.5, 17);
  },
  notes: `
Supervised methods learn from pairs of dark and well-lit photos of the same scene, but those pairs are hard to collect, because the scene must not change between the two shots.
Zero-DCE, from CVPR 2020, avoids pairs completely. A small CNN looks at the dark image and predicts, for every pixel, the shape of a brightening curve. The curve is applied eight times to produce the output. Training uses only "non-reference" losses that score the output itself: is it well exposed, are the colours balanced, is the local structure preserved. So it learns from dark images alone, and it's tiny: about 79 thousand parameters.
Its blind spot is that none of those losses knows anything about noise. Our research question is whether we can fix that inside the same framework: add loss terms that make noise amplification costly, without clean reference images and without adding a denoising network.
We set two success criteria before running the final experiments: bring the noise in the darkest regions down to at most the level of the official Zero-DCE checkpoint, and keep PSNR within half a decibel of our baseline.` });

add({ title: "Where NA-DCE sits in the literature", who: "Bella", time: 70,
  draw: (s) => {
    const cx = M + 0.4, cy = 1.45, cw = 7.6, ch = 5.2;
    s.addShape(pres.shapes.RECTANGLE, { x: cx, y: cy, w: cw, h: ch, fill: { color: WHITE }, line: { color: "C9D1DC" } });
    s.addShape(pres.shapes.LINE, { x: cx + cw / 2, y: cy, w: 0, h: ch, line: { color: "C9D1DC", dashType: "dash" } });
    s.addShape(pres.shapes.LINE, { x: cx, y: cy + ch / 2, w: cw, h: 0, line: { color: "C9D1DC", dashType: "dash" } });
    s.addText("needs paired data", { x: cx, y: cy + ch + 0.05, w: cw / 2, h: 0.3, align: "center", fontSize: 13, color: MUTED, isTextBox: true });
    s.addText("no reference images", { x: cx + cw / 2, y: cy + ch + 0.05, w: cw / 2, h: 0.3, align: "center", fontSize: 13, color: MUTED, isTextBox: true });
    s.addText("models noise", { x: cx - 0.55, y: cy, w: 0.4, h: ch / 2, align: "center", valign: "middle", fontSize: 13, color: MUTED, rotate: 270, isTextBox: true });
    s.addText("ignores noise", { x: cx - 0.55, y: cy + ch / 2, w: 0.4, h: ch / 2, align: "center", valign: "middle", fontSize: 13, color: MUTED, rotate: 270, isTextBox: true });
    const dot = (label, x, y, c = NAVY, bold = false) => {
      s.addShape(pres.shapes.OVAL, { x: cx + x - 0.09, y: cy + y - 0.09, w: 0.18, h: 0.18, fill: { color: c }, line: { color: c } });
      s.addText(label, { x: cx + x + 0.15, y: cy + y - 0.2, w: 2.6, h: 0.4, fontSize: bold ? 16 : 14, bold, color: c, isTextBox: true, margin: 0 });
    };
    dot("RetinexNet (2018)", 0.5, 1.0); dot("SNR-Aware (2022)", 0.8, 1.7); dot("MIRNet (2020)", 0.4, 3.4); dot("DiffLL (2023)", 1.2, 4.3);
    dot("ZLEN (2024)", 4.3, 0.7, MUTED); dot("ZERO-IG (2024)", 5.0, 1.5, MUTED);
    dot("NA-DCE (ours)", 4.4, 2.1, RED, true);
    dot("Zero-DCE (2020)", 4.2, 3.4); dot("Zero-DCE++ (2021)", 4.9, 4.0); dot("RUAS / SCI", 4.3, 4.65);
    card(s, 8.95, 1.45, 3.8, 2.4, "Closest work", "ZLEN and ZERO-IG also handle noise without references, but add an extra network or stage.");
    card(s, 8.95, 4.05, 3.8, 2.6, "Our difference", "Same 79k-parameter model, same inference cost. Only the training loss changes. Denoising idea borrowed from Neighbor2Neighbor.", RED, "FBEAEC");
  },
  notes: `
Here is how the related work splits. On the horizontal axis, whether a method needs paired training data; on the vertical axis, whether it models noise.
On the left are supervised methods. RetinexNet, which also introduced the LOL dataset we use, decomposes an image into reflectance and illumination and has a separate denoising step. SNR-Aware enhancement uses a signal-to-noise map to decide how to process each region; we borrow its insight that darkness predicts noise. MIRNet and the diffusion model DiffLL reach much higher PSNR, but all of them need paired data.
On the right are reference-free methods. Zero-DCE, its faster version Zero-DCE++, RUAS and SCI all ignore noise.
The closest work to ours is ZLEN and ZERO-IG, which do handle noise without references, but each adds a noise-estimation network or a separate denoising stage.
NA-DCE sits in the top right with a different trade-off: we keep exactly the same tiny network and inference cost, and change only what it is trained to minimise. The denoising idea we use comes from Neighbor2Neighbor, a self-supervised denoising method that I'll hand to Mark to explain shortly.` });

add({ title: "Data: LOL v1, used without its references", who: "Bella", time: 60,
  draw: (s) => {
    const cols = [
      ["Train", "our485/low", "436 dark images (485 for final models), 256×256, Lanczos resize, [0,1]", NAVY],
      ["Validation", "49 held-out", "every 10th training image; references used only to pick loss weights", "2A6DB0"],
      ["Test", "eval15 (+ extra)", "15 pairs at full 600×400, used once per model; plus 247 LOL-v2 pairs and 205 unpaired photos", RED],
    ];
    cols.forEach(([h, sub, body, c], i) => {
      const x = M + i * 4.1;
      s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y: 1.5, w: 3.85, h: 2.7, rectRadius: 0.12, fill: { color: TINT }, line: { color: TINT } });
      s.addText(h, { x: x + 0.25, y: 1.65, w: 3.4, h: 0.5, fontFace: HEAD, fontSize: 22, bold: true, color: c, isTextBox: true, margin: 0 });
      s.addText(sub, { x: x + 0.25, y: 2.15, w: 3.4, h: 0.4, fontFace: BODY, fontSize: 15, italic: true, color: MUTED, isTextBox: true, margin: 0 });
      s.addText(body, { x: x + 0.25, y: 2.6, w: 3.4, h: 1.5, fontFace: BODY, fontSize: 15, color: INK, valign: "top", isTextBox: true, margin: 0 });
    });
    img(s, FIG("final/data_examples.png"), M, 4.45, 8.2, 2.35);
    bullets(s, [
      [{ text: "Zero-reference: ", bold: true }, { text: "normal-light images never enter training" }],
      [{ text: "No test leakage: ", bold: true }, { text: "all choices made on validation" }],
      [{ text: "3 seeds ", bold: true }, { text: "for every reported number" }],
    ], 9.1, 4.5, 3.7, 2.4, 15);
  },
  notes: `
We use the LOL version 1 dataset. It has 485 training pairs and 15 test pairs of the same scene shot at low and normal exposure.
Because our method is zero-reference, we only use the low-light half of the training set. Images are resized to 256 by 256 with Lanczos filtering and scaled to the range zero to one; there's no augmentation.
For a fair protocol, we held out every tenth training image, 49 in total, as a validation set. Their normal-light references are used only to choose the weights of our new losses. Once those were fixed, we retrained the final models on all 485 images with three seeds, and evaluated each final model exactly once on the 15 test images at full 600 by 400 resolution. So nothing about the test set influenced any decision, and every number we show is a mean and standard deviation over three seeds.` });

add({ title: "First, we validated the reproduction and the evaluator", who: "Bella", time: 50,
  draw: (s) => {
    table(s, [
      ["Model (LOL eval15)", "PSNR ↑", "SSIM ↑"],
      ["Zero-DCE, published", "14.86", "0.562"],
      ["Official checkpoint, our evaluator", "{{official.psnr!}}", "{{official.ssim:3!}}"],
      ["Our Zero-DCE, 3 seeds", "{{base.psnr}}", "{{base.ssim:3}}"],
    ], M, 1.6, 7.4, [3.8, 1.8, 1.8]);
    stat(s, "{{base.excess_noise_darkest:1!}}×", "noise vs. reference in the darkest regions, our baseline", 8.8, 1.5, 3.9, RED);
    stat(s, "{{official.excess_noise_darkest:1!}}×", "same measure, official checkpoint", 8.8, 3.4, 3.9, NAVY);
    s.addText("The evaluator reproduces the published official numbers exactly, so all comparisons use one pipeline.", { x: M, y: 4.0, w: 7.4, h: 0.8, fontSize: 15, color: MUTED, italic: true, isTextBox: true, margin: 0 });
  },
  notes: `
Before changing anything, we needed a baseline we could trust. We implemented Zero-DCE from scratch and evaluated the official released checkpoint with our own evaluation code. It reproduces the published PSNR of 14.86 and SSIM of 0.562 exactly, so our metrics match the literature.
Our own model, trained on LOL with three seeds, gets about the same PSNR and a slightly lower SSIM.
But the midterm also gave us the number that motivates this whole project: in the darkest regions, our baseline's output is about {{base.excess_noise_darkest:1!}} times noisier than the real well-lit photo, versus about {{official.excess_noise_darkest:1!}} times for the official checkpoint. Our model brightens dark scenes more, and pays for it in noise. Mark will now explain the model and how we attacked that.` });

add({ title: "DCE-Net: a 7-layer curve estimator", who: "Mark", time: 70,
  draw: (s) => {
    img(s, FIG("diagrams/architecture.png"), M, 1.35, 12.1, 4.1);
    bullets(s, [
      [{ text: "Fully convolutional, stride 1: ", bold: true }, { text: "a curve for every pixel, any image size" }],
      [{ text: "Skip connections (concatenation): ", bold: true }, { text: "early detail reaches the output layers" }],
      [{ text: "tanh output: ", bold: true }, { text: "keeps every curve parameter in [−1, 1]" }],
    ], M, 5.5, 12, 1.4, 17);
  },
  notes: `
Thanks Bella. This is DCE-Net, the model inside both Zero-DCE and our method. It's seven 3 by 3 convolutional layers with 32 channels and ReLU, and no pooling or striding, so the output has the same resolution as the input. That's important: every single pixel gets its own curve, and the network works on any image size.
The red arrows are skip connections. Like in a U-Net, but without the down-sampling, layer 3's features are concatenated with layer 4's before layer 5, and so on symmetrically. This passes fine spatial detail from early layers directly to the output layers.
The last layer outputs 24 channels through a tanh: that's 8 iterations times 3 colour channels of curve parameters, each squashed into minus one to one. We'll see on the next slide why that bound matters. In total it's 79,416 parameters.` });

add({ title: "Curves: brightening by iteration, and why noise explodes", who: "Mark", time: 60,
  draw: (s) => {
    img(s, FIG("diagrams/curves.png"), M, 1.35, 8.2, 3.3);
    img(s, FIG("diagrams/noise_gain.png"), M, 4.7, 8.2, 2.25);
    card(s, 9.1, 1.45, 3.65, 2.5, "LE(I) = I + A·I·(1 − I)", "Fixes 0 and 1; monotone when |A| ≤ 1, so brightness order is preserved.");
    card(s, 9.1, 4.15, 3.65, 2.6, "Slope = noise gain", "8 steps with A = 1 give slope 2⁸ = 256 near black: dark-pixel noise ×256.", RED, "FBEAEC");
  },
  notes: `
Each step applies this quadratic curve: the new intensity is I plus A times I times one minus I. It always maps zero to zero and one to one, and because the tanh keeps A between minus one and one, the curve is always increasing, so the brightness order of pixels is preserved.
One step can only brighten so much, so it's applied eight times with different parameter maps. On the right you can see that eight steps with A equal to one can lift very dark values to mid-grey.
And here's the core of our problem: the slope of that curve near black. Each step can double the slope, so after eight steps a dark pixel's small noise can be multiplied by up to 256. The bottom plot shows the effect on a flat wall: a tiny wiggle in the dark input becomes a big wiggle after brightening.` });

add({ title: "Baseline loss: four non-reference terms", who: "Mark", time: 45,
  draw: (s) => {
    const items = [
      ["Spatial consistency", "×1", "Keep the brightness differences between each 4×4 region and its neighbours"],
      ["Exposure", "×10", "Push every 16×16 patch's mean brightness to E = 0.6"],
      ["Colour constancy", "×5", "Make the image's mean R, G and B similar"],
      ["Illumination smoothness", "×200", "Total variation of the curve maps A"],
    ];
    items.forEach(([h, w_, b], i) => {
      const x = M + (i % 2) * 6.15, y = 1.5 + Math.floor(i / 2) * 2.3;
      card(s, x, y, 5.9, 2.05, `${h}   ${w_}`, b);
    });
    s.addText("Weights follow the official code. Nothing here measures noise.", { x: M, y: 6.25, w: 12, h: 0.5, fontSize: 17, color: RED, bold: true, isTextBox: true, margin: 0 });
  },
  notes: `
The baseline is trained with four losses, using the weights from the official code. Spatial consistency keeps the contrast between neighbouring regions the same as in the input. Exposure pushes every 16 by 16 patch towards a brightness of 0.6. Colour constancy keeps the average red, green and blue balanced. And illumination smoothness is a total-variation penalty on the curve maps.
Notice that nothing here looks at noise. The smoothness term smooths the curve parameters, not the image, so a smooth curve can still multiply noise. And the exposure term actively rewards brightening the darkest pixels the most, which is exactly where noise is worst.` });

add({ title: "Measuring the problem: noise by input darkness", who: "Mark", time: 60,
  draw: (s) => {
    img(s, FIG("final/noise_method.png"), M, 1.35, 6.4, 5.3);
    bullets(s, [
      "Cut each test image into 20×20 patches; keep the 30% flattest (judged on the reference)",
      "Noise = std of the residual after a Gaussian blur",
      [{ text: "Excess noise ", bold: true }, { text: "= output noise ÷ reference noise (1 = as clean as the real photo)" }],
      "Group patches into 5 equal-size bins by input brightness",
    ], 7.3, 1.5, 5.5, 3.5, 16);
    stat(s, "{{base.excess_noise_darkest:1!}}×", "baseline excess noise in the darkest bin", 7.3, 5.0, 5.4, RED);
  },
  notes: `
To fix noise we first had to measure it, and PSNR doesn't do that well. So we built our own measure. We cut each test image into 20 by 20 patches and keep only the 30 percent flattest ones, judged on the well-lit reference, because in a flat patch any pixel variation is noise rather than texture. In each patch, noise is the standard deviation left after subtracting a blurred copy.
Excess noise is the output's noise divided by the reference photo's noise, so one means as clean as the real well-lit image. Finally we sort patches into five equal-size bins by how dark the input was.
For our baseline, excess noise grows steadily with darkness, reaching about {{base.excess_noise_darkest:1!}} times in the darkest bin. That number is our main target.` });

add({ title: "NA-DCE: three noise-aware terms, still zero-reference", who: "Mark", time: 95,
  draw: (s) => {
    const cw = 2.95;
    const cards = [
      ["Gated TV", "Penalise pixel-to-pixel changes of the output, weighted by input darkness w = (1 − L)⁸."],
      ["Neighbour (N2N)", "Two half-size images from neighbouring pixels have independent noise. Enhanced, they must agree."],
      ["Gain cap", "Exact slope G = Π(1 + Aₙ(1 − 2Iₙ)). Penalise G > 8 where the input is dark."],
      ["Brightness control", "Darker output = less noise for free. An exposure-only run (E = 0.5) matches our brightness, to isolate real noise removal."],
    ];
    cards.forEach(([h, b], i) => card(s, M + i * (cw + 0.12), 1.45, cw, 2.75, h, b, i < 3 ? RED : NAVY, i < 3 ? "FBEAEC" : TINT));
    img(s, FIG("diagrams/neighbor_sampler.png"), M, 4.4, 8.0, 2.55);
    s.addText(fill("L = L_DCE + λ_gtv·L_gtv + λ_n2n·L_n2n + λ_gain·L_gain"), { x: 8.85, y: 4.6, w: 3.9, h: 1.0, fontFace: "Cambria Math", fontSize: 16, color: NAVY, isTextBox: true, margin: 0 });
    s.addText("No new parameters, same inference cost. Weights chosen on validation.", { x: 8.85, y: 5.6, w: 3.9, h: 1.0, fontSize: 15, color: MUTED, italic: true, isTextBox: true, margin: 0 });
  },
  notes: `
Here's our method. We add three terms, each weighted by a darkness map computed from the input: roughly one in black regions and close to zero in bright ones.
First, gated total variation. Instead of smoothing the curve maps, we penalise pixel-to-pixel changes in the output image, mostly where the input was dark. Because the curves are per pixel, the network can satisfy this by bending curves to cancel noise, not only by brightening less.
Second, neighbour consistency, adapted from Neighbor2Neighbor. From every 2 by 2 block we pick two neighbouring pixels, giving two half-size images with the same content but independent noise. We enhance one and ask it to match the enhanced image at the neighbouring pixel. Since that neighbour's noise is independent, the only way to match on average is to remove noise. This is self-supervised denoising, with no clean image needed.
Third, a gain cap. Using the chain rule through the eight curve steps, we compute each pixel's exact slope, which is its noise gain, and penalise gains above 8 in dark regions. This attacks amplification directly, but it also limits how much the darkest pixels can be brightened.
There's one trap. Any of these terms can lower noise partly by just brightening less, and a darker image is automatically less noisy. So we also trained an exposure-only control: the plain baseline with a lower exposure target, 0.5, which ends up exactly as bright as NA-DCE. Comparing against it tells us how much noise we removed beyond simply being darker. We also tried an adaptive exposure target, but on validation it was no better than the fixed 0.5, so we dropped it.
None of this adds parameters or inference cost; the weights were chosen on the validation set.` });

add({ title: "Training setup", who: "Mark", time: 35,
  draw: (s) => {
    table(s, [
      ["Setting", "Value"],
      ["Optimiser", "Adam, lr 1e-4, weight decay 1e-4, grad-norm clip 0.1"],
      ["Batch / epochs", "8 / 100, final-epoch checkpoint"],
      ["Input", "256×256 train, full 600×400 test"],
      ["Seeds", "1, 2, 3 for every configuration"],
      ["Hardware", "RTX 4070 Laptop GPU, about 10 min per run"],
      ["Loss weights", "{{LAMBDAS}}"],
    ], M, 1.5, 8.2, [2.4, 5.8]);
    card(s, 9.2, 1.5, 3.55, 4.0, "Configurations", "Baseline (Zero-DCE)\nExposure-only, E = 0.5\n+ gated TV\n+ neighbour\n+ gain cap\nNA-DCE (all three)\nNA-DCE-S (stronger)", NAVY);
  },
  notes: `
Training follows the official Zero-DCE recipe: Adam with learning rate 10 to the minus 4, weight decay, gradient clipping at 0.1, batch size 8, and 100 epochs. Each run takes about ten minutes on a laptop GPU.
We picked the loss weights on 49 held-out training images, then retrained seven configurations on all 485 images with three seeds each: the baseline, the exposure-only control, each new term on its own, all three together, which we call NA-DCE, and a stronger variant, NA-DCE-S. The test set was used once per final model. Bella will now take you through what happened.` });

add({ title: "Main results on LOL eval15", who: "Bella", time: 70,
  draw: (s) => {
    table(s, [
      ["Method", "PSNR ↑", "SSIM ↑", "LPIPS ↓", "Excess noise, darkest ↓", "LOL-v2 PSNR ↑"],
      ["Zero-DCE, published", "14.86", "0.562", "0.372", "–", "–"],
      ["RUAS / SCI, published", "16.41 / 14.78", "0.503 / 0.525", "0.364 / 0.366", "–", "–"],
      ["Zero-DCE official ckpt (our eval.)", "{{official.psnr!}}", "{{official.ssim:3!}}", "{{official.lpips:3!}}", "{{official.excess_noise_darkest:2!}}", "{{v2_official.psnr!}}"],
      ["Zero-DCE, our reproduction", "{{base.psnr}}", "{{base.ssim:3}}", "{{base.lpips:3}}", "{{base.excess_noise_darkest}}", "{{v2_base.psnr!}}"],
      ["Exposure-only control (E = 0.5)", "{{exp05.psnr}}", "{{exp05.ssim:3}}", "{{exp05.lpips:3}}", "{{exp05.excess_noise_darkest}}", "{{v2_exp05.psnr!}}"],
      [`NA-DCE (ours)`, `{{${PROPOSED}.psnr}}`, `{{${PROPOSED}.ssim:3}}`, `{{${PROPOSED}.lpips:3}}`, `{{${PROPOSED}.excess_noise_darkest}}`, `{{v2_${PROPOSED}.psnr!}}`],
    ], M, 1.5, 12.1, [3.7, 1.75, 1.6, 1.6, 1.95, 1.5], { boldRow: 5 });
    s.addText("Published: DiffLL (Jiang et al., 2023), Table 1. Ours: mean ± std over 3 seeds, full resolution, same evaluator. LOL-v2: 247 real pairs not in LOL v1.", { x: M, y: 4.55, w: 12.1, h: 0.4, fontSize: 12, color: MUTED, isTextBox: true, margin: 0 });
    s.addText(fill("{{RESULT_TAKEAWAY}}"), { x: M, y: 5.1, w: 12.1, h: 1.5, fontSize: 18, color: NAVY, bold: true, isTextBox: true, margin: 0 });
  },
  notes: `{{NOTES_MAIN}}` });

add({ title: "Is it just darker? Noise vs. brightness", who: "Bella", time: 55,
  draw: (s) => {
    img(s, FIG("final/tradeoff_test.png"), M, 1.3, 7.9, 5.5);
    stat(s, "{{FULL_RESID}}", "units of excess noise below the 'just darker' line (NA-DCE)", 8.8, 1.5, 4.0, RED);
    s.addText(fill("{{TRADEOFF_TAKEAWAY}}"), { x: 8.8, y: 3.4, w: 4.0, h: 3.3, fontSize: 16, color: INK, valign: "top", isTextBox: true, margin: 0 });
  },
  notes: `{{NOTES_TRADEOFF}}` });

add({ title: "Noise by darkness: before and after", who: "Bella", time: 50,
  draw: (s) => {
    img(s, FIG("final/noise_by_darkness.png"), M, 1.35, 8.3, 5.4);
    stat(s, "{{base.excess_noise_darkest:1!}}× → {{" + PROPOSED + ".excess_noise_darkest:1!}}×", "darkest-bin excess noise, baseline → NA-DCE", 9.1, 1.6, 3.8, RED);
    s.addText(fill("{{NOISE_TAKEAWAY}}"), { x: 9.1, y: 3.6, w: 3.7, h: 3.0, fontSize: 16, color: INK, valign: "top", isTextBox: true, margin: 0 });
  },
  notes: `{{NOTES_NOISE}}` });

add({ title: "Ablation: what each term does", who: "Mark", time: 65,
  draw: (s) => {
    const r = (name, label) => [label, `{{${name}.psnr}}`, `{{${name}.ssim:3!}}`, `{{${name}.excess_noise_darkest}}`, `{{${name}.brightness:2!}}`];
    table(s, [
      ["Configuration", "PSNR ↑", "SSIM ↑", "Excess noise, darkest ↓", "Brightness"],
      r("base", "Baseline (Zero-DCE)"), r("exp05", "Exposure-only, E = 0.5"), r("gtv", "+ gated TV"), r("n2n", "+ neighbour (N2N)"),
      r("gain", "+ gain cap"), r("full", "All three (NA-DCE)"), r("full_strong", "All three, stronger (NA-DCE-S)"),
    ], M, 1.4, 12.1, [4.0, 2.2, 1.6, 2.6, 1.7], { boldRow: 5 });
    s.addText(fill("{{ABLATION_TAKEAWAY}}"), { x: M, y: 4.95, w: 12.1, h: 1.75, fontSize: 17, color: INK, valign: "top", isTextBox: true, margin: 0 });
  },
  notes: `{{NOTES_ABLATION}}` });

add({ title: "Before and after", who: "Bella", time: 50,
  draw: (s) => { img(s, FIG("final/qualitative_grid.png"), M, 1.3, 12.1, 5.65); },
  notes: `{{NOTES_QUAL}}` });

add({ title: "Zoomed in: the darkest flat region", who: "Mark", time: 40,
  draw: (s) => { img(s, FIG("final/zoom_665.png"), M, 1.3, 12.1, 5.65); },
  notes: `{{NOTES_ZOOM}}` });

add({ title: "Demo: the NA-DCE desktop app", who: "Mark", time: 45,
  draw: (s) => {
    img(s, FIG("final/app_screenshot.png"), M, 1.35, 8.4, 5.4);
    bullets(s, [
      "Open any photo, pick a model, drag the before/after slider",
      "Live strength and colour sliders; optional clean-up of near-black JPEG noise",
      "Runs on CPU: model exported to ONNX (317 KB), 45 MB .exe",
      "Download: GitHub release",
    ], 9.3, 1.5, 3.5, 4.5, 16);
  },
  notes: `
To make the work usable, we packaged it as a Windows desktop app. You open any photo, choose between our NA-DCE model, our Zero-DCE reproduction or the official weights, and drag the slider to compare before and after. The strength and colour sliders update live. There is also an option to smooth near-black areas before enhancing: real phone photos often store their shadows as almost pure black plus compression noise, and brightening that by ten to a hundred times gives coloured speckle and a hard edge.
We exported the model and the curve iterations to a single ONNX graph, only about 300 kilobytes, so the app runs on the CPU without PyTorch, and the whole executable is about 45 megabytes.
[PLAY 30 to 40 SECOND SCREEN RECORDING HERE: open a night photo, enhance, drag slider, switch to baseline and back, zoom on a dark area.]` });

add({ title: "Failure analysis", who: "Mark", time: 65,
  draw: (s) => {
    const fails = [
      ["Darkest scenes under-exposed", "{{FAIL1}}"],
      ["Dim scenes over-exposed", "{{FAIL2}}"],
      ["Mid-tones and colour casts", "{{FAIL3}}"],
    ];
    fails.forEach(([h, b], i) => card(s, M + i * 4.1, 1.5, 3.9, 3.4, h, b, RED, "FBEAEC"));
    img(s, FIG("final/failure_examples.png"), M, 5.05, 12.1, 1.9);
  },
  notes: `{{NOTES_FAIL}}` });

add({ title: "Limitations, conclusions and future work", who: "Bella", time: 60,
  draw: (s) => {
    card(s, M, 1.45, 5.9, 2.5, "What we found", "{{CONCLUSION}}", NAVY);
    card(s, M, 4.15, 5.9, 2.6, "Limitations", "Small main test set (15). On 247 unseen LOL-v2 pairs the noise gain holds, the PSNR margin over the control does not. Trained on LOL only. Darkening and denoising separated only approximately. Detection study and user study dropped for time.", RED, "FBEAEC");
    card(s, 6.75, 1.45, 5.95, 5.3, "Future work", "• A scene-level prior for how bright a scene should be\n• Darkness weight from a noise estimate instead of brightness, reaching the mid-tones\n• Train on more varied data (SICE, real night photos)\n• Test whether lower noise helps a frozen object detector (ExDark + YOLO)", NAVY);
  },
  notes: `{{NOTES_CONCL}}` });

add({ title: "Contributions, AI use and references", who: "Both", time: 40,
  draw: (s) => {
    card(s, M, 1.45, 5.9, 2.35, "Bella Xu (50%)", "Coordination and submission, literature review and related work, qualitative and failure analysis, report writing, presentation.");
    card(s, M, 3.95, 5.9, 2.35, "Mark Nistor (50%)", "Model, losses, training and evaluation code, noise metric, experiments and ablations, desktop app, report writing, presentation.");
    s.addText("AI use: Claude (Anthropic) helped with literature checks, debugging, parts of the final-phase code, and drafting report and slide text. All experiments were run and checked by us.",
      { x: M, y: 6.4, w: 5.9, h: 0.65, fontSize: 11, color: MUTED, isTextBox: true, margin: 0 });
    const refs = [
      "Guo et al. Zero-DCE. CVPR 2020. arXiv:2001.06826",
      "Li, Guo, Loy. Zero-DCE++. TPAMI 2021. arXiv:2103.00860",
      "Wei et al. RetinexNet / LOL dataset. BMVC 2018",
      "Huang et al. Neighbor2Neighbor. CVPR 2021",
      "Xu et al. SNR-Aware enhancement. CVPR 2022",
      "Liu et al. RUAS. CVPR 2021 · Ma et al. SCI. CVPR 2022",
      "Cao et al. ZLEN. Appl. Sci. 2024 · Shi et al. ZERO-IG. CVPR 2024",
      "Zamir et al. MIRNet. ECCV 2020 · Jiang et al. DiffLL. TOG 2023",
      "Zhang et al. LPIPS. CVPR 2018 · Li et al. LLIE survey. TPAMI 2021",
      "Yang et al. LOL-v2. TIP 2021 · Mittal et al. NIQE. SPL 2013",
      "Code: github.com/MarkLaMer/Noise-Aware-Deep-Curve-Estimation",
    ];
    s.addText("References", { x: 6.75, y: 1.45, w: 6, h: 0.45, fontFace: HEAD, fontSize: 18, bold: true, color: NAVY, isTextBox: true, margin: 0 });
    s.addText(refs.map((t, i) => ({ text: t, options: { breakLine: i < refs.length - 1 } })),
      { x: 6.75, y: 1.95, w: 6, h: 4.9, fontSize: 12, color: INK, valign: "top", paraSpaceAfter: 4, isTextBox: true, margin: 0 });
  },
  notes: `
BELLA: Our work was split evenly. I coordinated the project and submission, led the literature review, and did the qualitative and failure analysis and much of the report writing.
MARK: I implemented the model, losses, training and evaluation code and the noise measure, ran the experiments, and built the desktop app.
BELLA: We used Claude as a supporting tool for literature checks, debugging, parts of the final code and drafting text, and we ran and verified every experiment ourselves. Our references are on the right, and the code, trained models and app are on our GitHub.
MARK: Thanks for watching.` });

// ======================= OUTPUT =======================
const lambdas = NARR.LAMBDAS || "TBD";
pres.writeFile({ fileName: path.join(OUTDIR, "Group8_Presentation.pptx") }).then(() => {
  const total = script.reduce((a, b) => a + b.time, 0);
  const mmss = (t) => `${Math.floor(t / 60)}:${String(t % 60).padStart(2, "0")}`;
  const per = {};
  script.forEach((x) => { per[x.who] = (per[x.who] || 0) + x.time; });
  let md = `# NA-DCE presentation script\n\nTarget ${mmss(total)} (allowed 18:00 to 22:00). Speaking time by slide owner: ` +
    Object.entries(per).map(([k, v]) => `${k} ${mmss(v)}`).join(", ") + ".\n" +
    "About 130 words per minute is a natural pace; the word count after each slide lets you check.\n\n";
  for (const x of script) {
    md += `## ${x.n}. ${x.title}\n\n**${x.who}** · ${x.time}s · ends at ${mmss(x.clock)} · ${x.words} words\n\n${x.notes.replace(/\{\{LAMBDAS\}\}/g, lambdas)}\n\n`;
  }
  fs.writeFileSync(path.join(OUTDIR, "script.md"), md);
  console.log(`wrote ${script.length} slides, ${mmss(total)}`, per);
});
