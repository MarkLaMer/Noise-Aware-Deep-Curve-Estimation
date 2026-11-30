"""NA-DCE desktop demo: open a dark photo, enhance it, compare before/after, save.

Runs the exported ONNX models with onnxruntime on the CPU; no PyTorch needed.
    python app/nadce_app.py          (or the packaged NA-DCE.exe)
"""
import glob
import os
import sys
import threading
import time
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import numpy as np
import onnxruntime as ort
from PIL import Image, ImageTk

MAX_SIDE = 1200  # longer side used for enhancement; keeps CPU memory and time reasonable for phone photos
MODEL_NAMES = {  # file stem -> label shown in the menu, in menu order
    "nadce": "NA-DCE (noise-aware, ours)",
    "zero_dce_baseline": "Zero-DCE (our reproduction)",
    "zero_dce_official": "Zero-DCE (official weights)",
}
BG, PANEL, FG, ACCENT = "#14171c", "#1d2128", "#e6e8eb", "#fabd0f"
DARK_T = 0.04        # brightness below which pixels are mostly quantisation / JPEG colour noise
EPS = 1 / 255


def _box(x, k, axis):
    p = k // 2
    pad = [(0, 0)] * x.ndim
    pad[axis] = (p + 1, p)
    c = np.cumsum(np.pad(x, pad, mode="edge"), axis=axis, dtype=np.float64)
    n = x.shape[axis]
    return ((np.take(c, range(k, k + n), axis=axis) - np.take(c, range(n), axis=axis)) / k).astype(np.float32)


def blur(x, sigma):
    """Approximate Gaussian blur of std sigma (three box passes per axis)."""
    k = max(1, int(round(np.sqrt(4 * sigma * sigma + 1)))) | 1
    for _ in range(3):
        x = _box(_box(x, k, 0), k, 1)
    return x


def clean_dark(x):
    """Replace near-black pixels by a blurred copy before enhancement.

    Below ~4% brightness a JPEG stores little but rounding and colour-compression noise, and crushed
    blacks are exactly 0, which no curve can lift. Brightening that by 10-100x gives green/magenta
    speckle and a hard edge around the black area. Blending toward a wide blur there (weight grows
    as the neighbourhood gets darker) keeps lit areas untouched and makes the fall-off to black smooth.
    Only dark pixels enter the blur (normalised convolution): otherwise a bright subject leaks into the
    black around it, and the model amplifies that leak into a glowing halo.
    """
    own = x.mean(2, keepdims=True)
    m = np.clip(1 - own / DARK_T, 0, 1) ** 2  # how much each pixel may contribute to its neighbours' blur
    sigma = max(x.shape[:2]) / 60
    b = blur(x * m, sigma) / np.maximum(blur(m, sigma), 1e-6)
    level = np.maximum(b.mean(2, keepdims=True), own)  # a lit pixel is never blurred
    w = np.sqrt(np.clip(1 - level / DARK_T, 0, 1))
    grey = b.mean(2, keepdims=True)
    b = grey + (1 - w) * (b - grey)  # the darker, the less of the (mostly compression-noise) colour is kept
    return x * (1 - w) + b * w


def mix(x, y, strength, colour):
    """Strength: per-pixel gain y/x raised to `strength` (a log-space blend, so 50% looks half-way).
    Colour: saturation of the result around its own grey level (1 = as the model produced it)."""
    out = np.exp((1 - strength) * np.log(x + EPS) + strength * np.log(y + EPS)) - EPS
    if colour != 1.0:
        grey = out.mean(2, keepdims=True)
        out = grey + colour * (out - grey)
    return np.clip(out, 0, 1)


def resource_dir():
    return getattr(sys, "_MEIPASS", os.path.dirname(os.path.abspath(__file__)))


def find_models():
    found = {os.path.splitext(os.path.basename(p))[0]: p
             for p in glob.glob(os.path.join(resource_dir(), "models", "*.onnx"))}
    ordered = [(MODEL_NAMES[k], found[k]) for k in MODEL_NAMES if k in found]
    ordered += [(k, p) for k, p in sorted(found.items()) if k not in MODEL_NAMES]
    return ordered


class App:
    def __init__(self, root):
        self.root = root
        root.title("NA-DCE: Noise-Aware Low-Light Enhancement")
        root.configure(bg=BG)
        root.geometry("1360x820")
        root.minsize(800, 520)

        self.models = find_models()
        self.sessions = {}
        self.src = None       # input as float32 (H,W,3) in [0,1]
        self.base = None      # input fed to the model (src, or src with dark areas cleaned)
        self.full = None      # model output at full strength
        self.out = None       # what is shown and saved: full mixed with base by the sliders
        self.split = 0.5      # position of the before/after divider (0..1)
        self.src_name = ""
        self._job = 0
        self._build_ui()
        if not self.models:
            messagebox.showerror("No models", "No .onnx models found in the models folder.")

    # ---------- UI ----------
    def _build_ui(self):
        style = ttk.Style()
        style.theme_use("clam")
        style.configure("TFrame", background=PANEL)
        style.configure("TLabel", background=PANEL, foreground=FG, font=("Segoe UI", 10))
        style.configure("Status.TLabel", background=BG, foreground="#9aa3ad", font=("Segoe UI", 9))
        style.configure("TButton", font=("Segoe UI", 10), padding=6)
        style.configure("Accent.TButton", font=("Segoe UI", 10, "bold"), padding=6,
                        background=ACCENT, foreground="#111")
        style.map("Accent.TButton", background=[("active", "#ffd451")])
        style.configure("TRadiobutton", background=PANEL, foreground=FG, font=("Segoe UI", 10))
        style.configure("Horizontal.TScale", background=PANEL)
        style.configure("TCheckbutton", background=PANEL, foreground=FG, font=("Segoe UI", 10))
        style.map("TCheckbutton", background=[("active", PANEL)])
        style.map("TRadiobutton", background=[("active", PANEL)])

        bar = ttk.Frame(self.root, padding=(10, 8))
        bar.pack(side=tk.TOP, fill=tk.X)
        ttk.Button(bar, text="Open image…", style="Accent.TButton", command=self.open_image).pack(side=tk.LEFT)
        self.save_btn = ttk.Button(bar, text="Save result…", command=self.save_image, state=tk.DISABLED)
        self.save_btn.pack(side=tk.LEFT, padx=(6, 18))

        ttk.Label(bar, text="Model").pack(side=tk.LEFT)
        self.model_var = tk.StringVar(value=self.models[0][0] if self.models else "")
        box = ttk.Combobox(bar, textvariable=self.model_var, values=[m[0] for m in self.models],
                           state="readonly", width=28)
        box.pack(side=tk.LEFT, padx=(6, 18))
        box.bind("<<ComboboxSelected>>", lambda e: self.enhance())

        self.view = tk.StringVar(value="split")
        for txt, val in (("Slider", "split"), ("Side by side", "side"), ("Before", "before"), ("After", "after")):
            ttk.Radiobutton(bar, text=txt, value=val, variable=self.view, command=self.redraw).pack(side=tk.LEFT, padx=3)

        bar2 = ttk.Frame(self.root, padding=(10, 0, 10, 8))
        bar2.pack(side=tk.TOP, fill=tk.X)
        self.strength = self._slider(bar2, "Strength", 1.0, 0.0, 1.0)
        self.colour = self._slider(bar2, "Colour", 1.0, 0.0, 1.5)
        self.clean = tk.BooleanVar(value=True)
        ttk.Checkbutton(bar2, text="Clean dark areas (smooths near-black noise before enhancing)",
                        variable=self.clean, command=self.enhance).pack(side=tk.LEFT, padx=(4, 14))
        ttk.Button(bar2, text="Reset", command=self._reset_sliders).pack(side=tk.LEFT)

        self.canvas = tk.Canvas(self.root, bg=BG, highlightthickness=0, cursor="sb_h_double_arrow")
        self.canvas.pack(fill=tk.BOTH, expand=True)
        self.canvas.bind("<Configure>", lambda e: self.redraw())
        self.canvas.bind("<B1-Motion>", self._drag)
        self.canvas.bind("<Button-1>", self._drag)

        self.status = ttk.Label(self.root, text="Open a dark photo to start.", style="Status.TLabel", padding=(10, 4))
        self.status.pack(side=tk.BOTTOM, fill=tk.X)

    def _slider(self, bar, name, value, lo, hi):
        """Labelled slider that re-mixes the result live while dragging (no model re-run needed)."""
        ttk.Label(bar, text=name).pack(side=tk.LEFT)
        var = tk.DoubleVar(value=value)
        lbl = ttk.Label(bar, text=f"{value:.0%}", width=5)
        ttk.Scale(bar, from_=lo, to=hi, variable=var, length=180).pack(side=tk.LEFT, padx=4)
        lbl.pack(side=tk.LEFT, padx=(0, 18))
        var.trace_add("write", lambda *a: (lbl.config(text=f"{var.get():.0%}"), self._schedule_mix()))
        return var

    def _reset_sliders(self):
        self.strength.set(1.0)
        self.colour.set(1.0)

    def _schedule_mix(self):
        if not getattr(self, "_mix_pending", False):
            self._mix_pending = True
            self.root.after(15, self._remix)

    def _remix(self):
        self._mix_pending = False
        if self.full is None:
            return
        self.out = mix(self.base, self.full, float(self.strength.get()), float(self.colour.get()))
        self.redraw()

    # ---------- actions ----------
    def open_image(self, path=None):
        path = path or filedialog.askopenfilename(
            title="Open a low-light image",
            filetypes=[("Images", "*.png *.jpg *.jpeg *.bmp *.tif *.tiff *.webp"), ("All files", "*.*")])
        if not path:
            return
        try:
            img = Image.open(path)
            img = img.convert("RGB")
        except Exception as e:
            messagebox.showerror("Cannot open image", str(e))
            return
        note = ""
        if max(img.size) > MAX_SIDE:
            s = MAX_SIDE / max(img.size)
            img = img.resize((round(img.width * s), round(img.height * s)), Image.LANCZOS)
            note = f" (resized to {img.width}×{img.height})"
        self.src = np.asarray(img, dtype=np.float32) / 255.0
        self.src_name = os.path.splitext(os.path.basename(path))[0]
        self.out = self.full = None
        self.status.config(text=f"{os.path.basename(path)}{note}")
        self.enhance()

    def session(self, label):
        if label not in self.sessions:
            path = dict(self.models)[label]
            self.sessions[label] = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
        return self.sessions[label]

    def enhance(self):
        if self.src is None or not self.models:
            return
        self._job += 1
        job, label, clean, src = self._job, self.model_var.get(), self.clean.get(), self.src
        self.status.config(text=f"Enhancing with {label}…")

        def work():
            t = time.perf_counter()
            base = clean_dark(src) if clean else src
            x = base.transpose(2, 0, 1)[None].copy()
            y = self.session(label).run(None, {"image": x, "strength": np.ones(1, np.float32)})[0]
            dt = time.perf_counter() - t
            self.root.after(0, self._done, job, base, y[0].transpose(1, 2, 0), label, dt)

        threading.Thread(target=work, daemon=True).start()

    def _done(self, job, base, full, label, dt):
        if job != self._job:   # a newer request superseded this one
            return
        self.base, self.full = base, full
        self._remix()
        h, w = full.shape[:2]
        self.status.config(text=f"{label}  ·  {w}×{h}  ·  {dt * 1000:.0f} ms on CPU  ·  "
                                f"mean brightness {self.src.mean():.2f} → {self.out.mean():.2f}"
                                + ("  ·  dark areas cleaned" if self.clean.get() else ""))
        self.save_btn.config(state=tk.NORMAL)

    def save_image(self):
        if self.out is None:
            return
        path = filedialog.asksaveasfilename(defaultextension=".png", initialfile=f"{self.src_name}_enhanced.png",
                                            filetypes=[("PNG", "*.png"), ("JPEG", "*.jpg")])
        if path:
            Image.fromarray((self.out * 255).round().astype(np.uint8)).save(path)
            self.status.config(text=f"Saved {path}")

    def _drag(self, e):
        if self.view.get() == "split" and getattr(self, "_box", None):
            x0, w = self._box
            self.split = min(1.0, max(0.0, (e.x - x0) / max(w, 1)))
            self.redraw()

    # ---------- drawing ----------
    def redraw(self):
        c = self.canvas
        c.delete("all")
        cw, ch = c.winfo_width(), c.winfo_height()
        if self.src is None:
            c.create_text(cw // 2, ch // 2, text="Open image…  to load a dark photo", fill="#6b7480",
                          font=("Segoe UI", 14))
            return
        before = self.src
        after = self.out if self.out is not None else self.src
        mode = self.view.get()
        h, w = before.shape[:2]
        pad = 12

        def to_photo(arr, scale):
            im = Image.fromarray((arr * 255).round().astype(np.uint8))
            return ImageTk.PhotoImage(im.resize((max(1, round(w * scale)), max(1, round(h * scale))), Image.BILINEAR))

        if mode == "side":
            scale = min((cw - 3 * pad) / (2 * w), (ch - 2 * pad - 24) / h)
            dw, dh = round(w * scale), round(h * scale)
            x0, y0 = (cw - 2 * dw - pad) // 2, (ch - dh) // 2 + 10
            self._imgs = [to_photo(before, scale), to_photo(after, scale)]
            for i, (im, txt) in enumerate(zip(self._imgs, ("Before", "After"))):
                xi = x0 + i * (dw + pad)
                c.create_image(xi, y0, image=im, anchor="nw")
                c.create_text(xi + dw // 2, y0 - 12, text=txt, fill=FG, font=("Segoe UI", 10, "bold"))
            return

        scale = min((cw - 2 * pad) / w, (ch - 2 * pad) / h)
        dw, dh = round(w * scale), round(h * scale)
        x0, y0 = (cw - dw) // 2, (ch - dh) // 2
        self._box = (x0, dw)
        if mode in ("before", "after"):
            self._imgs = [to_photo(before if mode == "before" else after, scale)]
            c.create_image(x0, y0, image=self._imgs[0], anchor="nw")
            return

        cut = round(w * self.split)  # columns of the source image shown as "before"
        comp = after.copy()
        comp[:, :cut] = before[:, :cut]
        self._imgs = [to_photo(comp, scale)]
        c.create_image(x0, y0, image=self._imgs[0], anchor="nw")
        xs = x0 + round(dw * self.split)
        c.create_line(xs, y0, xs, y0 + dh, fill=ACCENT, width=2)
        c.create_oval(xs - 9, y0 + dh // 2 - 9, xs + 9, y0 + dh // 2 + 9, fill=ACCENT, outline="")
        for txt, x, anchor in (("BEFORE", x0 + 10, "nw"), ("AFTER", x0 + dw - 10, "ne")):
            t = c.create_text(x, y0 + 10, text=txt, anchor=anchor, fill=FG, font=("Segoe UI", 10, "bold"))
            bx = c.bbox(t)
            r = c.create_rectangle(bx[0] - 6, bx[1] - 3, bx[2] + 6, bx[3] + 3, fill="#14171c", outline="")
            c.tag_lower(r, t)


def main():
    """Usage: NA-DCE.exe [image] [--screenshot out.png]  (screenshot: capture the window once enhanced, then quit)"""
    args = sys.argv[1:]
    shot = None
    if "--screenshot" in args:
        i = args.index("--screenshot")
        shot = args[i + 1]
        del args[i:i + 2]
    if sys.platform == "win32":
        try:  # crisp rendering on scaled displays, and window coordinates in real pixels
            import ctypes
            ctypes.windll.shcore.SetProcessDpiAwareness(1)
        except (AttributeError, OSError):
            pass
    root = tk.Tk()
    try:
        root.iconbitmap(os.path.join(resource_dir(), "icon.ico"))
    except tk.TclError:
        pass
    app = App(root)
    if args:
        root.after(300, app.open_image, args[0])
    if shot:
        root.attributes("-topmost", True)  # so the grab shows the app, not whatever window is in front

        def capture():
            if app.out is None:
                root.after(300, capture)
                return
            from PIL import ImageGrab
            root.update()
            x, y = root.winfo_rootx(), root.winfo_rooty()
            ImageGrab.grab((x, y, x + root.winfo_width(), y + root.winfo_height())).save(shot)
            root.destroy()
        root.after(1500, capture)
    root.mainloop()


if __name__ == "__main__":
    main()
