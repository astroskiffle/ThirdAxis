#!/usr/bin/env python3
"""Rebuild the blue (Z) channel of 2-channel normal maps. No arguments = GUI."""
import argparse, glob, math, struct, sys
from pathlib import Path
import cv2, numpy as np
from PIL import Image

LAYOUTS = {"rg": "BC5 / RG (X=R, Y=G)", "dxt5nm": "DXT5nm (X=A, Y=G)"}

# ---------- loading: everything becomes HxWx4 uint16 RGBA ----------
def bc4(blocks, signed=False):
    """(N,8) bytes -> (N,16) floats in 0..1, without rounding to 8 bits."""
    ends = blocks[:, :2].view(np.int8) if signed else blocks[:, :2]
    a, b = (ends[:, i].astype(np.float32) for i in (0, 1))
    mode8 = a > b
    if signed:
        a, b = np.maximum(a, -127), np.maximum(b, -127)
    pal = np.empty((len(blocks), 8), np.float32)
    pal[:, 0], pal[:, 1] = a, b
    for i in range(1, 7):
        six = (a*(5-i) + b*i)/5 if i < 5 else np.full_like(a, (-127 if i == 5 else 127) if signed else (0 if i == 5 else 255))
        pal[:, i+1] = np.where(mode8, (a*(7-i) + b*i)/7, six)
    bits = sum(blocks[:, 2+i].astype(np.uint64) << np.uint64(8*i) for i in range(6))
    idx = np.stack([(bits >> np.uint64(3*k)).astype(np.uint8) & 7 for k in range(16)], 1)
    v = np.take_along_axis(pal, idx, 1)
    return (v/127 + 1)/2 if signed else v/255

def bc1_colour(blocks):
    """Colour half of a BC3 block -> (N,16,3) floats."""
    w = blocks.view("<u2")
    ends = [np.stack([(w[:, i] >> 11)/31, ((w[:, i] >> 5) & 63)/63, (w[:, i] & 31)/31], 1) for i in (0, 1)]
    a, b = ends
    pal = np.stack([a, b, (2*a+b)/3, (a+2*b)/3], 1).astype(np.float32)
    bits = blocks[:, 4:8].copy().view("<u4")[:, 0]
    idx = np.stack([(bits >> (2*k)) & 3 for k in range(16)], 1)
    return np.take_along_axis(pal, idx[:, :, None], 1)

def to16(v):
    return np.round(np.clip(v, 0, 1)*65535).astype(np.uint16)

def load_dds(path):
    """Own decoder for BC5 and BC3 (top mip only); None for other DDS formats."""
    d = Path(path).read_bytes()
    if d[:4] != b"DDS ":
        raise ValueError("not a DDS file")
    h, w = struct.unpack_from("<II", d, 12)
    cc, off, dx = d[84:88], 128, 0
    if cc == b"DX10":
        dx, off = struct.unpack_from("<I", d, 128)[0], 148
    bc5 = cc in (b"ATI2", b"BC5U", b"BC5S") or dx in (82, 83, 84)
    if not bc5 and not (cc == b"DXT5" or dx in (76, 77, 78)):
        return None
    bw, bh = (w+3)//4, (h+3)//4
    if len(d) < off + bw*bh*16:
        raise ValueError("DDS file is truncated")
    blk = np.frombuffer(d, np.uint8, bw*bh*16, off).reshape(-1, 16)
    out = np.zeros((bh*4, bw*4, 4), np.uint16)
    def put(channel, v):
        out[..., channel] = to16(v).reshape(bh, bw, 4, 4).swapaxes(1, 2).reshape(bh*4, bw*4)
    if bc5:
        signed = cc == b"BC5S" or dx == 84
        put(0, bc4(blk[:, :8].copy(), signed))
        put(1, bc4(blk[:, 8:].copy(), signed))
        out[..., 3] = 65535
    else:
        put(3, bc4(blk[:, :8].copy()))
        rgb = bc1_colour(blk[:, 8:].copy())
        for c in range(3):
            put(c, rgb[..., c])
    return out[:h, :w], "BC5" if bc5 else "BC3"

def load(path):
    """Returns (rgba16, format tag)."""
    ext = Path(path).suffix.lower()
    if ext == ".dds":
        result = load_dds(path)
        if result:
            return result
    if ext in (".png", ".tif", ".tiff", ".bmp", ".jpg", ".jpeg"):
        a = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_UNCHANGED)
        if a is None or a.ndim != 3 or a.shape[2] not in (3, 4) or a.dtype not in (np.uint8, np.uint16):
            raise ValueError("need an 8/16-bit RGB or RGBA image")
        a = a[..., [2, 1, 0, 3][:a.shape[2]]]  # BGR(A) -> RGB(A)
    else:  # TGA and others
        with Image.open(path) as im:
            a = np.array(im.convert("RGBA"))
    out = np.full(a.shape[:2] + (4,), 65535, np.uint16)
    out[..., :a.shape[2]] = a if a.dtype == np.uint16 else a.astype(np.uint16)*257
    return out, ext[1:].upper()

# ---------- detection and reconstruction ----------
def detect(img, tag):
    """Returns (layout, explanation)."""
    if tag == "BC5":
        return "rg", "DDS header says BC5"
    s = img[::4, ::4].astype(np.float32)/65535
    r, g, b, a = np.moveaxis(s, -1, 0)
    grey = np.abs(r-g).mean() < .03 and np.abs(b-g).mean() < .03
    if np.ptp(a) > .03 and (r.std() < .02 or grey):
        return "dxt5nm", "alpha varies and red carries no data"
    if np.ptp(a) <= .03:
        if b.std() < .01:
            return "rg", "blue is flat and alpha is unused"
        z = np.sqrt(np.clip(1-(2*r-1)**2-(2*g-1)**2, 0, 1))
        if np.abs(b-(z+1)/2).mean() < .02:
            return "rg", "WARNING: blue already looks complete"
    return "rg", "UNSURE: check the preview or choose the layout yourself"

def reconstruct(img, layout, bits=8, flip_g=False, swap=False, renorm=False, chunk=512):
    """Returns (HxWx3 RGB array, percentage of pixels with X^2+Y^2 > 1)."""
    top = 255 if bits == 8 else 65535
    out = np.empty(img.shape[:2] + (3,), np.uint8 if bits == 8 else np.uint16)
    cx = 3 if layout == "dxt5nm" else 0
    bad = 0
    for y0 in range(0, img.shape[0], chunk):
        part = img[y0:y0+chunk]
        u, v = (part[..., c].astype(np.float32)/65535 for c in ((1, cx) if swap else (cx, 1)))
        if flip_g:
            v = 1 - v
        x, y = 2*u-1, 2*v-1
        s = x*x + y*y
        over = s > 1
        # ignore rounding-sized overshoot in the statistic
        bad += np.count_nonzero(s > 1.02)
        if renorm:
            n = np.sqrt(s[over])
            u[over], v[over] = (x[over]/n+1)/2, (y[over]/n+1)/2
        z = np.sqrt(np.maximum(0, 1-s))
        for c, ch in enumerate((u, v, (z+1)/2)):
            out[y0:y0+chunk, :, c] = np.round(ch*top)
    return out, 100*bad/(img.shape[0]*img.shape[1])

def save_png(path, rgb):
    """Lossless RGB, no alpha, no gamma or colour-profile chunks."""
    ok, buf = cv2.imencode(".png", rgb[..., ::-1])
    if not ok:
        raise ValueError("PNG encoding failed")
    buf.tofile(str(path))

def default_name(path):
    p = Path(path)
    return p.with_name(p.stem + "_normal.png")

# ---------- command line ----------
def cli():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("inputs", nargs="+", help="files or wildcards")
    ap.add_argument("-o", "--output", help="output file (single input only)")
    ap.add_argument("--layout", choices=["auto", *LAYOUTS], default="auto")
    ap.add_argument("--bits", type=int, choices=[8, 16], default=8)
    ap.add_argument("--flip-green", action="store_true", help="convert DirectX <-> OpenGL")
    ap.add_argument("--swap-xy", action="store_true", help="input channels are in Y,X order")
    ap.add_argument("--renormalise", action="store_true")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    files = [f for p in args.inputs for f in (glob.glob(p) if "*" in p else [p])]
    if args.output and len(files) != 1:
        ap.error("-o needs exactly one input")
    failed = not files
    for f in files:
        try:
            out = Path(args.output) if args.output else default_name(f)
            if out.suffix.lower() != ".png" or out.resolve() == Path(f).resolve():
                raise ValueError("output must be a .png other than the input")
            if out.exists() and not args.overwrite:
                raise ValueError(f"{out} exists (use --overwrite)")
            img, tag = load(f)
            layout, why = detect(img, tag) if args.layout == "auto" else (args.layout, "manual")
            rgb, bad = reconstruct(img, layout, args.bits, args.flip_green, args.swap_xy, args.renormalise)
            save_png(out, rgb)
            print(f"{f} -> {out} | {tag}, {LAYOUTS[layout]} [{why}] | invalid {bad:.2f}%")
        except Exception as e:
            failed = True
            print(f"{f}: ERROR: {e}", file=sys.stderr)
    return int(failed)

# ---------- GUI ----------
def gui():
    import tkinter as tk
    from tkinter import ttk, filedialog, messagebox
    from PIL import ImageTk
    root = tk.Tk()
    root.title("Normal Map Rebuilder")
    state = {"img": None}
    names = ["Auto", *LAYOUTS.values()]
    layout, bits, view = tk.StringVar(value="Auto"), tk.IntVar(value=8), tk.StringVar(value="Result")
    flip, swap, renorm = tk.BooleanVar(), tk.BooleanVar(), tk.BooleanVar()
    bar = ttk.Frame(root, padding=8); bar.pack(side="left", fill="y")
    info = ttk.Label(bar, text="Open a normal map", wraplength=220)
    pic = ttk.Label(root, anchor="center"); pic.pack(side="right", expand=True, fill="both")

    def chosen():
        if layout.get() == "Auto":
            return detect(state["img"], state["tag"])
        return next(k for k, v in LAYOUTS.items() if v == layout.get()), "manual"

    def options():
        return dict(flip_g=flip.get(), swap=swap.get(), renorm=renorm.get())

    def refresh(*_):
        img = state["img"]
        if img is None:
            return
        step = math.ceil(max(img.shape[:2])/700)
        small = img[::step, ::step]
        key, why = chosen()
        rgb, bad = reconstruct(small, key, 8, **options())
        if view.get() == "Blue only":
            rgb = np.repeat(rgb[..., 2:], 3, 2)
        elif view.get() == "Input RGB":
            rgb = (small[..., :3] >> 8).astype(np.uint8)
        state["photo"] = ImageTk.PhotoImage(Image.fromarray(rgb))
        pic.config(image=state["photo"])
        info.config(text=f"{state['path'].name}\n{img.shape[1]}x{img.shape[0]}, {state['tag']}\n\n"
                    f"Layout: {LAYOUTS[key]}\n({why})\nGreen: {'flipped' if flip.get() else 'kept as is'}\n"
                    f"Invalid pixels: about {bad:.2f}%")

    def open_file():
        f = filedialog.askopenfilename(filetypes=[("Images", "*.png *.tga *.dds *.tif *.tiff *.bmp *.jpg"), ("All", "*.*")])
        if not f:
            return
        try:
            img, tag = load(f)
        except Exception as e:
            return messagebox.showerror("Cannot open", str(e))
        state.update(img=img, tag=tag, path=Path(f))
        layout.set("Auto"); swap.set(False); refresh()

    def save():
        if state["img"] is None:
            return
        d = default_name(state["path"])
        f = filedialog.asksaveasfilename(initialdir=d.parent, initialfile=d.name, defaultextension=".png", filetypes=[("PNG", "*.png")])
        if not f:
            return
        try:
            if Path(f).suffix.lower() != ".png" or Path(f).resolve() == state["path"].resolve():
                raise ValueError("Choose a .png name other than the input")
            rgb, bad = reconstruct(state["img"], chosen()[0], bits.get(), **options())
            save_png(f, rgb)
            messagebox.showinfo("Saved", f"{f}\n{bits.get()}-bit, invalid pixels {bad:.2f}%")
        except Exception as e:
            messagebox.showerror("Cannot save", str(e))

    add = lambda w: w.pack(anchor="w", fill="x", pady=3)
    add(ttk.Button(bar, text="Open...", command=open_file))
    for title, var, vals in (("Input layout", layout, names), ("Preview", view, ["Result", "Blue only", "Input RGB"])):
        add(ttk.Label(bar, text=title))
        c = ttk.Combobox(bar, textvariable=var, values=vals, state="readonly", width=26)
        c.bind("<<ComboboxSelected>>", refresh); add(c)
    for text, var in (("Flip green (DirectX / OpenGL)", flip), ("Swap X and Y", swap), ("Renormalise invalid pixels", renorm)):
        add(ttk.Checkbutton(bar, text=text, variable=var, command=refresh))
    add(ttk.Label(bar, text="Output bit depth"))
    for n in (8, 16):
        add(ttk.Radiobutton(bar, text=f"{n}-bit", variable=bits, value=n))
    add(ttk.Button(bar, text="Save PNG...", command=save))
    add(info)
    root.geometry("980x720")
    root.mainloop()

if __name__ == "__main__":
    sys.exit(cli() if len(sys.argv) > 1 else gui())
