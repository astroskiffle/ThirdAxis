"""Makes hemisphere samples with known normals in ./samples and checks the rebuild."""
import struct, time
from pathlib import Path
import cv2, numpy as np
from PIL import Image
import normalmap as nm

n = 256
x, y = np.meshgrid(np.linspace(-1, 1, n), np.linspace(1, -1, n))
x, y = np.where(x*x+y*y < .81, x, 0), np.where(x*x+y*y < .81, y, 0)
truth = np.round((np.dstack([x, y, np.sqrt(1-x*x-y*y)])+1)*127.5).astype(np.uint8)
r, g = truth[..., 0], truth[..., 1]
zero, full = np.zeros_like(r), np.full_like(r, 255)
d = Path("samples"); d.mkdir(exist_ok=True)
Image.fromarray(np.dstack([r, g, zero])).save(d/"rg.png")
Image.fromarray(np.dstack([r, g, zero])).save(d/"rg.tga")
Image.fromarray(np.dstack([full, g, zero, r])).save(d/"dxt5nm.png")

def bc4(c):  # minimal encoder: min/max endpoints
    out = bytearray()
    for j in range(0, n, 4):
        for i in range(0, n, 4):
            t = c[j:j+4, i:i+4].ravel().astype(float)
            a, b = t.max(), t.min()
            pal = np.array([a, b] + [(a*(7-k)+b*k)/7 for k in range(1, 7)])
            idx = np.abs(t[:, None]-pal).argmin(1) if a > b else np.zeros(16, int)
            bits = sum(int(v) << (3*k) for k, v in enumerate(idx))
            out += bytes([int(a), int(b)]) + bits.to_bytes(6, "little")
    return np.frombuffer(bytes(out), np.uint8).reshape(-1, 8)

head = bytearray(128)
head[:4] = b"DDS "
struct.pack_into("<IIII", head, 4, 124, 0x1007, n, n)
struct.pack_into("<II4s", head, 76, 32, 4, b"ATI2")
(d/"bc5.dds").write_bytes(bytes(head) + np.hstack([bc4(r), bc4(g)]).tobytes())

for name, want in [("rg.png", "rg"), ("rg.tga", "rg"), ("dxt5nm.png", "dxt5nm"), ("bc5.dds", "rg")]:
    img, tag = nm.load(d/name)
    layout = nm.detect(img, tag)[0]
    for bits in (8, 16):
        out = d/f"out_{Path(name).stem}_{bits}.png"
        nm.save_png(out, nm.reconstruct(img, layout, bits)[0])
        back = cv2.imread(str(out), cv2.IMREAD_UNCHANGED)[..., ::-1]
        err = np.abs(back.astype(float)/(1 if bits == 8 else 257) - truth).max(axis=(0, 1))
        print(f"{name:11s} {bits:2d}-bit layout={layout:6s} max error R,G,B = {np.round(err, 2)}")
        assert layout == want and back.shape == (n, n, 3)
        assert (err <= ((4, 4, 12) if tag == "BC5" else (1, 1, 1))).all()

big = np.random.randint(0, 65536, (4096, 4096, 4), np.uint16)
t = time.time(); nm.reconstruct(big, "rg"); print(f"4096x4096 rebuild: {time.time()-t:.2f} s")
print("ALL PASSED")
