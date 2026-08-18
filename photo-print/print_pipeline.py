#!/usr/bin/env python3
"""960x1280 sunset JPEG -> print-ready 16x20in (4800x6000, 300dpi) canvas master.

v2: adds JPEG artifact removal (NL-means at source res) and a progressive
Lanczos upscale with edge-directed smoothing instead of hard IBP, so the
source's 8x8 block edges don't get magnified 5x into the print.
"""
import numpy as np, cv2, tifffile, os, time
from PIL import Image, ImageCms
from scipy.ndimage import gaussian_filter, uniform_filter

SRC = 'orig_unedited.jpg'
OUT = 'out'; os.makedirs(OUT, exist_ok=True)
LUMA = np.array([0.2126, 0.7152, 0.0722], np.float32)
SRGB_ICC = ImageCms.ImageCmsProfile(ImageCms.createProfile('sRGB')).tobytes()
t0 = time.time()
def tick(m): print(f'[{time.time()-t0:6.1f}s] {m}', flush=True)

def to_linear(x):
    return np.where(x <= 0.04045, x/12.92, ((x+0.055)/1.055)**2.4).astype(np.float32)
def to_srgb(x):
    x = np.clip(x, 0.0, None)
    return np.where(x <= 0.0031308, x*12.92, 1.055*x**(1/2.4)-0.055).astype(np.float32)
def luma(img): return (img @ LUMA).astype(np.float32)

# ---------- 1. load + JPEG artifact removal ----------
src8 = np.asarray(Image.open(SRC).convert('RGB'))
# NL-means kills mosquito noise and 8x8 blocking while keeping true edges;
# chroma gets a stronger pass (subsampled chroma is the worst offender here)
den8 = cv2.fastNlMeansDenoisingColored(src8, None, h=5, hColor=9,
                                       templateWindowSize=7, searchWindowSize=21)
lin = to_linear(den8.astype(np.float32) / 255.0)
H, W = lin.shape[:2]
tick(f'loaded {W}x{H}, NL-means artifact cleanup done '
     f'(mean abs delta {np.abs(den8.astype(np.int16)-src8).mean():.2f}/255)')

# ---------- 2. reconstruct clipped red ----------
clipped = src8[..., 0] >= 252
valid = (~clipped).astype(np.float32)
g = np.maximum(lin[..., 1], 1e-4)
ratio_est = gaussian_filter(lin[..., 0]/g*valid, 24.0) / np.maximum(gaussian_filter(valid, 24.0), 1e-6)
feather = gaussian_filter(clipped.astype(np.float32), 1.2)
lin[..., 0] = lin[..., 0]*(1-feather) + np.maximum(np.maximum(ratio_est, 1.0)*g, lin[..., 0])*feather
tick(f'red reconstruction: {clipped.sum()} px, new max {lin[...,0].max():.3f}')

# ---------- 3. de-band the sky ----------
y = luma(lin)
local_sd = np.sqrt(np.maximum(uniform_filter(y*y, 9) - uniform_filter(y, 9)**2, 0.0))
flat = gaussian_filter(np.clip(1.0 - local_sd/0.010, 0.0, 1.0)**2, 6.0)[..., None]
base = gaussian_filter(lin, (2.0, 2.0, 0))
detail = lin - base
base = base*(1-flat) + gaussian_filter(lin, (14.0, 14.0, 0))*flat
lin = base + detail*(1.0 - 0.55*flat)
tick(f'de-band: {float(flat.mean())*100:.1f}% flat coverage')

# ---------- 4. tone (mood of the user's edit, print-safe) ----------
cp_in  = np.array([0,  8, 24, 40, 56, 72, 88,104,120,136,152,168,184,200,216,232,248,255], np.float32)
cp_out = np.array([6, 10, 18, 30, 43, 58, 71, 84,100,116,131,145,158,168,182,198,220,236], np.float32)
lut_x = np.linspace(0, 1, 4096, dtype=np.float32)
lut_y = np.maximum.accumulate(gaussian_filter(np.interp(lut_x, cp_in/255, cp_out/255).astype(np.float32), 40.0))
y_lin = np.maximum(luma(lin), 1e-6)
y_disp = to_srgb(y_lin)
knee = 0.86
y_disp = np.where(y_disp > knee, knee + (1-knee)*np.tanh((y_disp-knee)/(1-knee)), y_disp)
lin *= (to_linear(np.interp(np.clip(y_disp, 0, 1), lut_x, lut_y).astype(np.float32)) / y_lin)[..., None]

# ---------- 5. vibrance + gamut map ----------
disp = to_srgb(lin)
yv = luma(disp)
chroma = disp - yv[..., None]
disp = yv[..., None] + chroma*(1.0 + 0.22*np.clip(1.0 - np.abs(chroma).max(2)/0.30, 0, 1))[..., None]
mx, mn = disp.max(2), disp.min(2)
pull = np.clip(np.maximum(np.maximum(mx-1, 0)/np.maximum(mx-yv, 1e-6),
                          np.maximum(-mn, 0)/np.maximum(yv-mn, 1e-6)), 0, 1)[..., None]
graded = np.clip(yv[..., None] + (disp - yv[..., None])*(1-pull), 0.0, 1.0)
tick(f'graded: p1 {np.percentile(luma(graded),1)*255:.1f} mean {graded.mean()*255:.1f}')

# ---------- 6. crop 3:4 -> 4:5 (trim empty sky) ----------
graded = graded[76:1276, :, :]
tick(f'cropped to {graded.shape[1]}x{graded.shape[0]} (4:5)')

# ---------- 7. progressive upscale to 4800x6000 ----------
# 5x in one Lanczos hop turns pixel corners into hard stair-steps.  Go up in
# stages with a light edge-directed smooth between hops, all in linear light.
TW, TH = 4800, 6000
cur = to_linear(graded)
for (w2, h2) in ((1920, 2400), (3200, 4000), (TW, TH)):
    cur = cv2.resize(cur, (w2, h2), interpolation=cv2.INTER_LANCZOS4)
    cur = np.clip(cur, 0.0, None)
    # tiny bilateral pass: rounds off resampling jaggies, keeps real edges
    cur = cv2.bilateralFilter(cur, 5, 0.04, 2.0)
tick(f'progressive upscale to {TW}x{TH} done')
up = to_srgb(cur); del cur

# ---------- 8. edge anti-alias, gentle halo-clamped sharpen, grain ----------
yb = luma(up)
# soften ONLY strong silhouette boundaries: rounds off magnified stair-steps
gy, gx = np.gradient(gaussian_filter(yb, 2.0))
em = gaussian_filter(np.clip((np.sqrt(gx*gx + gy*gy) - 0.006)/0.018, 0.0, 1.0), 2.5)[..., None]
up = up*(1 - em*0.85) + gaussian_filter(up, (2.4, 2.4, 0))*(em*0.85)
del gy, gx, em
yb = luma(up)
for radius, amount in ((2.2, 0.4), (5.5, 0.2)):
    blur = gaussian_filter(up, (radius, radius, 0))
    hp = up - blur; del blur
    gy, gx = np.gradient(gaussian_filter(yb, radius))
    edge = np.clip(np.sqrt(gx*gx + gy*gy)/0.02, 0.0, 1.0)[..., None]
    del gy, gx
    mid = gaussian_filter(up, (radius*2, radius*2, 0))
    lim = np.abs(hp)*1.5
    up = np.clip(up + hp*amount*edge, np.minimum(mid-lim, up), np.maximum(mid+lim, up))
    del hp, edge, mid, lim
tick('sharpened')

rng = np.random.default_rng(20260818)
n = gaussian_filter(rng.standard_normal((TH, TW)).astype(np.float32), 0.6)
n *= (1.2/255.0)/max(float(n.std()), 1e-6)
up += (n*np.clip(luma(up)*3.0, 0.25, 1.0))[..., None]
del n
up = np.clip(up, 0.0, 1.0)
tick('grain added')

# ---------- 9. export ----------
tifffile.imwrite(f'{OUT}/sunset_16x20_300dpi.tif', (up*65535 + 0.5).astype(np.uint16),
                 photometric='rgb', compression='zlib',
                 resolution=(300, 300), resolutionunit='INCH',
                 extratags=[(34675, 7, len(SRGB_ICC), SRGB_ICC, True)])
tick(f'TIFF {os.path.getsize(f"{OUT}/sunset_16x20_300dpi.tif")/1e6:.1f} MB')

rng = np.random.default_rng(7)
d = rng.random(up.shape, dtype=np.float32); d -= rng.random(up.shape, dtype=np.float32)
j8 = np.clip(up*255.0 + 0.5 + d*0.5, 0, 255).astype(np.uint8)
del d, up
Image.fromarray(j8).save(f'{OUT}/sunset_16x20_300dpi.jpg', quality=97, subsampling=0,
                         optimize=True, dpi=(300, 300), icc_profile=SRGB_ICC)
tick(f'JPEG {os.path.getsize(f"{OUT}/sunset_16x20_300dpi.jpg")/1e6:.1f} MB')

WRAP = 450  # 1.5in mirrored bleed -> 19x23in wrap file
w = np.concatenate([j8[:, WRAP-1::-1], j8, j8[:, :-WRAP-1:-1]], axis=1)
w = np.concatenate([w[WRAP-1::-1], w, w[:-WRAP-1:-1]], axis=0)
Image.fromarray(w).save(f'{OUT}/sunset_16x20_gallerywrap_1.5in_300dpi.jpg', quality=95,
                        subsampling=0, optimize=True, dpi=(300, 300), icc_profile=SRGB_ICC)
tick(f'wrap {w.shape[1]}x{w.shape[0]} {os.path.getsize(f"{OUT}/sunset_16x20_gallerywrap_1.5in_300dpi.jpg")/1e6:.1f} MB')
del w
Image.fromarray(j8[::4, ::4]).save(f'{OUT}/preview_1500px.jpg', quality=90, dpi=(300, 300))
tick('done')
