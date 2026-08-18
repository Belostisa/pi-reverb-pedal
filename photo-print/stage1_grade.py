import numpy as np, cv2
from PIL import Image
from scipy.ndimage import gaussian_filter, uniform_filter

LUMA = np.array([0.2126, 0.7152, 0.0722], np.float32)
def to_linear(x): return np.where(x<=0.04045, x/12.92, ((x+0.055)/1.055)**2.4).astype(np.float32)
def to_srgb(x):
    x=np.clip(x,0,None)
    return np.where(x<=0.0031308, x*12.92, 1.055*x**(1/2.4)-0.055).astype(np.float32)
def luma(a): return (a@LUMA).astype(np.float32)

src8 = np.asarray(Image.open('orig_unedited.jpg').convert('RGB'))
den8 = cv2.fastNlMeansDenoisingColored(src8, None, h=4, hColor=8, templateWindowSize=7, searchWindowSize=21)
lin = to_linear(den8.astype(np.float32)/255.0)
H, W = lin.shape[:2]

# clipped-red reconstruction
clipped = src8[...,0] >= 252
valid = (~clipped).astype(np.float32)
g = np.maximum(lin[...,1],1e-4)
ratio = gaussian_filter(lin[...,0]/g*valid,24.0)/np.maximum(gaussian_filter(valid,24.0),1e-6)
feather = gaussian_filter(clipped.astype(np.float32),1.2)
lin[...,0] = lin[...,0]*(1-feather) + np.maximum(np.maximum(ratio,1.0)*g, lin[...,0])*feather

# sky de-banding
y = luma(lin)
sd = np.sqrt(np.maximum(uniform_filter(y*y,9)-uniform_filter(y,9)**2,0))
flat = gaussian_filter(np.clip(1-sd/0.010,0,1)**2,6.0)[...,None]
base = gaussian_filter(lin,(2,2,0)); det = lin-base
base = base*(1-flat)+gaussian_filter(lin,(14,14,0))*flat
lin = base + det*(1-0.55*flat)

# ---- lens-flare veil removal (magenta wash over the cliff, lower right) ----
# The cliff is a silhouette: any light measured on its dark pixels IS the
# flare.  Estimate that additive veil from dark pixels in the affected zone
# and subtract it; also kill residual chroma so the rock reads neutral-dark.
ydisp = to_srgb(np.maximum(luma(lin),1e-6))
w_dark = np.clip((0.52 - ydisp)/0.22, 0.0, 1.0)
yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
zone = np.clip((xx-460)/110,0,1) * np.clip((yy-640)/110,0,1)   # lower-right, feathered
w = w_dark * zone
# veil floor: per-channel local dark level of flare-lit silhouette pixels
from scipy.ndimage import grey_erosion
ero = np.stack([grey_erosion(lin[...,i], size=31) for i in range(3)], -1)
veil = gaussian_filter(ero*w[...,None],40.0)/np.maximum(gaussian_filter(w,40.0),1e-5)[...,None]
sub = np.clip(veil,0,None)*(w*0.95)[...,None]
lin = np.maximum(lin - sub, 0.0)
# residual chroma cleanup on dark zone pixels
yl = luma(lin)[...,None]
lin = yl + (lin-yl)*(1.0 - (w*0.75)[...,None])
print('flare veil removed: zone mean subtraction', float(sub.mean()*255))

# ---- grade A: punchy & dramatic, bilateral clarity (no halos) ----
cp_in  = np.array([0,8,24,40,56,72,88,104,120,136,152,168,184,200,216,232,248,255],np.float32)
cp_out = np.array([2,5,12,22,34,50,66,82,100,118,136,152,166,180,196,212,228,242],np.float32)
lx = np.linspace(0,1,4096,dtype=np.float32)
ly = np.maximum.accumulate(gaussian_filter(np.interp(lx,cp_in/255,cp_out/255).astype(np.float32),40.0))
yl = np.maximum(luma(lin),1e-6); yd = to_srgb(yl)
knee=0.86
yd = np.where(yd>knee, knee+(1-knee)*np.tanh((yd-knee)/(1-knee)), yd)
lin *= (to_linear(np.interp(np.clip(yd,0,1),lx,ly).astype(np.float32))/yl)[...,None]
disp = to_srgb(lin)
yv = luma(disp)
bigb = cv2.bilateralFilter(yv, -1, 0.35, 25)     # edge-aware base -> no halos
mid_w = np.clip(1.0-np.abs(yv-0.45)*1.6, 0.15, 1.0)
yv2 = yv + (yv-bigb)*0.5*mid_w
disp += (yv2-yv)[...,None]; yv = yv2
disp[...,0] += 0.02*0.5*(1-np.abs(yv-0.5)*1.2)   # warmth
disp[...,2] -= 0.02*0.35*(1-np.abs(yv-0.5)*1.2)
yv = luma(disp)
ch = disp - yv[...,None]
disp = yv[...,None] + ch*(1.0+0.45*np.clip(1.0-np.abs(ch).max(2)/0.30,0,1))[...,None]
mx,mn = disp.max(2),disp.min(2)
pull = np.clip(np.maximum(np.maximum(mx-1,0)/np.maximum(mx-yv,1e-6),
                          np.maximum(-mn,0)/np.maximum(yv-mn,1e-6)),0,1)[...,None]
graded = np.clip(yv[...,None]+(disp-yv[...,None])*(1-pull),0,1)[76:1276]

# dithered 8-bit for the SR stage
rng = np.random.default_rng(11)
d = rng.random(graded.shape,dtype=np.float32)-rng.random(graded.shape,dtype=np.float32)
g8 = np.clip(graded*255+0.5+d*0.5,0,255).astype(np.uint8)
Image.fromarray(g8).save('stage1_graded_A.png')
Image.fromarray(g8).save('stage1_preview.jpg', quality=92)
print('stage1 done', g8.shape)
