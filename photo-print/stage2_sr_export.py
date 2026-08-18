import numpy as np, cv2, tifffile, os, time
from PIL import Image, ImageCms
from cv2 import dnn_superres
from scipy.ndimage import gaussian_filter

LUMA = np.array([0.2126,0.7152,0.0722],np.float32)
SRGB_ICC = ImageCms.ImageCmsProfile(ImageCms.createProfile('sRGB')).tobytes()
t0=time.time()
def tick(m): print(f'[{time.time()-t0:6.1f}s] {m}', flush=True)
def to_linear(x): return np.where(x<=0.04045,x/12.92,((x+0.055)/1.055)**2.4).astype(np.float32)
def to_srgb(x):
    x=np.clip(x,0,None)
    return np.where(x<=0.0031308,x*12.92,1.055*x**(1/2.4)-0.055).astype(np.float32)
def luma(a): return (a@LUMA).astype(np.float32)

g8 = np.asarray(Image.open('stage1_graded_A.png'))
H,W = g8.shape[:2]; S=4
sr = dnn_superres.DnnSuperResImpl_create()
sr.readModel('/workspace/saafke/edsr_tensorflow/models/EDSR_x4.pb')
sr.setModel('edsr',4)

TILE, OV = 320, 32
acc = np.zeros((H*S,W*S,3),np.float32); wacc = np.zeros((H*S,W*S,1),np.float32)
def ramp(n, lo, hi):
    w = np.ones(n,np.float32)
    if lo: w[:OV*S] = np.linspace(0,1,OV*S,dtype=np.float32)
    if hi: w[-OV*S:] = np.linspace(1,0,OV*S,dtype=np.float32)
    return w
ys = list(range(0, H-OV, TILE-OV)); xs = list(range(0, W-OV, TILE-OV))
for yi,y0 in enumerate(ys):
    y1 = min(y0+TILE, H)
    for xi,x0 in enumerate(xs):
        x1 = min(x0+TILE, W)
        out = sr.upsample(cv2.cvtColor(g8[y0:y1,x0:x1], cv2.COLOR_RGB2BGR))
        out = cv2.cvtColor(out, cv2.COLOR_BGR2RGB).astype(np.float32)
        wy = ramp(out.shape[0], y0>0, y1<H); wx = ramp(out.shape[1], x0>0, x1<W)
        wgt = (wy[:,None]*wx[None,:])[...,None]
        acc[y0*S:y1*S, x0*S:x1*S] += out*wgt
        wacc[y0*S:y1*S, x0*S:x1*S] += wgt
    tick(f'EDSR row {yi+1}/{len(ys)}')
up = acc/np.maximum(wacc,1e-6)/255.0
del acc,wacc
tick(f'EDSR done -> {up.shape[1]}x{up.shape[0]}')

# 3840x4800 -> 4800x6000 in linear light
TW,TH = 4800,6000
linup = to_linear(np.clip(up,0,1)); del up
cur = np.stack([np.asarray(Image.fromarray(linup[...,i],mode='F').resize((TW,TH),Image.LANCZOS),np.float32) for i in range(3)],-1)
del linup
up = to_srgb(np.clip(cur,0,None)); del cur
tick('resized to 4800x6000')

# light halo-clamped sharpen (EDSR output is already crisp)
yb = luma(up)
for radius, amount in ((1.6,0.28),(4.0,0.14)):
    blur = gaussian_filter(up,(radius,radius,0))
    hp = up-blur; del blur
    gy,gx = np.gradient(gaussian_filter(yb,radius))
    edge = np.clip(np.sqrt(gx*gx+gy*gy)/0.02,0,1)[...,None]; del gy,gx
    mid = gaussian_filter(up,(radius*2,radius*2,0)); lim = np.abs(hp)*1.5
    up = np.clip(up+hp*amount*edge, np.minimum(mid-lim,up), np.maximum(mid+lim,up))
    del hp,edge,mid,lim
tick('sharpened')

rng = np.random.default_rng(20260818)
n = gaussian_filter(rng.standard_normal((TH,TW)).astype(np.float32),0.6)
n *= (1.0/255.0)/max(float(n.std()),1e-6)
up += (n*np.clip(luma(up)*3.0,0.25,1.0))[...,None]; del n
up = np.clip(up,0,1)
tick('grain')

os.makedirs('out2',exist_ok=True)
tifffile.imwrite('out2/sunset_16x20_v2_300dpi.tif',(up*65535+0.5).astype(np.uint16),
                 photometric='rgb',compression='zlib',resolution=(300,300),resolutionunit='INCH',
                 extratags=[(34675,7,len(SRGB_ICC),SRGB_ICC,True)])
rng = np.random.default_rng(7)
d = rng.random(up.shape,dtype=np.float32)-rng.random(up.shape,dtype=np.float32)
j8 = np.clip(up*255+0.5+d*0.5,0,255).astype(np.uint8); del d,up
Image.fromarray(j8).save('out2/sunset_16x20_v2_300dpi.jpg',quality=97,subsampling=0,
                         optimize=True,dpi=(300,300),icc_profile=SRGB_ICC)
WRAP=450
w = np.concatenate([j8[:,WRAP-1::-1],j8,j8[:,:-WRAP-1:-1]],axis=1)
w = np.concatenate([w[WRAP-1::-1],w,w[:-WRAP-1:-1]],axis=0)
Image.fromarray(w).save('out2/sunset_16x20_v2_gallerywrap_1.5in_300dpi.jpg',quality=95,
                        subsampling=0,optimize=True,dpi=(300,300),icc_profile=SRGB_ICC)
del w
Image.fromarray(j8[::4,::4]).save('out2/preview_v2.jpg',quality=90)
Image.fromarray(j8[2700:3600,2800:3900]).save('crop_v2_palms.jpg',quality=92)
Image.fromarray(j8[5200:6000,300:1400]).save('crop_v2_boat.jpg',quality=92)
tick('exports done: ' + ', '.join(f'{f} {os.path.getsize("out2/"+f)/1e6:.1f}MB' for f in os.listdir('out2')))
