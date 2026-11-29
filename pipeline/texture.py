import json, numpy as np, os, sys, tifffile
from PIL import Image, ImageDraw, ImageFilter
HERE = os.path.dirname(os.path.abspath(__file__)); D = os.path.join(HERE, 'data'); OUT = sys.argv[1]
W, H = 8192, 4096
def px(c): 
    a = np.asarray(c, float)[:, :2]
    return list(map(tuple, np.c_[(a[:, 0] + 180)/360*W, (90 - a[:, 1])/180*H]))
def polys(p):
    for f in json.load(open(p))['features']:
        g = f['geometry']
        if not g: continue
        for poly in ([g['coordinates']] if g['type'] == 'Polygon' else g['coordinates']):
            yield poly
# --- ocean depth index image
depth = Image.new('L', (W, H), 0); dd = ImageDraw.Draw(depth)
layers = ['L_0', 'K_200', 'J_1000', 'I_2000', 'H_3000', 'G_4000', 'F_5000', 'E_6000', 'D_7000', 'C_8000', 'B_9000', 'A_10000']
for i, l in enumerate(layers):
    for poly in polys(f'{D}/bathy_{l}.geojson'):
        dd.polygon(px(poly[0]), fill=i+1)
        for hole in poly[1:]: dd.polygon(px(hole), fill=i)
land = Image.new('L', (W, H), 0); ld = ImageDraw.Draw(land)
for poly in polys(f'{D}/ne_10m_land.geojson'):
    ld.polygon(px(poly[0]), fill=255)
    for hole in poly[1:]: ld.polygon(px(hole), fill=0)
lakes = Image.new('L', (W, H), 0); kd = ImageDraw.Draw(lakes)
for poly in polys(f'{D}/ne_10m_lakes.geojson'):
    kd.polygon(px(poly[0]), fill=255)
    for hole in poly[1:]: kd.polygon(px(hole), fill=0)
dep = np.asarray(depth).astype(np.float32)
# smooth depth steps a bit so bands read as gradients
dep = np.asarray(Image.fromarray((dep*20).astype(np.uint8)).filter(ImageFilter.GaussianBlur(6))).astype(np.float32)/20
# ocean palette: index 1 (shelf) .. 12 (trench)
stops = np.array([[0x22, 0x5c, 0x74], [0x1a, 0x4b, 0x66], [0x15, 0x3f, 0x5e], [0x10, 0x31, 0x4d], [0x0d, 0x29, 0x42],
                  [0x0b, 0x22, 0x39], [0x09, 0x1c, 0x31], [0x08, 0x18, 0x2b], [0x07, 0x15, 0x26], [0x06, 0x12, 0x22],
                  [0x05, 0x10, 0x1e], [0x05, 0x0f, 0x1c]], np.float32)
xi = np.clip(dep - 1, 0, 11)
i0 = np.floor(xi).astype(int); i1 = np.minimum(i0 + 1, 11); fr = (xi - i0)[..., None]
ocean = stops[i0]*(1 - fr) + stops[i1]*fr
# coastal glow: shallow lagoon tint fading out from land
lm = np.asarray(land.filter(ImageFilter.GaussianBlur(5))).astype(np.float32)/255
ocean = ocean + (np.array([0x3f, 0x9c, 0xa8], np.float32) - ocean)*np.clip(lm*1.4, 0, 1)[..., None]*0.32
# --- land colour from climate (upsampled 10' grid)
cl = np.load(f'{D}/climate.npz')
def up(a):
    a = np.nan_to_num(a, nan=np.nanmean(a))
    return np.asarray(Image.fromarray(a.astype(np.float32), 'F').resize((W, H), Image.BILINEAR))
rain = up(cl['rain']); warm = up(cl['warm']); hilo = up(cl['hiLow'])
er = tifffile.imread(f'{D}/wc/elev/wc2.1_10m_elev.tif').astype(np.float32); er[er < -1000] = 0
elev = up(er)
wet = np.clip((np.log1p(rain) - np.log1p(150))/(np.log1p(2200) - np.log1p(150)), 0, 1)[..., None]
desert = np.array([0xa3, 0x86, 0x5c], np.float32); savanna = np.array([0x74, 0x70, 0x46], np.float32)
forest = np.array([0x27, 0x52, 0x3b], np.float32); tundra = np.array([0x5f, 0x68, 0x63], np.float32)
ice = np.array([0x9c, 0xad, 0xb8], np.float32)
col = np.where(wet < .5, desert + (savanna - desert)*(wet/.5), savanna + (forest - savanna)*((wet - .5)/.5))
cold = np.clip((14 - warm)/8, 0, 1)[..., None]
col = col + (tundra - col)*cold
icy = np.clip((3 - warm)/4, 0, 1)[..., None]
col = col + (ice - col)*icy
# hillshade from elevation
gy, gx = np.gradient(elev)
shade = np.clip(1 + (-gx*0.9 + gy*0.9)/180, 0.55, 1.35)[..., None]
col = col*shade*0.92
lmask = (np.asarray(land).astype(np.float32)/255)[..., None]
kmask = (np.asarray(lakes).astype(np.float32)/255)[..., None]
lakec = np.array([0x1e, 0x4c, 0x63], np.float32)
col = col + (lakec - col)*kmask
img = ocean*(1 - lmask) + col*lmask
# subtle noise grain
rng = np.random.default_rng(3)
img = img + rng.normal(0, 2.2, img.shape[:2])[..., None]
im = Image.fromarray(np.clip(img, 0, 255).astype(np.uint8)).resize((4096, 2048), Image.LANCZOS)
im.save(f'{OUT}/earth.jpg', quality=86, optimize=True, progressive=True)
water = (1 - np.clip(lmask[..., 0] - kmask[..., 0]*0, 0, 1))
Image.fromarray((water*255).astype(np.uint8)).resize((2048, 1024), Image.LANCZOS).save(f'{OUT}/water.png', optimize=True)
Image.fromarray(np.clip(img, 0, 255).astype(np.uint8)).resize((1024, 512), Image.LANCZOS).save(f'{OUT}/preview.png')
print('ok')
