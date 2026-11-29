"""Homes for Everyone: build every dataset the page needs.

Inputs (in ./data): climate.npz (beach weather), home.npz (living weather), Natural Earth GeoJSON,
WorldClim 2.5' elevation, HydroLAKES + HydroRIVERS shapefiles, a night-lights image.
"""
import json, math, os, sys, time, struct
import numpy as np, tifffile
from PIL import Image, ImageDraw, ImageFilter
import shapely
from shapely.geometry import LineString
from dbf import read_dbf

HERE = os.path.dirname(os.path.abspath(__file__)); D = os.path.join(HERE, 'data')
OUT = sys.argv[1]; IMG = sys.argv[2]
os.makedirs(OUT, exist_ok=True); os.makedirs(IMG, exist_ok=True)
R_E = 6371.0088
TARGET_KM = 1_634_701
CUT = [80, 68, 55, 35]
TIERS = 'SABCDF'
t0 = time.time()
def log(*a): print(f'[{time.time()-t0:6.1f}s]', *a, flush=True)

# ------------------------------------------------------------------ climate grids (10')
cl = dict(np.load(f'{D}/climate.npz')); hm = dict(np.load(f'{D}/home.npz'))  # materialise once: npz access re-decompresses
def fill2d(a, iters):
    a = a.copy()
    for _ in range(iters):
        nan = np.isnan(a)
        if not nan.any(): break
        acc = np.zeros_like(a); cnt = np.zeros_like(a)
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dy == dx == 0: continue
                s = np.roll(np.roll(a, dy, 0), dx, 1); ok = ~np.isnan(s)
                acc += np.where(ok, s, 0); cnt += ok
        upd = nan & (cnt > 0); a[upd] = acc[upd]/cnt[upd]
    return a
def grade(score, warm, lat):
    g = np.full(score.shape, 4, np.int8)
    g[score >= CUT[3]] = 3; g[score >= CUT[2]] = 2; g[score >= CUT[1]] = 1; g[score >= CUT[0]] = 0
    g[(warm < 10) | (np.isnan(score) & (np.abs(lat) > 50))] = 5
    g[np.isnan(score) & (np.abs(lat) <= 50)] = 2
    return g
lat10 = (90 - (np.arange(1080) + .5)/6)[:, None] * np.ones((1, 2160))
bS = fill2d(cl['score'], 40); bW = fill2d(cl['warm'], 40)
hS = fill2d(hm['hscore'], 40); hW = fill2d(hm['warm'], 40)
GB = grade(bS, bW, lat10)          # beach-weather grade
GH = grade(hS, hW, lat10)          # living-weather grade
landValid10 = ~np.isnan(hm['hscore'])
log('climate grids')

def idx10(lon, lat):
    return np.clip(((90 - lat)*6).astype(int), 0, 1079), (((lon + 180)*6).astype(int)) % 2160

# ------------------------------------------------------------------ elevation 2.5' + 25 km max filter
NR25, NC25 = 4320, 8640
er = tifffile.imread(f'{D}/wc/elev25/wc2.1_2.5m_elev.tif'); E = er.astype(np.float32); E[er == -32768] = np.nan
land25 = ~np.isnan(E)
Ef = np.where(land25, E, -1e4).astype(np.float32)
rr = 6
M = Ef.copy()
for k in range(1, rr + 1):
    M[k:] = np.maximum(M[k:], Ef[:-k]); M[:-k] = np.maximum(M[:-k], Ef[k:])
lat25 = 90 - (np.arange(NR25) + .5)*(2.5/60)
rc = np.minimum(np.ceil(25/(4.633*np.cos(np.radians(lat25)))), 150).astype(int)
M25 = M.copy()
for r in np.unique(rc):
    rows = np.where(rc == r)[0]; sub = M[rows]; out = sub.copy()
    for k in range(1, r + 1):
        np.maximum(out, np.roll(sub, k, 1), out=out); np.maximum(out, np.roll(sub, -k, 1), out=out)
    M25[rows] = out
relief = np.where(land25, M25 - Ef, np.nan)
mtn = np.zeros((NR25, NC25), np.int8)
mtn[relief >= 500] = 1; mtn[relief >= 1000] = 2; mtn[relief >= 2000] = 3
log('relief', {k: int((mtn >= k).sum()) for k in (1, 2, 3)})
def idx25(lon, lat):
    return np.clip(((90 - lat)*24).astype(int), 0, NR25 - 1), (((lon + 180)*24).astype(int)) % NC25

# ------------------------------------------------------------------ night lights -> darkness classes
lim = Image.open(f'{D}/lights/three_lights.png').convert('L')
raw_l = np.asarray(lim).astype(np.float32)
opening = np.asarray(lim.filter(ImageFilter.MinFilter(9)).filter(ImageFilter.MaxFilter(9))).astype(np.float32)
ex = np.clip(raw_l - opening, 0, 255)            # city lights only, land background removed
exI = Image.fromarray(ex.astype(np.uint8))
g1 = np.asarray(exI.filter(ImageFilter.GaussianBlur(2.5))).astype(np.float32)   # ~40 km sky glow
g2 = np.asarray(exI.filter(ImageFilter.GaussianBlur(6))).astype(np.float32)     # ~100 km
LH, LW = ex.shape
rows25, cols25 = np.indices((NR25, NC25), sparse=True)
lr = np.clip((rows25*LH)//NR25, 0, LH - 1); lc = np.clip((cols25*LW)//NC25, 0, LW - 1)
G1 = g1[lr, lc]; G2 = g2[lr, lc]; EX = ex[lr, lc]
dark = np.zeros((NR25, NC25), np.int8)
dark[(G1 <= 2.0) & (EX <= 8)] = 1
dark[(G2 <= 0.6) & (G1 <= 1.0) & (EX <= 8)] = 2
li = np.clip(ex*2.2, 0, 255)
log('dark', {k: int(((dark >= k) & land25).sum()) for k in (1, 2)})

# ------------------------------------------------------------------ countries: raster at 2.5'
gj = json.load(open(f'{D}/ne_10m_admin_0_countries.geojson'))
feats = gj['features']; CT = []
for f in feats:
    p = f['properties']
    CT.append(dict(n=p.get('NAME') or p.get('ADMIN'), a=p.get('ADM0_A3'), ct=p.get('CONTINENT'), pop=int(p.get('POP_EST') or 0)))
def polys_of(g):
    return [g['coordinates']] if g['type'] == 'Polygon' else g['coordinates']
def area_of(f):
    return sum(shapely.geometry.shape({'type': 'Polygon', 'coordinates': p}).area for p in polys_of(f['geometry']))
order = sorted(range(len(feats)), key=lambda i: -area_of(feats[i]))
cimg = Image.new('I', (NC25, NR25), -1); cd = ImageDraw.Draw(cimg)
def pix(ring): a = np.asarray(ring, float)[:, :2]; return list(map(tuple, np.c_[(a[:, 0] + 180)*24, (90 - a[:, 1])*24]))
for i in order:
    for poly in polys_of(feats[i]['geometry']):
        cd.polygon(pix(poly[0]), fill=i)
        for h in poly[1:]: cd.polygon(pix(h), fill=-1)
C25 = np.asarray(cimg, dtype=np.int32)
log('country raster')
def country_at(lon, lat, maxr=12):
    r, c = idx25(lon, lat); v = C25[r, c].copy()
    for k in range(1, maxr + 1):
        m = v < 0
        if not m.any(): break
        best = np.full(m.sum(), -1)
        for dy in range(-k, k + 1):
            for dx in ((-k, k) if abs(dy) != k else range(-k, k + 1)):
                cand = C25[np.clip(r[m] + dy, 0, NR25 - 1), (c[m] + dx) % NC25]
                best = np.where(best < 0, cand, best)
        v[m] = best
    return v

# ------------------------------------------------------------------ coastline
def load_lines(p):
    out = []
    for f in json.load(open(p))['features']:
        g = f['geometry']
        if not g: continue
        for cc in ([g['coordinates']] if g['type'] == 'LineString' else g['coordinates']):
            a = np.array(cc, float)[:, :2]
            if len(a) >= 2: out.append(a)
    return out
def hav(a, b):
    la1, lo1, la2, lo2 = map(np.radians, (a[:, 1], a[:, 0], b[:, 1], b[:, 0]))
    h = np.sin((la2 - la1)/2)**2 + np.cos(la1)*np.cos(la2)*np.sin((lo2 - lo1)/2)**2
    return 2*R_E*np.arcsin(np.sqrt(np.clip(h, 0, 1)))
L10 = load_lines(f'{D}/ne_10m_coastline.geojson') + load_lines(f'{D}/ne_10m_minor_islands_coastline.geojson')
L50 = load_lines(f'{D}/ne_50m_coastline.geojson')

# land raster for coast orientation (0.02 deg)
OW, OH = 18000, 9000
limg = Image.new('L', (OW, OH), 0); ld = ImageDraw.Draw(limg)
for f in json.load(open(f'{D}/ne_10m_land.geojson'))['features']:
    for poly in polys_of(f['geometry']):
        a = np.asarray(poly[0], float)[:, :2]
        ld.polygon(list(map(tuple, np.c_[(a[:, 0] + 180)*50, (90 - a[:, 1])*50])), fill=1)
        for h in poly[1:]:
            b = np.asarray(h, float)[:, :2]; ld.polygon(list(map(tuple, np.c_[(b[:, 0] + 180)*50, (90 - b[:, 1])*50])), fill=0)
LAND = np.asarray(limg, dtype=np.uint8)
def is_land(lon, lat):
    return LAND[np.clip(((90 - lat)*50).astype(int), 0, OH - 1), (((lon + 180)*50).astype(int)) % OW] > 0
log('land raster')

def seg_flags(a, win=3):
    """For each segment of polyline a: (summit backdrop, faces sunset)."""
    n = len(a); i = np.arange(n - 1)
    lo = np.maximum(0, i - win); hi = np.minimum(n - 1, i + 1 + win)
    mid = (a[:-1] + a[1:])/2
    cl_ = np.cos(np.radians(mid[:, 1]))
    dx = (a[hi, 0] - a[lo, 0])*cl_*111.32; dy = (a[hi, 1] - a[lo, 1])*110.57
    ln = np.hypot(dx, dy) + 1e-9; dx /= ln; dy /= ln
    nx, ny = -dy, dx                     # left normal (east, north)
    sea = np.zeros((len(mid), 2)); ok = np.zeros(len(mid), bool)
    for dist in (5.0, 12.0, 25.0):
        need = ~ok
        if not need.any(): break
        dlon = nx*dist/(111.32*cl_); dlat = ny*dist/110.57
        Lw = ~is_land(mid[:, 0] + dlon, mid[:, 1] + dlat); Rw = ~is_land(mid[:, 0] - dlon, mid[:, 1] - dlat)
        left = need & Lw & ~Rw; right = need & Rw & ~Lw
        sea[left] = np.c_[nx, ny][left]; sea[right] = -np.c_[nx, ny][right]; ok |= left | right
    bearing = (np.degrees(np.arctan2(sea[:, 0], sea[:, 1])) + 360) % 360
    sunset = ok & (bearing >= 225) & (bearing <= 315)
    r, c = idx25(mid[:, 0], mid[:, 1])
    summit = M25[r, c] >= 1000
    return summit, sunset

A10 = []; B10 = []; S10 = []; U10 = []
for a in L10:
    keep = np.abs(np.diff(a[:, 0])) < 180
    sm, su = seg_flags(a)
    A10.append(a[:-1][keep]); B10.append(a[1:][keep]); S10.append(sm[keep]); U10.append(su[keep])
A10 = np.concatenate(A10); B10 = np.concatenate(B10); SUM = np.concatenate(S10); SUN = np.concatenate(U10)
len10 = hav(A10, B10); mid10 = (A10 + B10)/2
A50 = np.concatenate([l[:-1] for l in L50]); B50 = np.concatenate([l[1:] for l in L50])
k50 = np.abs(A50[:, 0] - B50[:, 0]) < 180; len50 = hav(A50[k50], B50[k50]); mid50 = ((A50 + B50)/2)[k50]
e10, e50 = float(len10.mean()), float(len50.mean())
r, c = idx10(mid10[:, 0], mid10[:, 1]); tierC = GB[r, c]
def tile(m): return (np.clip(((90 - m[:, 1])//5).astype(int), 0, 35))*72 + (((m[:, 0] + 180)//5).astype(int) % 72)
t10 = tile(mid10); T10 = np.bincount(t10, len10, 2592); T50 = np.bincount(tile(mid50), len50, 2592)
Dg = 1 + math.log(len10.sum()/len50.sum())/math.log(e50/e10)
with np.errstate(divide='ignore', invalid='ignore'):
    Dt = 1 + np.log(T10/T50)/math.log(e50/e10)
Dt = np.where((T50 > 0) & (T10 > 100) & np.isfinite(Dt), Dt, Dg).clip(1.02, 1.5); Dseg = Dt[t10]
lo_, hi_ = 0.001, e10
for _ in range(80):
    m_ = math.sqrt(lo_*hi_)
    if float((len10*(e10/m_)**(Dseg - 1)).sum()) > TARGET_KM: lo_ = m_
    else: hi_ = m_
eref = math.sqrt(lo_*hi_); Lc = len10*(e10/eref)**(Dseg - 1)
cC = country_at(mid10[:, 0], mid10[:, 1])
log('coast', len(len10), 'segments; eref', round(eref, 4), 'summit km', round(Lc[SUM].sum()), 'sunset km', round(Lc[SUN].sum()))

NCT = len(CT)
def per_country(cidx, tier, w, mask=None):
    m = (cidx >= 0) if mask is None else (mask & (cidx >= 0))
    return np.bincount(cidx[m]*6 + tier[m], w[m], NCT*6).reshape(NCT, 6)
coastVar = {'all': None, 'sunset': SUN, 'summit': SUM, 'both': SUM & SUN}
coastNE = {k: per_country(cC, tierC, len10, v) for k, v in coastVar.items()}
coastKM = {k: per_country(cC, tierC, Lc, v) for k, v in coastVar.items()}

# coast hover/lottery cells (1 deg x tier)
def cell_records(mid, tier, weights, extra_cols, cidx, climate='beach'):
    cell = (np.floor(90 - mid[:, 1]).astype(int).clip(0, 179))*360 + (np.floor(mid[:, 0] + 180).astype(int) % 360)
    key = cell*8 + tier; order_ = np.argsort(key, kind='stable'); ks = key[order_]
    st = np.r_[0, np.nonzero(np.diff(ks))[0] + 1]; en = np.r_[st[1:], len(ks)]
    recs = []
    for s0, s1 in zip(st, en):
        ii = order_[s0:s1]; w = weights[ii]
        rep = ii[np.argmax(w)]
        cc_ = cidx[ii]; okc = cc_ >= 0
        ctry = int(np.argmax(np.bincount(cc_[okc], w[okc]))) if okc.any() else -1
        recs.append([round(float(mid[rep, 1]), 3), round(float(mid[rep, 0]), 3), int(tier[ii[0]])] +
                    [round(float(col[ii].sum()), 1) for col in extra_cols] + [ctry])
    return recs
coastCells = cell_records(mid10, tierC, Lc, [Lc, np.where(SUN, Lc, 0), np.where(SUM, Lc, 0), np.where(SUN & SUM, Lc, 0)], cC)
bF = {k: fill2d(cl[k], 14) for k in ('hiLow', 'hiHigh', 'rain', 'months')}
bM = [fill2d(cl['monthly'][m], 14) for m in range(12)]
for rec in coastCells:
    rr_, cc_ = idx10(np.array([rec[1]]), np.array([rec[0]])); rr_, cc_ = int(rr_[0]), int(cc_[0])
    def g(a):
        v = float(a[rr_, cc_]); return None if math.isnan(v) else v
    mo = [g(m) for m in bM]
    bs = float(bS[rr_, cc_])
    rec += [None if math.isnan(bs) else round(bs),
            None if g(bF['hiLow']) is None else round(g(bF['hiLow']), 1), None if g(bF['hiHigh']) is None else round(g(bF['hiHigh']), 1),
            None if g(bF['rain']) is None else int(round(g(bF['rain']))), None if g(bF['months']) is None else int(g(bF['months'])),
            ''.join(str(int(min(9, max(0, round(x*9))))) if x is not None else '0' for x in mo)]
log('coast cells', len(coastCells))

# coast render lines: simplified, per-vertex tier + flag
recs = []; nv = 0
for a in L10:
    b = np.array(shapely.simplify(LineString(a), 0.004, preserve_topology=False).coords)
    if len(b) < 2: b = a[[0, -1]]
    rr_, cc_ = idx10(b[:, 0], b[:, 1]); t = GB[rr_, cc_]
    if len(b) >= 2:
        sm, su = seg_flags(b, win=2); fl = (sm.astype(int) | (su.astype(int) << 1)).tolist() + [0]
    else: fl = [0]*len(b)
    q = np.round(b*1000).astype(int); d = np.vstack([q[:1], np.diff(q, axis=0)]).ravel().tolist()
    recs.append([''.join(TIERS[x] for x in t), ''.join(str(x) for x in fl)] + d); nv += len(b)
with open(f'{OUT}/coast.json', 'w') as f:
    f.write('[\n' + ',\n'.join(json.dumps(r_, separators=(',', ':')) for r_ in recs) + '\n]\n')
log('coast render verts', nv)

# ------------------------------------------------------------------ lakes (HydroLAKES)
Lk, _ = read_dbf(f'{D}/hydro/lakes/HydroLAKES_polys_v10.dbf', {'Shore_len', 'Lake_area', 'Pour_long', 'Pour_lat'})
lkx, lky, lks, lka = Lk['Pour_long'], Lk['Pour_lat'], Lk['Shore_len'], Lk['Lake_area']
r, c = idx10(lkx, lky); lkT = GH[r, c]; lkC = country_at(lkx, lky)
lakeKM = {'all': per_country(lkC, lkT, lks), 'big': per_country(lkC, lkT, lks, lka >= 10)}
log('lakes', len(lks), round(lks.sum()), 'big', round(lks[lka >= 10].sum()))

# ------------------------------------------------------------------ rivers (HydroRIVERS), two banks each
Rv, _ = read_dbf(f'{D}/hydro/rivers/HydroRIVERS_v10.dbf', {'LENGTH_KM', 'DIS_AV_CMS'})
rlen, rq = Rv['LENGTH_KM'], Rv['DIS_AV_CMS']
shx = np.fromfile(f'{D}/hydro/rivers/HydroRIVERS_v10.shx', dtype=np.uint8)[100:].reshape(-1, 8)
offs = (shx[:, 0:4].copy().view('>i4').ravel().astype(np.int64))*2
shp = np.memmap(f'{D}/hydro/rivers/HydroRIVERS_v10.shp', dtype=np.uint8, mode='r')
bb_idx = (offs + 12)[:, None] + np.arange(32)[None, :]
bbox = np.asarray(shp[bb_idx.ravel()]).reshape(-1, 32).view('<f8')   # xmin ymin xmax ymax
rx = (bbox[:, 0] + bbox[:, 2])/2; ry = (bbox[:, 1] + bbox[:, 3])/2
r, c = idx10(rx, ry); rvT = GH[r, c]; rvC = country_at(rx, ry)
big = rq >= 10
riverKM = {'river': per_country(rvC, rvT, rlen*2, big), 'creek': per_country(rvC, rvT, rlen*2)}
log('rivers', len(rlen), 'river banks km', round((rlen[big]*2).sum()), 'all banks', round((rlen*2).sum()))

# river render lines: big rivers only, simplified
sel = np.where(rq >= 120)[0]
rrecs = []; nvr = 0
for i in sel:
    o = int(offs[i]) + 8
    nparts, npts = struct.unpack('<ii', bytes(shp[o + 36:o + 44]))
    p0 = o + 44 + 4*nparts
    pts = np.frombuffer(bytes(shp[p0:p0 + 16*npts]), dtype='<f8').reshape(-1, 2)
    b = np.array(shapely.simplify(LineString(pts), 0.02, preserve_topology=False).coords) if len(pts) > 2 else pts
    rr_, cc_ = idx10(b[:, 0], b[:, 1]); t = GH[rr_, cc_]
    q = np.round(b*1000).astype(int); d = np.vstack([q[:1], np.diff(q, axis=0)]).ravel().tolist()
    w = 3 if rq[i] >= 5000 else 2 if rq[i] >= 1000 else 1
    rrecs.append([''.join(TIERS[x] for x in t), w] + d); nvr += len(b)
with open(f'{OUT}/rivers.json', 'w') as f:
    f.write('[\n' + ',\n'.join(json.dumps(r_, separators=(',', ':')) for r_ in rrecs) + '\n]\n')
log('river render reaches', len(sel), 'verts', nvr)

# inland-water cells (1 deg x tier): lake all, lake big, river, creek
allx = np.r_[lkx, rx]; ally = np.r_[lky, ry]; allT = np.r_[lkT, rvT]; allC = np.r_[lkC, rvC]
cols = [np.r_[lks, np.zeros_like(rlen)], np.r_[np.where(lka >= 10, lks, 0), np.zeros_like(rlen)],
        np.r_[np.zeros_like(lks), np.where(big, rlen*2, 0)], np.r_[np.zeros_like(lks), rlen*2]]
waterCells = cell_records(np.c_[allx, ally], allT, cols[0] + cols[2] + cols[3]*0.05, cols, allC)
log('water cells', len(waterCells))

# lake render points (0.5 deg x tier)
cell = (np.floor((90 - lky)*2).astype(int).clip(0, 359))*720 + (np.floor((lkx + 180)*2).astype(int) % 720)
key = cell*8 + lkT; o_ = np.argsort(key, kind='stable'); ks = key[o_]
st = np.r_[0, np.nonzero(np.diff(ks))[0] + 1]; en = np.r_[st[1:], len(ks)]
lpts = []
for s0, s1 in zip(st, en):
    ii = o_[s0:s1]; w = lks[ii]; W = w.sum()
    lpts.append([round(float((lky[ii]*w).sum()/W), 2), round(float((lkx[ii]*w).sum()/W), 2), int(lkT[ii[0]]),
                 round(float(W), 1), round(float(w[lka[ii] >= 10].sum()), 1)])
with open(f'{OUT}/lakes.json', 'w') as f:
    f.write('[\n' + ',\n'.join(json.dumps(r_, separators=(',', ':')) for r_ in lpts) + '\n]\n')
log('lake points', len(lpts))

# ------------------------------------------------------------------ area stats (2.5' land cells)
cellA = (R_E*np.radians(2.5/60))**2*np.cos(np.radians(lat25))[:, None]*np.ones((1, NC25), np.float32)
G25 = GH[np.arange(NR25)[:, None]//4, np.arange(NC25)[None, :]//4]
okA = land25 & (C25 >= 0)
ci = C25[okA]; gi = G25[okA].astype(np.int64); ar = cellA[okA]
def area_stats(mask):
    m = mask[okA]
    return np.bincount(ci[m]*6 + gi[m], ar[m], NCT*6).reshape(NCT, 6)
areaKM2 = {'land': area_stats(np.ones_like(land25)), 'm500': area_stats(mtn >= 1), 'm1000': area_stats(mtn >= 2),
           'm2000': area_stats(mtn >= 3), 'd1': area_stats(dark >= 1), 'd2': area_stats(dark >= 2)}
log('area stats', {k: round(float(v.sum())) for k, v in areaKM2.items()})

# land cells (1 deg): climate summary + per-tier variant areas
cell1 = (np.arange(NR25)[:, None]//24)*360 + (np.arange(NC25)[None, :]//24)
CK = cell1[okA]
agg = {}
for k, v in [('land', np.ones_like(land25)), ('m500', mtn >= 1), ('m1000', mtn >= 2), ('m2000', mtn >= 3), ('d1', dark >= 1), ('d2', dark >= 2)]:
    m = v[okA]; agg[k] = np.bincount(CK[m]*6 + gi[m], ar[m], 64800*6).reshape(64800, 6)
ctry_cell = np.full(64800, -1)
cc_area = {}
order_c = np.argsort(CK*1000 + ci)
# dominant country per 1-deg cell
pairs = CK.astype(np.int64)*1000 + ci
u, inv = np.unique(pairs, return_inverse=True); s = np.bincount(inv, ar)
pc = u//1000; pco = u % 1000
best = {}
for p_, c_, a_ in zip(pc, pco, s):
    if a_ > best.get(p_, (0, -1))[0]: best[p_] = (a_, c_)
for p_, (a_, c_) in best.items(): ctry_cell[p_] = c_
landCells = []; landTiers = []
M1 = M25.reshape(180, 24, 360, 24).max(axis=(1, 3)).ravel()
for cidx_ in np.nonzero(agg['land'].sum(1) > 1)[0]:
    la = 89.5 - cidx_//360; lo = -179.5 + cidx_ % 360
    r10 = int((90 - la)*6); c10 = int((lo + 180)*6)
    win = (slice(max(0, r10 - 3), r10 + 3), slice(max(0, c10 - 3), c10 + 3))
    def mean(a):
        v = a[win]; v = v[~np.isnan(v)]; return float(v.mean()) if len(v) else float('nan')
    hs = mean(hm['hscore']);
    if math.isnan(hs): continue
    mo = [mean(hm['hmonthly'][k]) for k in range(12)]
    mstr = ''.join(str(int(min(9, max(0, round(x*9))))) if not math.isnan(x) else '0' for x in mo)
    ri = len(landCells)
    landCells.append([la, lo, round(hs), round(mean(hm['hiLow'])), round(mean(hm['hiHigh'])), round(mean(hm['loLow'])),
                      int(round(mean(hm['rain']))), mstr, int(ctry_cell[cidx_]), int(M1[cidx_])])
    for t in range(6):
        row = [round(float(agg[k][cidx_, t])) for k in ('land', 'm500', 'm1000', 'm2000', 'd1', 'd2')]
        if row[0] > 0: landTiers.append([ri, t] + row)
with open(f'{OUT}/land.json', 'w') as f:
    f.write('{"cells":[\n' + ',\n'.join(json.dumps(r_, separators=(',', ':')) for r_ in landCells) + '\n],"tiers":[\n' +
            ',\n'.join(json.dumps(r_, separators=(',', ':')) for r_ in landTiers) + '\n]}\n')
log('land cells', len(landCells), len(landTiers))

# ------------------------------------------------------------------ class texture for the globe (R grade, G mountain, B dark)
Rch = np.where(land25, G25.astype(np.int32)*40, 255).astype(np.uint8)
Gch = (mtn.astype(np.int32)*80).clip(0, 255).astype(np.uint8)
Bch = (dark.astype(np.int32)*120).clip(0, 255).astype(np.uint8)
Image.fromarray(np.dstack([Rch, Gch, Bch])).resize((4096, 2048), Image.NEAREST).save(f'{IMG}/classes.png', optimize=True)
Image.fromarray(li.astype(np.uint8)).save(f'{IMG}/lights.jpg', quality=88)
log('textures')

# ------------------------------------------------------------------ summary
def rnd(a): return [round(float(x)) for x in a]
countries = []
for i, m in enumerate(CT):
    row = dict(n=m['n'], a=m['a'], ct=m['ct'], pop=m['pop'],
               ne=rnd(coastNE['all'][i]), km=rnd(coastKM['all'][i]),
               sun=rnd(coastKM['sunset'][i]), sum=rnd(coastKM['summit'][i]), both=rnd(coastKM['both'][i]),
               lake=rnd(lakeKM['all'][i]), lakeBig=rnd(lakeKM['big'][i]), river=rnd(riverKM['river'][i]), creek=rnd(riverKM['creek'][i]),
               **{k: rnd(v[i]) for k, v in areaKM2.items()})
    countries.append(row)
meta = dict(e10=e10, e50=e50, eref=eref, Dglobal=Dg, ne10=float(len10.sum()), target=TARGET_KM, total=float(Lc.sum()),
            popAll=int(sum(m['pop'] for m in CT)), cuts=CUT,
            lakesN=int(len(lks)), lakeShore=float(lks.sum()), riversN=int(len(rlen)), riverKm=float(rlen.sum()),
            riverBigKm=float(rlen[big].sum()))
json.dump(dict(meta=meta, countries=countries), open(f'{OUT}/summary.json', 'w'), separators=(',', ':'))
with open(f'{OUT}/cells.json', 'w') as f:
    f.write('{"coast":[\n' + ',\n'.join(json.dumps(r_, separators=(',', ':')) for r_ in coastCells) + '\n],"water":[\n' +
            ',\n'.join(json.dumps(r_, separators=(',', ':')) for r_ in waterCells) + '\n]}\n')
# tier totals for a quick look
for k, v in list(coastKM.items()) + list(lakeKM.items()) + list(riverKM.items()) + list(areaKM2.items()):
    print(f'{k:7s}', ' '.join(f'{TIERS[t]}:{v[:, t].sum():>12,.0f}' for t in range(6)))
log('done')
