import json, numpy as np, os, sys, time, math
import shapely
from shapely.geometry import shape, LineString
HERE = os.path.dirname(os.path.abspath(__file__)); D = os.path.join(HERE, 'data')
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, 'out')
os.makedirs(OUT, exist_ok=True)
R = 6371.0088
TARGET_KM = 1_634_701   # WRI world coastline (World Vector Shoreline, 1:250k)
TIERS = ['S', 'A', 'B', 'C', 'D', 'F']
CUT = [80, 68, 55, 35]

cl = np.load(os.path.join(D, 'climate.npz'))
score, warm, months = cl['score'], cl['warm'], cl['months']
hiLow, hiHigh, rain, monthly = cl['hiLow'], cl['hiHigh'], cl['rain'], cl['monthly']

def load_lines(p):
    gj = json.load(open(p)); out = []
    for f in gj['features']:
        g = f['geometry']
        if not g: continue
        cs = [g['coordinates']] if g['type'] == 'LineString' else g['coordinates']
        for c in cs:
            a = np.array(c, float)[:, :2]
            if len(a) >= 2: out.append(a)
    return out

def hav(a, b):
    la1, lo1, la2, lo2 = map(np.radians, (a[:, 1], a[:, 0], b[:, 1], b[:, 0]))
    h = np.sin((la2-la1)/2)**2 + np.cos(la1)*np.cos(la2)*np.sin((lo2-lo1)/2)**2
    return 2*R*np.arcsin(np.sqrt(np.clip(h, 0, 1)))

def cell_idx(lon, lat):
    r = np.clip(((90 - lat)*6).astype(int), 0, 1079); c = (((lon + 180)*6).astype(int)) % 2160
    return r, c

def tier_at(lon, lat):
    r, c = cell_idx(lon, lat)
    s = score[r, c]; w = warm[r, c]
    t = np.full(len(lon), 4, np.int8)
    t[s >= CUT[3]] = 3; t[s >= CUT[2]] = 2; t[s >= CUT[1]] = 1; t[s >= CUT[0]] = 0
    nan = np.isnan(s)
    t[(w < 10) | (nan & (np.abs(lat) > 50))] = 5
    t[nan & (np.abs(lat) <= 50)] = -1
    return t

def segs(lines):
    A = np.concatenate([l[:-1] for l in lines]); B = np.concatenate([l[1:] for l in lines])
    ok = np.abs(A[:, 0] - B[:, 0]) < 180
    A, B = A[ok], B[ok]
    return A, B, hav(A, B), (A + B)/2

t0 = time.time()
L10 = load_lines(f'{D}/ne_10m_coastline.geojson') + load_lines(f'{D}/ne_10m_minor_islands_coastline.geojson')
L50 = load_lines(f'{D}/ne_50m_coastline.geojson')
A10, B10, len10, mid10 = segs(L10); A50, B50, len50, mid50 = segs(L50)
e10, e50 = float(len10.mean()), float(len50.mean())
print('NE10 km', len10.sum(), 'NE50 km', len50.sum(), 'rulers', e10, e50)

# --- tier per 10m segment; patch unknown (remote islets beyond climate fill) by nearest-latitude fallback
tier = tier_at(mid10[:, 0], mid10[:, 1])
unk = tier < 0
print('unknown-climate km', len10[unk].sum())
r, c = cell_idx(mid10[:, 0], mid10[:, 1])
# fallback: widen search ring by ring
sc = score.copy(); wm = warm.copy()
fill_fields = {'score': score, 'warm': warm, 'months': months, 'hiLow': hiLow, 'hiHigh': hiHigh, 'rain': rain}
def ring_lookup(field, rr, cc, maxr=40):
    v = field[rr, cc].copy()
    for k in range(1, maxr+1):
        m = np.isnan(v)
        if not m.any(): break
        best = np.full(m.sum(), np.nan)
        for dy in range(-k, k+1):
            for dx in (-k, k) if abs(dy) != k else range(-k, k+1):
                yy = np.clip(rr[m]+dy, 0, 1079); xx = (cc[m]+dx) % 2160
                cand = field[yy, xx]
                best = np.where(np.isnan(best), cand, best)
        v[m] = best
    return v
vals = {k: ring_lookup(f, r, c) for k, f in fill_fields.items()}
mon = np.stack([ring_lookup(monthly[i], r, c) for i in range(12)], 1)
s = vals['score']; w = vals['warm']
tier = np.full(len(s), 4, np.int8)
tier[s >= CUT[3]] = 3; tier[s >= CUT[2]] = 2; tier[s >= CUT[1]] = 1; tier[s >= CUT[0]] = 0
tier[(w < 10) | (np.isnan(s) & (np.abs(mid10[:, 1]) > 50))] = 5
tier[np.isnan(s) & (np.abs(mid10[:, 1]) <= 50)] = 2
print('still-nan km', len10[np.isnan(s)].sum(), 'time', time.time()-t0)

# --- roughness (fractal dimension) per 5-degree tile from 50m vs 10m length
def tile(m): return (np.clip(((90 - m[:, 1])//5).astype(int), 0, 35))*72 + (((m[:, 0] + 180)//5).astype(int) % 72)
t10 = tile(mid10); t50 = tile(mid50)
T10 = np.bincount(t10, len10, 72*36); T50 = np.bincount(t50, len50, 72*36)
Dg = 1 + math.log(len10.sum()/len50.sum())/math.log(e50/e10)
with np.errstate(divide='ignore', invalid='ignore'):
    Dt = 1 + np.log(T10/T50)/math.log(e50/e10)
Dt = np.where((T50 > 0) & (T10 > 100) & np.isfinite(Dt), Dt, Dg).clip(1.02, 1.5)
Dseg = Dt[t10]
print('global D', Dg)

def total_at(eps): return float((len10*(e10/eps)**(Dseg-1)).sum())
lo, hi = 0.001, e10
for _ in range(80):
    mid = math.sqrt(lo*hi)
    if total_at(mid) > TARGET_KM: lo = mid
    else: hi = mid
eref = math.sqrt(lo*hi)
Lc = len10*(e10/eref)**(Dseg-1)
print('eref km', eref, 'calibrated total', Lc.sum())

# --- countries
gj = json.load(open(f'{D}/ne_10m_admin_0_countries.geojson'))
polys, cmeta = [], []
for f in gj['features']:
    p = f['properties']
    polys.append(shape(f['geometry']))
    cmeta.append(dict(n=p.get('NAME') or p.get('ADMIN'), a=p.get('ADM0_A3'), sov=p.get('SOV_A3'), ct=p.get('CONTINENT'),
                      reg=p.get('REGION_WB'), pop=p.get('POP_EST') or 0))
tree = shapely.STRtree(polys)
pts = shapely.points(mid10)
idx = tree.query_nearest(pts, all_matches=False)
cidx = np.full(len(mid10), -1, int); cidx[idx[0]] = idx[1]
print('countries done', time.time()-t0)

# --- per-tier summary + D bins for client-side ruler slider
bins = np.round(Dseg, 2)
tiers_out = []
for ti, tn in enumerate(TIERS):
    m = tier == ti
    ub, inv = np.unique(bins[m], return_inverse=True)
    sums = np.bincount(inv, len10[m])
    tiers_out.append(dict(t=tn, ne10=round(float(len10[m].sum())), km=round(float(Lc[m].sum())),
                          dbins=[[float(b), round(float(x), 1)] for b, x in zip(ub, sums)]))
    print(tn, round(float(Lc[m].sum())), f"{Lc[m].sum()/Lc.sum()*100:.1f}%")

# --- countries table
cout = []
used = np.unique(cidx[cidx >= 0])
remap = {int(u): i for i, u in enumerate(used)}
for u in used:
    m = cidx == u
    kt = [round(float(Lc[m & (tier == ti)].sum())) for ti in range(6)]
    nt = [round(float(len10[m & (tier == ti)].sum())) for ti in range(6)]
    md = cmeta[u]
    cout.append(dict(n=md['n'], a=md['a'], ct=md['ct'], pop=int(md['pop']), km=kt, ne=nt))

# --- 1-degree cells x tier
cell = (np.floor(90 - mid10[:, 1]).astype(int).clip(0, 179))*360 + (np.floor(mid10[:, 0] + 180).astype(int) % 360)
key = cell*8 + tier
order = np.argsort(key, kind='stable'); ks = key[order]
starts = np.r_[0, np.nonzero(np.diff(ks))[0] + 1]; ends = np.r_[starts[1:], len(ks)]
cells = []
for s0, s1 in zip(starts, ends):
    ii = order[s0:s1]; wts = Lc[ii]; W = wts.sum()
    rep = ii[np.argmax(len10[ii])]
    def wm(a): 
        a = a[ii]; ok = ~np.isnan(a)
        return float((a[ok]*wts[ok]).sum()/max(wts[ok].sum(), 1e-9)) if ok.any() else float('nan')
    mm = [wm(mon[:, k]) for k in range(12)]
    mstr = ''.join(str(int(min(9, max(0, round(x*9))))) if not math.isnan(x) else '0' for x in mm)
    cc_ = np.bincount(cidx[ii][cidx[ii] >= 0], wts[cidx[ii] >= 0]) if (cidx[ii] >= 0).any() else None
    ctry = remap.get(int(np.argmax(cc_)), -1) if cc_ is not None else -1
    def r1(x): return None if math.isnan(x) else round(x, 1)
    cells.append([round(float(mid10[rep, 1]), 3), round(float(mid10[rep, 0]), 3), int(tier[ii[0]]), round(float(W), 1),
                  r1(wm(vals['score'])), r1(wm(vals['hiLow'])), r1(wm(vals['hiHigh'])),
                  None if math.isnan(wm(vals['rain'])) else int(round(wm(vals['rain']))),
                  None if math.isnan(wm(vals['months'])) else int(round(wm(vals['months']))), mstr, ctry])
print('cells', len(cells), time.time()-t0)

# --- render geometry: simplified lines, per-vertex tier
def vertex_info(a):
    t = tier_at(a[:, 0], a[:, 1])
    if (t < 0).any():
        rr, cc = cell_idx(a[:, 0], a[:, 1])
        s_ = ring_lookup(score, rr, cc); w_ = ring_lookup(warm, rr, cc)
        tt = np.full(len(a), 4, np.int8)
        tt[s_ >= CUT[3]] = 3; tt[s_ >= CUT[2]] = 2; tt[s_ >= CUT[1]] = 1; tt[s_ >= CUT[0]] = 0
        tt[(w_ < 10) | np.isnan(s_)] = np.where(np.abs(a[(w_ < 10) | np.isnan(s_), 1]) > 50, 5, 2)
        t = np.where(t < 0, tt, t)
    return t
recs = []; nv = 0
for a in L10:
    ls = LineString(a)
    tol = 0.004
    sl = shapely.simplify(ls, tol, preserve_topology=False)
    b = np.array(sl.coords)
    if len(b) < 2: b = a[[0, -1]]
    t = vertex_info(b)
    q = np.round(b*1000).astype(int)
    d = np.vstack([q[:1], np.diff(q, axis=0)]).ravel().tolist()
    recs.append([''.join(TIERS[x] for x in t)] + d); nv += len(b)
print('render verts', nv)

meta = dict(e10=e10, e50=e50, eref=eref, Dglobal=Dg, ne10=float(len10.sum()), ne50=float(len50.sum()),
            target=TARGET_KM, total=float(Lc.sum()), cuts=CUT)
with open(f'{OUT}/coast.json', 'w') as f:
    f.write('[\n' + ',\n'.join(json.dumps(r, separators=(',', ':')) for r in recs) + '\n]\n')
with open(f'{OUT}/cells.json', 'w') as f:
    f.write('[\n' + ',\n'.join(json.dumps(r, separators=(',', ':')) for r in cells) + '\n]\n')
with open(f'{OUT}/summary.json', 'w') as f:
    json.dump(dict(meta=meta, tiers=tiers_out, countries=cout), f, separators=(',', ':'))
print('done', time.time()-t0)
