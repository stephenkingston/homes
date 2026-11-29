"""Re-render only the drawn river network (big rivers, simplified). Stats are unaffected."""
import json, struct, sys, numpy as np, shapely
from shapely.geometry import LineString
from dbf import read_dbf
D = 'data'; OUT = sys.argv[1]; QMIN = float(sys.argv[2]); TOL = float(sys.argv[3])
TIERS = 'SABCDF'; CUT = [80, 68, 55, 35]
hm = dict(np.load(f'{D}/home.npz'))
def fill2d(a, iters):
    a = a.copy()
    for _ in range(iters):
        nan = np.isnan(a)
        if not nan.any(): break
        acc = np.zeros_like(a); cnt = np.zeros_like(a)
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dy == dx == 0: continue
                sh = np.roll(np.roll(a, dy, 0), dx, 1); ok = ~np.isnan(sh)
                acc += np.where(ok, sh, 0); cnt += ok
        upd = nan & (cnt > 0); a[upd] = acc[upd]/cnt[upd]
    return a
lat10 = (90 - (np.arange(1080) + .5)/6)[:, None] * np.ones((1, 2160))
hS = fill2d(hm['hscore'], 40); hW = fill2d(hm['warm'], 40)
GH = np.full(hS.shape, 4, np.int8)
GH[hS >= CUT[3]] = 3; GH[hS >= CUT[2]] = 2; GH[hS >= CUT[1]] = 1; GH[hS >= CUT[0]] = 0
GH[(hW < 10) | (np.isnan(hS) & (np.abs(lat10) > 50))] = 5; GH[np.isnan(hS) & (np.abs(lat10) <= 50)] = 2
def idx10(lon, lat): return np.clip(((90 - lat)*6).astype(int), 0, 1079), (((lon + 180)*6).astype(int)) % 2160
Rv, _ = read_dbf(f'{D}/hydro/rivers/HydroRIVERS_v10.dbf', {'DIS_AV_CMS'}); rq = Rv['DIS_AV_CMS']
shx = np.fromfile(f'{D}/hydro/rivers/HydroRIVERS_v10.shx', dtype=np.uint8)[100:].reshape(-1, 8)
offs = (shx[:, 0:4].copy().view('>i4').ravel().astype(np.int64))*2
shp = np.memmap(f'{D}/hydro/rivers/HydroRIVERS_v10.shp', dtype=np.uint8, mode='r')
recs = []; nv = 0
for i in np.where(rq >= QMIN)[0]:
    o = int(offs[i]) + 8
    nparts, npts = struct.unpack('<ii', bytes(shp[o + 36:o + 44])); p0 = o + 44 + 4*nparts
    pts = np.frombuffer(bytes(shp[p0:p0 + 16*npts]), dtype='<f8').reshape(-1, 2)
    b = np.array(shapely.simplify(LineString(pts), TOL, preserve_topology=False).coords) if len(pts) > 2 else pts
    r, c = idx10(b[:, 0], b[:, 1]); t = GH[r, c]
    q = np.round(b*100).astype(int); d = np.vstack([q[:1], np.diff(q, axis=0)]).ravel().tolist()
    recs.append([''.join(TIERS[x] for x in t), 3 if rq[i] >= 5000 else 2 if rq[i] >= 1000 else 1] + d); nv += len(b)
with open(f'{OUT}/rivers.json', 'w') as f:
    f.write('[\n' + ',\n'.join(json.dumps(r_, separators=(',', ':')) for r_ in recs) + '\n]\n')
print('reaches', len(recs), 'verts', nv)
