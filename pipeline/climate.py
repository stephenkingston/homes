"""Build a coastal 'beach weather' grid from WorldClim 2.1 (10 arc-min, 1970-2000 normals)."""
import numpy as np, tifffile, os
WC = os.path.join(os.path.dirname(__file__), 'data', 'wc')
NR, NC = 1080, 2160

def load(var):
    a = np.empty((12, NR, NC), np.float32)
    for m in range(12):
        r = tifffile.imread(f'{WC}/{var}/wc2.1_10m_{var}_{m+1:02d}.tif')
        x = r.astype(np.float32)
        if r.dtype == np.int16: x[r == -32768] = np.nan
        elif r.dtype == np.uint16: x[r == 65535] = np.nan
        else: x[x < -1e30] = np.nan
        a[m] = x
    return a

def fill(a, iters=8):
    """Grow land values outward into ocean cells (so coast points find a value)."""
    a = a.copy()
    for _ in range(iters):
        nan = np.isnan(a[0])
        if not nan.any(): break
        acc = np.zeros_like(a); cnt = np.zeros(a.shape[1:], np.float32)
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dy == dx == 0: continue
                s = np.roll(np.roll(a, dy, 1), dx, 2)
                ok = ~np.isnan(s[0])
                acc += np.where(ok, s, 0); cnt += ok
        upd = nan & (cnt > 0)
        a[:, upd] = (acc[:, upd] / cnt[upd])
    return a

def clear_sky(lat_rows):
    """FAO-56 clear-sky radiation Rso (MJ m-2 day-1) per month x latitude row."""
    J = np.array([17, 47, 75, 105, 135, 162, 198, 228, 258, 288, 318, 344], float)[:, None]
    phi = np.radians(lat_rows)[None, :]
    dr = 1 + 0.033*np.cos(2*np.pi*J/365); d = 0.409*np.sin(2*np.pi*J/365 - 1.39)
    ws = np.arccos(np.clip(-np.tan(phi)*np.tan(d), -1, 1))
    Ra = 24*60/np.pi*0.0820*dr*(ws*np.sin(phi)*np.sin(d) + np.cos(phi)*np.cos(d)*np.sin(ws))
    return 0.75*np.maximum(Ra, 0)  # (12, NR)

# --- comfort curves (monthly) -------------------------------------------------
T_X = [10, 15, 18, 21, 23.5, 29, 32, 35, 38, 42]           # mean daily high, C
T_Y = [0, .25, .55, .82, 1, 1, .85, .55, .25, .05]
H_X = [1.9, 2.4, 2.9, 3.4]; H_Y = [1, .92, .78, .68]      # vapour pressure, kPa (mugginess)
P_X = [40, 100, 200, 350, 600]; P_Y = [1, .95, .85, .7, .55]   # monthly rain, mm
S_X = [.35, .5, .65, .75]; S_Y = [.7, .8, .92, 1]        # sunshine = srad / clear-sky

def build():
    raw = {v: load(v) for v in ('tmax', 'tmin', 'prec', 'vapr', 'srad')}
    er = tifffile.imread(f'{WC}/elev/wc2.1_10m_elev.tif'); elev = er.astype(np.float32); elev[er == -32768] = np.nan
    elev[np.isnan(raw['tmax'][0])] = np.nan
    # coast homes sit at sea level: in each 3x3 block, take values from the lowest land cell,
    # then lapse-rate correct its temperatures to 0 m
    big = np.where(np.isnan(elev), 1e9, elev)
    best = big.copy(); dyb = np.zeros(elev.shape, int); dxb = np.zeros(elev.shape, int)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            s_ = np.roll(np.roll(big, dy, 0), dx, 1)
            upd = s_ < best - 50   # only switch if clearly lower
            best = np.where(upd, s_, best); dyb[upd] = dy; dxb[upd] = dx
    rr, cc = np.indices(elev.shape)
    sr = (rr - dyb) % elev.shape[0]; sc = (cc - dxb) % elev.shape[1]
    land = ~np.isnan(elev)
    for v in raw:
        a = raw[v]
        a2 = a[:, sr, sc]
        raw[v] = np.where(land[None], a2, a)
    e2 = np.where(land, np.nan_to_num(elev[sr, sc]), 0).clip(0, 1500)
    for v in ('tmax', 'tmin'):
        raw[v] = raw[v] + 0.0065 * e2[None] * 0.8
    tmax, tmin, prec, vapr, srad = (fill(raw[v]) for v in ('tmax', 'tmin', 'prec', 'vapr', 'srad'))
    lat_rows = 90 - (np.arange(NR) + .5)/6
    rso = clear_sky(lat_rows)[:, :, None]
    with np.errstate(invalid='ignore', divide='ignore'):
        sun = np.where(rso > 1, (srad/1000)/rso, 1.0)
    fT = np.interp(tmax, T_X, T_Y); fH = np.interp(vapr, H_X, H_Y)
    fP = np.interp(prec, P_X, P_Y); fS = np.interp(sun, S_X, S_Y)
    c = fT*fH*fP*fS
    tavg = (tmax + tmin)/2
    out = dict(
        score=np.nanmean(c, 0)*100,
        months=(c >= .72).sum(0).astype(np.float32),
        hiLow=np.nanmin(tmax, 0), hiHigh=np.nanmax(tmax, 0),
        loLow=np.nanmin(tmin, 0),
        rain=np.nansum(prec, 0), warm=np.nanmax(tavg, 0),
        sun=np.nanmean(np.clip(sun, 0, 1.2), 0),
        muggy=np.nanmax(vapr, 0),
    )
    valid = ~np.isnan(tmax[0])
    for k in out: out[k] = np.where(valid, out[k], np.nan).astype(np.float32)
    # also keep monthly comfort for a few uses
    out['monthly'] = np.where(valid[None], c, np.nan).astype(np.float32)
    out['tmaxm'] = tmax.astype(np.float32); out['precm'] = prec.astype(np.float32)
    return out

if __name__ == '__main__':
    o = build()
    np.savez_compressed(os.path.join(os.path.dirname(__file__), 'data', 'climate.npz'), **o)
    print('saved')
