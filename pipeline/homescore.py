"""'Living weather' score: how pleasant a place is to live year-round (not just for the beach)."""
import numpy as np, os, tifffile
from climate import load, fill, clear_sky, WC, NR, NC, H_X, H_Y, P_X, P_Y, S_X, S_Y
HT_X = [5, 10, 15, 18, 20, 27, 30, 33, 36, 40]; HT_Y = [0, .15, .45, .75, 1, 1, .75, .42, .15, 0]   # daytime highs
LN_X = [-12, -4, 1, 6, 10, 20, 23, 26]; LN_Y = [.15, .4, .65, .88, 1, 1, .85, .7]                   # nights
def build():
    raw = {v: load(v) for v in ('tmax', 'tmin', 'prec', 'vapr', 'srad')}
    tmax, tmin, prec, vapr, srad = (fill(raw[v], iters=3) for v in raw)
    lat_rows = 90 - (np.arange(NR) + .5)/6
    rso = clear_sky(lat_rows)[:, :, None]
    with np.errstate(invalid='ignore', divide='ignore'):
        sun = np.where(rso > 1, (srad/1000)/rso, 1.0)
    c = (np.interp(tmax, HT_X, HT_Y)**.75 * np.interp(tmin, LN_X, LN_Y)**.25 *
         np.interp(vapr, H_X, H_Y) * np.interp(prec, P_X, P_Y) * np.interp(sun, S_X, S_Y))
    valid = ~np.isnan(tmax[0])
    out = dict(hscore=np.nanmean(c, 0)*100, hmonths=(c >= .72).sum(0).astype(np.float32),
               hmonthly=c.astype(np.float32), hiLow=np.nanmin(tmax, 0), hiHigh=np.nanmax(tmax, 0),
               loLow=np.nanmin(tmin, 0), rain=np.nansum(prec, 0), warm=np.nanmax((tmax+tmin)/2, 0))
    for k in out:
        out[k] = np.where(valid if out[k].ndim == 2 else valid[None], out[k], np.nan).astype(np.float32)
    return out
if __name__ == '__main__':
    o = build()
    np.savez_compressed(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data', 'home.npz'), **o)
    d = o
    P = {'Kunming': (25.04, 102.71), 'Medellin': (6.25, -75.57), 'Nairobi': (-1.29, 36.82), 'Addis Ababa': (9.03, 38.74),
         'Mexico City': (19.43, -99.13), 'Guadalajara': (20.67, -103.35), 'Bogota': (4.71, -74.07), 'Quito': (-0.18, -78.47),
         'Johannesburg': (-26.2, 28.05), 'San Diego': (32.75, -117.1), 'Los Angeles': (34.05, -118.25), 'Lisbon': (38.72, -9.14),
         'Madrid': (40.42, -3.7), 'London': (51.5, -0.12), 'Paris': (48.86, 2.35), 'Moscow': (55.75, 37.6), 'Singapore': (1.35, 103.82),
         'Phoenix': (33.45, -112.07), 'Sydney': (-33.87, 151.0), 'Perth': (-31.95, 115.86), 'Honolulu': (21.31, -157.86),
         'Cape Town': (-33.92, 18.42), 'Tenerife': (28.3, -16.5), 'Denver': (39.74, -104.99), 'Kigali': (-1.95, 30.06),
         'Harare': (-17.83, 31.05), 'Bangalore': (12.97, 77.59), 'Sao Paulo': (-23.55, -46.63), 'Buenos Aires': (-34.6, -58.38),
         'Tokyo': (35.68, 139.69), 'Delhi': (28.6, 77.2), 'Lagos': (6.5, 3.4), 'Cairo': (30.04, 31.24), 'Riyadh': (24.7, 46.7),
         'Anchorage': (61.2, -149.9), 'Yakutsk': (62.03, 129.7), 'Santiago': (-33.45, -70.66), 'Antananarivo': (-18.88, 47.5)}
    rows = []
    for n, (la, lo) in P.items():
        r = int((90-la)*6); cc = int((lo+180)*6)
        rows.append((float(d['hscore'][r, cc]), n, float(d['hiLow'][r, cc]), float(d['hiHigh'][r, cc]), float(d['loLow'][r, cc]), float(d['rain'][r, cc])))
    for s, n, a, b, l, rn in sorted(rows, reverse=True):
        print(f'{n:14s} {s:5.1f}  highs {a:5.1f}-{b:5.1f}  coldest night {l:5.1f}  rain {rn:6.0f}')
