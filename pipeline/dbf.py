"""Fast vectorised reader for dBASE (.dbf) numeric/char columns."""
import numpy as np, struct
def read_dbf(path, cols):
    with open(path, 'rb') as f:
        hdr = f.read(32)
        nrec, hlen, rlen = struct.unpack('<IHH', hdr[4:12])
        fields = []; off = 1
        while True:
            d = f.read(32)
            if d[0] == 0x0D: break
            name = d[:11].split(b'\0')[0].decode(); typ = chr(d[11]); size = d[16]
            fields.append((name, typ, off, size)); off += size
    mm = np.memmap(path, dtype=np.uint8, mode='r', offset=hlen, shape=(nrec, rlen))
    out = {}
    for name, typ, o, size in fields:
        if name not in cols: continue
        raw = np.ascontiguousarray(mm[:, o:o+size]).view(f'S{size}').ravel()
        if typ in 'NF':
            s = np.char.strip(raw)
            s = np.where(s == b'', b'nan', s)
            out[name] = s.astype(np.float64)
        else:
            out[name] = np.char.strip(raw)
    return out, [f[0] for f in fields]
