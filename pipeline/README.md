# Data pipeline

Rebuilds `data/*.json` and `img/*` from raw public datasets. Needs Python 3.9+ with
`numpy shapely tifffile imagecodecs pillow`.

1. Put the raw inputs in `pipeline/data/`:
   - Natural Earth GeoJSON (github.com/nvkelso/natural-earth-vector, `geojson/`):
     `ne_10m_coastline`, `ne_50m_coastline`, `ne_10m_minor_islands_coastline`,
     `ne_10m_land`, `ne_10m_lakes`, `ne_10m_admin_0_countries`, and the 12
     `ne_10m_bathymetry_*` layers saved as `bathy_<layer>.geojson`.
   - WorldClim 2.1 10-minute monthly `tmax tmin prec vapr srad` and `elev`, unzipped to
     `pipeline/data/wc/<var>/` (geodata.ucdavis.edu/climate/worldclim/2_1/base/).
2. `python climate.py` scores beach weather and writes `data/climate.npz`.
3. `python build.py ../data` grades the coastline and writes `coast.json`, `cells.json`, `summary.json`.
4. `python texture.py ../img` renders `earth.jpg` and `water.png`.

`summary.json` also carries `meta.popAll` (the world population total from Natural Earth),
which was added after `build.py` ran.
