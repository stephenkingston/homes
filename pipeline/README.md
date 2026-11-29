# Data pipeline

Rebuilds `data/*.json` and `img/*` from raw public datasets. Needs Python 3.9+ with
`numpy shapely tifffile imagecodecs pillow`.

1. Put the raw inputs in `pipeline/data/`:
   - Natural Earth GeoJSON (github.com/nvkelso/natural-earth-vector, `geojson/`):
     `ne_10m_coastline`, `ne_50m_coastline`, `ne_10m_minor_islands_coastline`, `ne_10m_land`,
     `ne_10m_lakes`, `ne_10m_admin_0_countries`, and the 12 `ne_10m_bathymetry_*` layers saved as `bathy_<layer>.geojson`.
   - WorldClim 2.1 10-minute monthly `tmax tmin prec vapr srad` and `elev`, unzipped to `pipeline/data/wc/<var>/`,
     plus the 2.5-minute `elev` in `pipeline/data/wc/elev25/` (geodata.ucdavis.edu/climate/worldclim/2_1/base/).
   - HydroLAKES polygons `.dbf` in `data/hydro/lakes/`, HydroRIVERS `.shp/.shx/.dbf` in `data/hydro/rivers/` (data.hydrosheds.org).
   - `earth_lights_2048.png` from three.js `examples/textures/planets/`, saved as `data/lights/three_lights.png`.
2. `python climate.py` scores beach weather → `data/climate.npz`.
3. `python homescore.py` scores living weather → `data/home.npz`.
4. `python texture.py ../img` renders `earth.jpg` and `water.png`.
5. `python build2.py ../data ../img` grades the coast, lakes, rivers and land, and writes every JSON
   file plus `classes.png` (weather grade, mountain view and dark-sky classes) and `lights.jpg`.
6. `python rivers_render.py ../data 500 0.04` redraws a lighter river network for the globe (rivers above 500 m³/s).
