# Homes for Everyone?

**Live:** https://stephenkingston.github.io/homes/

8.3 billion people, 4.28 billion households. What kind of home could every one of them have?
An interactive 3D globe that checks nine dream homes against the planet's real geography.

| Dream home | Default verdict |
|---|---|
| Beachfront | No. About 1 household in 54 |
| Sea & summit (beach with mountains behind) | No |
| Lakefront | No |
| Riverfront | No, unless you count creeks |
| Mountain view | Yes |
| Perfect weather | Depends on how strict "perfect" is |
| Dark skies | Yes, until everyone moves in |
| A mansion on an acre | Yes |
| A house, anywhere | Yes, many times over |

Every number on the page updates live: who gets a home, lot width, estate size, how finely the coast
is measured, which weather grades count, sandy or sunset-facing beaches, lake size, creeks, mountain height and sky darkness.

## What's on the page

- **The globe** (three.js): coastlines and rivers glow by weather grade, 1.4 million lakes become a
  constellation, and land lights up for mountain views, perfect weather, dark skies or plain livable ground.
  Real city lights show on the night side. Hover anywhere for local climate and capacity.
- **Stand on a lot:** a street-level 3D scene for each dream, from beach umbrellas and lake docks to
  mansions with pools, snowy peaks over the rooftops and a Milky Way night sky.
- **The waiting list:** everyone who doesn't fit, launched into a ring system around the planet.
- **Draw your lot:** a lottery that flies you to your winning lot or tells you your place in line.
- **Every dream, side by side** and **country by country** comparisons.

## Data

| Input | Source |
|---|---|
| Coastlines, land, bathymetry, countries | [Natural Earth](https://www.naturalearthdata.com/) |
| Climate normals 1970–2000 and elevation | [WorldClim 2.1](https://www.worldclim.org/data/worldclim21.html) |
| Lakes (1.43 M) and rivers (8.5 M reaches) | [HydroLAKES](https://www.hydrosheds.org/products/hydrolakes), [HydroRIVERS](https://www.hydrosheds.org/products/hydrorivers) |
| World coastline length (1,634,701 km) | [WRI, Pilot Analysis of Global Ecosystems: Coastal](https://files.wri.org/d8/s3fs-public/pdf/page_coastal.pdf) |
| Sandy share of shorelines | [Luijendijk et al. 2018](https://pmc.ncbi.nlm.nih.gov/articles/PMC5923213) |
| Night lights | NASA city-lights map, as shipped with [three.js](https://github.com/mrdoob/three.js) |
| Population | [UN World Population Prospects 2024](https://www.un.org/development/desa/pd/world-population-prospects-2024) |
| Housing units | [UN-Habitat](https://unhabitat.org/housing-data) |

The scoring and measurement methods are described at the bottom of the page. `pipeline/` has the
Python scripts that rebuild `data/` and `img/` from the raw datasets.

## Run locally

The page loads its data with `fetch`, so it needs a web server:

```sh
python3 -m http.server
# open http://localhost:8000
```
