# Beachfront for Everyone?

**Live:** https://stephenkingston.github.io/beachfront/

Could every family and single adult on Earth own an ordinary three-bedroom house in a single
row along the ocean? An interactive 3D globe of every ocean shore, graded by year-round beach weather.

**Short answer: no.** At 15 m of frontage per lot, the world's habitable coastline holds about
79 million homes. Housing 4.28 billion families and single adults would take 54 times more shore.
Only about 1 household in 54 would get a beachfront home, and 1 in 1,132 a "Paradise" one.

## What's on the page

- A WebGL globe (three.js) whose coastlines glow by weather grade, from Paradise to Frozen.
  Hover any shore for its climate and a 12-month beach-weather strip.
- Controls for who gets a house, lot width, how finely the coast is measured, and sandy beaches only.
- **The waiting list:** everyone who doesn't fit, shown as rings around the planet.
- **Stand on a lot:** a street-level 3D diorama of a beachfront row for each grade.
- A lottery, and a country-by-country table of who could house their own households on their own coast.

## Data

| Input | Source |
|---|---|
| Coastlines, land, bathymetry, countries | [Natural Earth](https://www.naturalearthdata.com/) |
| Monthly climate normals, 1970–2000 | [WorldClim 2.1](https://www.worldclim.org/data/worldclim21.html) |
| World coastline length (1,634,701 km) | [WRI, Pilot Analysis of Global Ecosystems: Coastal](https://files.wri.org/d8/s3fs-public/pdf/page_coastal.pdf) |
| Sandy share of shorelines | [Luijendijk et al. 2018](https://pmc.ncbi.nlm.nih.gov/articles/PMC5923213) |
| Population | [UN World Population Prospects 2024](https://www.un.org/development/desa/pd/world-population-prospects-2024) |
| Housing units | [UN-Habitat](https://unhabitat.org/housing-data) |

The scoring method is described at the bottom of the page. `pipeline/` has the Python scripts
that rebuild `data/` and `img/` from the raw datasets.

## Run locally

The page loads its data with `fetch`, so it needs a web server:

```sh
python3 -m http.server
# open http://localhost:8000
```
