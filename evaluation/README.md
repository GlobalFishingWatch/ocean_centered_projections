# Choosing an ocean-centered projection

This folder compares the current Elastic-X projection with eight tuned
versions of it, so that we can pick one. For each version there is a score, a
map with distortion circles, and histograms of the errors. You can also draw
your own H3 data (for example fishing hours) in every version.

All the tuned versions are experiments. None has been tested in the plotting
notebook or the animation scripts, and the code that made them needs review
before any of them is used in production.

## What is being scored

Two things we want from the map, and one thing we give up to get them:

| Score | What it measures |
| --- | --- |
| Ocean area | How unevenly ocean area is scaled across the map |
| Coast length | How unevenly coastline length is scaled along the world's coasts |
| Ocean shape | How much shapes in the ocean are squashed or stretched |

Each score is an RMS error where 0 is perfect and 0.10 is roughly a 10%
typical error. "Within ±10%" is the share of ocean area (or coastline length)
drawn within 10% of its fair size. Area and coast length can always be
improved by accepting more shape distortion, so the shape score is the price.

## Scores

| Version | What changed | Ocean area | Coast length | Ocean shape | Ocean within ±10% | Coast within ±10% |
| --- | --- | --- | --- | --- | --- | --- |
| [Elastic-X](#elastic-x) | current projection | 0.314 | 0.183 | 0.121 | 18% | 30% |
| [Tuned](#tuned) | shape weight 4.5 | 0.223 | 0.140 | 0.120 | 40% | 70% |
| [Equal](#equal) | shape weight 2 | 0.161 | 0.120 | 0.180 | 48% | 78% |
| [Tuned-strong](#tuned-strong) | shape weight 1 | 0.112 | 0.107 | 0.233 | 61% | 82% |
| [Land cuts](#land-cuts) | tuned + 4 cuts through land | 0.220 | 0.138 | 0.118 | 41% | 71% |
| [Looser land](#looser-land) | tuned + land ten times freer to distort | 0.216 | 0.138 | 0.117 | 42% | 73% |
| [Finer mesh](#finer-mesh) | tuned + 1.5° mesh instead of 3° | 0.222 | 0.129 | 0.117 | 40% | 75% |
| [Worst-spot penalty](#worst-spot-penalty) | tuned + extra penalty on the largest errors | 0.156 | 0.105 | 0.207 | 38% | 74% |
| [Combined](#combined) | 3 land cuts + looser land + finer mesh + penalty | 0.153 | 0.092 | 0.198 | 40% | 79% |
| [Equal Earth](#equal-earth) | reference | 0.000 | 0.330 | 0.674 | 100% | 32% |
| [Web Mercator](#web-mercator) | reference, cut at 85.05° | 0.705 | 0.579 | 0.000 | 9% | 14% |
| [Spilhaus](#spilhaus) | reference | 0.604 | 0.386 | 0.000 | 11% | 15% |

What the table shows:

- Tuning alone (no change to the cuts) takes ocean area error from 0.314 to
  0.223 at no cost in shape.
- Going further is a trade. Tuned, Equal and Tuned-strong are the same method
  with shape counted less and less; area and coast improve and shape gets worse.
- Land cuts, looser land and a finer mesh each help only a little.
- The worst-spot penalty narrows the extremes but does not put more of the
  ocean within ±10%.

## Maps and histograms

How to read them:

- **Circles.** Every circle is 400 km across on the globe. Its colour is the
  area it is drawn at compared with its fair size (blue too small, red too
  large) and its shape shows the squashing. Circles with a dark outline are in
  the ocean; faint ones are on land.
- **Coastline.** Coloured by drawn length compared with fair length (purple
  too short, green too long).
- **Histograms.** Left: share of ocean area by how large it is drawn. Right:
  share of coastline by how long it is drawn. A perfect map is a single spike
  at 1.

### Elastic-X

![circles](maps/elastic-X_circles.png)
![histograms](maps/elastic-X_histogram.png)

### Tuned

![circles](maps/elastic-X-tuned_circles.png)
![histograms](maps/elastic-X-tuned_histogram.png)

### Equal

![circles](maps/elastic-X-equal_circles.png)
![histograms](maps/elastic-X-equal_histogram.png)

### Tuned-strong

![circles](maps/elastic-X-tuned-strong_circles.png)
![histograms](maps/elastic-X-tuned-strong_histogram.png)

### Land cuts

Cuts through Arabia, India, Indochina and East Antarctica, each stopping short
of the coast.

![circles](maps/elastic-X-cuts_circles.png)
![histograms](maps/elastic-X-cuts_histogram.png)

### Looser land

![circles](maps/elastic-X-freeland_circles.png)
![histograms](maps/elastic-X-freeland_histogram.png)

### Finer mesh

![circles](maps/elastic-X-fine_circles.png)
![histograms](maps/elastic-X-fine_histogram.png)

### Worst-spot penalty

![circles](maps/elastic-X-tail_circles.png)
![histograms](maps/elastic-X-tail_histogram.png)

### Combined

The Antarctic cut is left out here: with it, part of Antarctica was drawn over
the ocean near Australia.

![circles](maps/elastic-X-combined_circles.png)
![histograms](maps/elastic-X-combined_histogram.png)

### Equal Earth

![circles](maps/eqearth_circles.png)
![histograms](maps/eqearth_histogram.png)

### Web Mercator

![circles](maps/merc_circles.png)
![histograms](maps/merc_histogram.png)

### Spilhaus

![circles](maps/spilhaus_circles.png)
![histograms](maps/spilhaus_histogram.png)

## Draw your own H3 data in each version

    python evaluation/h3_map.py DATA OUTPUT_DIR

`DATA` is a parquet or csv file with one row per H3 cell: a column `h3` (cell
id as a hex string, all cells at one resolution) and a column `fishing_hours`.
This writes one PNG per Elastic-X version to `OUTPUT_DIR`. Useful options:

    # only some projections (h5 paths or PROJ strings)
    python evaluation/h3_map.py DATA OUT projection/elastic-X-equal.h5 "+proj=eqearth"

    # other column names, colour range and label
    python evaluation/h3_map.py DATA OUT --value-column hours --vmin 0.1 --vmax 1000 --label "hours per km$^2$"

    # larger pixels, if the map looks speckled where the projection inflates it
    python evaluation/h3_map.py DATA OUT --pixel-km 8

Each pixel shows the mean value per km² of the cells whose centres land in it.
Cells are not drawn as hexagons; at this scale they are smaller than a pixel.
Thirteen million cells take about half a minute to load and a few seconds per
map.

The data are not in this repository. The maps made so far used 2025 fishing
hours at H3 resolution 7; ask the author of this branch for the file.

## Known problems

- **Not tested downstream.** None of the new h5 files has been run through
  `notebooks/elastic` or `animation`. The versions with land cuts store each
  cut as an extra section in the h5 file, which that code may not expect.
- **Small folds on land.** Finer mesh and Combined each fold a handful of
  points on land (9 and 5 of about a million checked), none in the ocean.
  Equal has not had this check.
- **The land cuts are mine, not elastik's.** They test four cuts added to the
  existing mesh, not a rerun of [elastik](https://github.com/jkunimune/elastik)
  with different cuts.
- **Mercator is scored between ±85.05° only.** Everything else is scored over
  the whole globe.

## How the scores are defined: `metrics.py`

    python evaluation/metrics.py

The nominal map scale is the one that makes ocean area correct on average, and
coast length is judged against that same scale.

- `ocean_area_rms`: RMS over the ocean, weighted by true area, of
  `ln(area scale / nominal)`.
- `coast_length_rms`: RMS along the coast, weighted by true length, of
  `ln(along-coast length scale / nominal)`.
- `ocean_shape_rms`: RMS over the ocean of `ln(max stretch / min stretch)`.

Scales come from the local Jacobian of the projection, so cuts do not produce
infinite lengths. The ocean mask and the coastline are Natural Earth 1:50m
(Caspian excluded), on a 0.25° grid, with the coast chopped into pieces of at
most 10 km.

## How each version was made: `optimize.py` and `variants.py`

The tuner starts from an existing mesh and moves its nodes to lower the area
and coast scores. It does not rerun elastik: cuts, sections and grid stay as
they are. `--w-shape` sets how much ocean shape distortion is tolerated.
`variants.py` edits a mesh without changing the projection: `slits` adds land
cuts and `refine` halves the mesh spacing.

    X=projection/elastic-X

    # tuned, equal, tuned-strong
    python evaluation/optimize.py $X.h5 $X-tuned.h5 --w-shape 4.5
    python evaluation/optimize.py $X.h5 $X-equal.h5 --w-shape 2 --max-iter 10000
    python evaluation/optimize.py $X.h5 $X-tuned-strong.h5 --w-shape 1

    # land cuts
    python evaluation/variants.py slits $X.h5 slits.h5
    python evaluation/optimize.py slits.h5 $X-cuts.h5 --w-shape 4.5

    # looser land
    python evaluation/optimize.py $X.h5 $X-freeland.h5 --w-shape 4.5 --w-land 0.005 --land-shape-fraction 0.05 --max-iter 10000

    # finer mesh
    python evaluation/variants.py refine $X.h5 fine.h5
    python evaluation/optimize.py fine.h5 $X-fine.h5 --w-shape 4.5 --max-iter 10000

    # worst-spot penalty
    python evaluation/optimize.py $X.h5 $X-tail.h5 --w-shape 4.5 --w-tail 10

    # combined: tune on the 3° mesh, refine, tune again
    python evaluation/variants.py slits $X.h5 slits3.h5 3
    python evaluation/optimize.py slits3.h5 stage1.h5 --w-shape 4.5 --w-land 0.005 --land-shape-fraction 0.05 --w-tail 10 --max-iter 10000
    python evaluation/variants.py refine stage1.h5 stage1-fine.h5
    python evaluation/optimize.py stage1-fine.h5 $X-combined.h5 --w-shape 4.5 --w-land 0.005 --land-shape-fraction 0.05 --w-tail 10 --max-iter 10000

"Equal" is so named because the tuner's shape term is about half the squared
shape score, so a shape weight of 2 counts the three reported scores equally.

The figures are made with:

    python evaluation/tissot_plot.py OUTPUT.png PROJECTION [PROJECTION ...]
    python evaluation/histogram_plot.py OUTPUT.png PROJECTION [PROJECTION ...]

Requirements: numpy, scipy, h5py, matplotlib, cartopy, pyshp, rasterio,
shapely, pyproj; and h3 and pandas (with pyarrow for parquet) for `h3_map.py`.
pyseas is optional and supplies the fishing colour map.
