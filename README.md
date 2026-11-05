# TRANSCEND Monitoring Toolbox — Notebook Workflows

Python/Jupyter implementation of the workflows described in **Deliverable 4.6,
Section 3 (Toolbox Architecture and Design Principles)**, developed for the
Titicaca–Desaguadero–Poopó (TDP) living lab.

Notebooks 1–4 run against the **Google Earth Engine** Python API through `geemap`, so
the imagery stays on Google's side and only the results come down. Notebook 5 is the
exception: the Landsat evapotranspiration product is not in the Earth Engine catalogue,
so those scenes are ordered from USGS, downloaded and processed locally.

The notebooks are written to be re-used anywhere, not only in the pilot basin. Anything
that has to change when you move the workflow to another region carries a
`## >>> REGION:` comment in the code — the ROI, the season, the class codes, the curve
numbers, the cloud threshold, and so on. A `## >>> FIXED:` comment marks the opposite: a
number that comes from the product specification or from the literature and should not be
touched. Notebook 5 has sixteen of the first and four of the second.

---

## Notebooks

| # | Notebook | D4.6 section | Status |
|---|----------|--------------|--------|
| 1 | `01_gee_basics.ipynb` | §3.1 Pre-processing | Ready |
| 2 | `02_spectral_indices_timeseries.ipynb` | §3.1 (spectral–temporal metrics) | Ready |
| 3 | `03_training_samples_classification.ipynb` | §3.2 Train + §3.4 Training data | Ready |
| 4 | `04_validation_accuracy.ipynb` | §3.4 Validation, Olofsson et al. (2014) | Ready |
| 5 | `05_water_use_quantification.ipynb` | §3.5 Blue/green water | Ready |

**1 — Getting started.** Authentication, `ee.Image` vs `ee.ImageCollection`, the region
of interest three ways (`ee.Geometry.BBox`, an explicit polygon, or drawn on the map),
cloud masking with `QA_PIXEL`, Collection 2 scale factors, median composite, true and
false colour.

**2 — Indices and time series.** NDVI, EVI, MSAVI, MNDWI and NDMI; the compositing
metrics of D4.6 §3.1 from one chained reducer; per-site statistics and time series via
`reduceRegions` into a `pandas` DataFrame; interactive Plotly charts.

**3 — Samples and classification.** Imagery and compositing metrics for the study area,
then training points loaded from the Sample Collector app (local GeoJSON under `Asset/`,
or a GEE asset), class balance check, `sampleRegions` extraction, and a **70 / 30**
Random Forest twice: **Track A** server-side with `ee.Classifier.smileRandomForest`, then
the predictor stack exported as a GeoTIFF and **Track B** applied to that raster locally
with `scikit-learn` and `rasterio`. The classified map is written to
`outputs/landcover_gee.tif`, which Notebooks 4 and 5 both read.

**4 — Map validation.** Independent stratified random sample (Olofsson et al., 2014),
reference interpretation against seasonal Sentinel-2 composites, error matrix, overall /
user's / producer's accuracy with standard errors, and error-adjusted area estimates.
The classified map from Notebook 3 enters frozen — this notebook does not retrain.

**5 — Water use quantification.** Thirteen short sections, run top to bottom.

The classified map enters frozen, as it does in Notebook 4, and does two jobs: it says
which pixels are agricultural and it sets the grid everything else is put onto. Earth
Engine is then used only as a catalogue — it is asked which Landsat scenes cover the ROI
in the season below a chosen cloud cover — and the scene ids go to the USGS **ESPA**
on-demand service, which produces Collection 2 Level-3 Provisional Actual ET (SSEBop),
clipped to the ROI. The notebook submits the order, polls it, downloads the archives,
and stacks ETA / ETF / ETUN / QA\_PIXEL into one GeoTIFF per scene under
`outputs/eta/Stacked_Images/`. Only the ETA band is read afterwards; a contact sheet
prints every scene so obviously bad ones can be dropped before the maths starts.

ETa is accumulated in **four windows of the agricultural year** rather than one seasonal
total, so the result shows when water is consumed and not only how much. Within a window
each pixel takes the mean of its clear daily rates and that mean is multiplied by the
length of the window — no temporal interpolation, no gap filling. The number of clear
observations behind every pixel travels with the result as a band and is mapped next to
it, because a window carried by two scenes deserves less trust than one carried by six.

Rainfall comes from CHIRPS v3 daily on Earth Engine. Below a couple of CHIRPS cells the
ROI sits inside one 0.05° pixel and rainfall is a single number; above that the notebook
exports the raster and reprojects it onto the map grid, so the same code serves a 26 km²
test area and a whole basin. Runoff is the SCS curve number applied **day by day**, with
a curve number per land cover class, so cropland, forest and bare soil do not shed the
same water.

Effective rainfall is offered four ways — a fixed coefficient, the USDA SCS monthly
formula (FAO-56 / Smith 1992), the daily curve number, and locally calibrated custom
values per class. All four are printed side by side with their spread, and **one has to
be chosen** in the cell that follows; that choice is what the maps and the tables are
built from. Consumption is then split into green (`min(ETa, P_eff)`) and blue
(`max(ETa − P_eff, 0)`) water, per window and per class, in mm and Mm³, with the water
balance closed as `P − runoff − ETa = residual`. A negative residual is where irrigation
or stored water has to be coming from.

Outputs land in `outputs/water/`: the balance table, the CHIRPS daily series, the four
effective-rainfall methods, one multi-band GeoTIFF per window, and the scene contact
sheet. A closing section states what the numbers do not say.

---

## Setup

### 1. An Earth Engine account

Free for research, education and non-profit use, but access has to be granted and every
request billed to a Cloud project.

1. Register at <https://code.earthengine.google.com/register>
2. Check it worked at <https://code.earthengine.google.com>
3. Note the **project id** — it looks like `ee-yourname`, not your e-mail

Reference: [Earth Engine access](https://developers.google.com/earth-engine/guides/access) ·
[noncommercial tiers](https://developers.google.com/earth-engine/guides/noncommercial_tiers)

The project used throughout is **`ee-christhianscunha`**. Change `ee.Initialize(project=...)`
in each notebook if you run under your own account.

### 2. A USGS EROS account (Notebook 5 only)

The Landsat Provisional Actual ET product is not in the Earth Engine catalogue. It is
produced on request by the EROS Science Processing Architecture, which needs the same
free USGS EROS credentials as EarthExplorer:

1. Register at <https://ers.cr.usgs.gov/register>
2. Notebook 5 asks for them at run time via `getpass`, or reads `ESPA_USER` /
   `ESPA_PASS` from the environment. Do not write them into the notebook.

An order is not instant. Scenes already on cache come back in minutes; the rest are
produced on the USGS queue and can take hours. Notebook 5 writes the order id to
`outputs/eta/order_id.txt` and its polling cell can be re-run the next day — nothing is
lost by closing the notebook while an order is being processed.

Reference: [ESPA API](https://espa.cr.usgs.gov/static/docs/api-readme.html) ·
[On-Demand Interface User Guide](https://www.usgs.gov/media/files/eros-science-processing-architecture-demand-interface-user-guide) ·
[Landsat Provisional Actual ET product guide (LSDS-2349)](https://www.usgs.gov/landsat-missions/landsat-provisional-actual-evapotranspiration)

### 3. Packages

`conda` handles the geospatial dependency tree far more reliably than `pip`:

```bash
conda create -n transcend python=3.11 -y
conda activate transcend
conda install -c conda-forge geemap earthengine-api geopandas rasterio pyproj -y
pip install -r requirements.txt
```

Or entirely with pip:

```bash
pip install -U -r requirements.txt
```

---

## Regions of interest

Both are defined inline, so nothing depends on an asset being readable.

**Notebooks 1 and 2** — a ~22 × 19 km window near the south-eastern shore of
Lake Titicaca (≈ 410 km²), season 1 Oct 2024 → 1 Oct 2025:

```python
roi = ee.Geometry.Polygon(
    [[[-69.14713584987435, -16.063762103967584],
      [-69.14713584987435, -16.233926478243580],
      [-68.94388877956185, -16.233926478243580],
      [-68.94388877956185, -16.063762103967584]]],
    None, False,
)
```

**Notebooks 3, 4 and 5** — a smaller ~5.9 × 4.5 km test area (≈ 26 km², UTM 22S) where a
full train-classify-export cycle runs in a couple of minutes:

```python
roi = ee.Geometry.Polygon(
    [[[-51.08232, -20.032258],
      [-51.08232, -19.991611],
      [-51.026208, -19.991611],
      [-51.026208, -20.032258],
      [-51.08232, -20.032258]]],
    None, False,
)
```

At 30 m that is about 195 × 149 pixels, so the 27-band predictor stack exports as a ~3 MB
GeoTIFF — small enough for `geemap.ee_export_image` to fetch it straight to disk, with no
Tasks tab and no waiting. To scale up, swap in the basin asset —

```python
roi = ee.FeatureCollection("projects/ee-christhianscunha/assets/transcend/TDP_map").geometry()
```

— and switch to `ee.batch.Export.image.toDrive` with the tiled loop of D4.6 §3.3.

Notebook 5 reuses whatever ROI produced the classified map, so it does not need to match
Notebooks 1 and 2. Two things change with area rather than with region: ESPA refuses a
single order above 200 million pixels per image, so a very large ROI has to be ordered
in tiles; and the CHIRPS branch switches from a single rainfall number to a reprojected
raster on its own, at the threshold set in section 9.

### Drawing the ROI instead

Notebook 1 §2.3 covers this. Draw with the toolbar on the left of any `geemap` map, then:

| | Returns |
|---|---|
| `Map.user_roi` | the **last** shape drawn, as `ee.Geometry` |
| `Map.user_rois` | **all** shapes, as `ee.FeatureCollection` — use `.geometry()` for the union |
| `Map.draw_features` | all shapes, as a `list` of `ee.Feature` |

Drawing is for exploring. Once you settle on an area, print `roi.getInfo()["coordinates"]`
and paste it back into the configuration cell — a notebook whose ROI only exists inside a
widget cannot be re-run by anyone else.

---

## Collecting training samples

Notebook 3 expects labelled points produced by the **Sample Collector app**:

<https://ee-christhianscunha.projects.earthengine.app/view/transcend-samplecollector>

Source: `../Script2_SampleCollector_App.js`. The app lets you set the area, period and
sensor (Landsat 5/7/8/9 or Sentinel-2 SR, with the scale factors and cloud mask applied
automatically), define your own classes with names and colours, collect points or
polygons, and export.

Two export routes, and they work in different places:

| Route | Produces | Works in |
|---|---|---|
| **Create download link** | `.geojson` / `.csv` via `getDownloadURL` | anywhere, including the published App |
| **Queue export task** | GEE asset or Drive file via `Export.table.*` | Code Editor only — a published App has no Tasks tab |

Place the downloaded file at `Asset/training_samples.geojson` (a CSV copy may sit alongside
it). Notebook 3 loads that path by default via `SAMPLES`; Notebook 4 reads the same file
only for class names. A GEE asset is a one-line swap:

```python
training = ee.FeatureCollection("projects/.../training_samples")
```

## Earth Engine assets

| Purpose | Asset path |
|---------|-----------|
| TDP basin boundary (scale-up ROI) | `projects/ee-christhianscunha/assets/transcend/TDP_map` |
| Manually collected training samples | `projects/ee-christhianscunha/assets/transcend/Training_Samples_Manual` |

The original TDP-specific collection app (D4.6 §4.1.3) is
<https://ee-christhianscunha.projects.earthengine.app/view/transcend-training-samples>,
source in `../Script1_DataCollection_v5_fixed.js`. The generic replacement is the
Sample Collector described above.

Notebook 3 reads the class values, names and counts straight from whatever you collected,
so the legend and the confusion matrix follow your scheme rather than a hard-coded one.

---

## Conventions

**Season.** October → October, following the agricultural calendar (D4.6 §4.1.1).
Default: 1 Oct 2024 → 1 Oct 2025. **Label the same season you classify** — if the app
shows one year's composite and the notebook builds another's, the labels describe a
surface that has moved on, and cropland is the class that suffers most. The Oct–Oct year
is a southern-hemisphere convention; north of the equator something like Apr–Apr fits
better, and Notebook 5 splits whatever year you set into four windows that must tile it
without gap or overlap.

**Region markers.** In the code, `## >>> REGION:` flags a value that has to be revisited
when the workflow moves somewhere else — project id, ROI, dates, class codes, which
classes count as agriculture, cloud threshold, curve numbers, the CHIRPS collection, the
effective-rainfall method. `## >>> FIXED:` flags the opposite: product scale factors,
QA\_PIXEL bit positions, the SCS equations, the bands kept from an ESPA archive. Nothing
in the code is silently tuned to the pilot basin.

**Split.** 70 / 30, stratified. Notebook 3 §9 also shows the spatial-block alternative
that D4.6 §3.2 offers as a configurable option, and measures the gap between the two.

**Classes.** You define them in the app — a name and a colour each, numbered in the
order you create them, so the first is class 1. That number is written to the `class`
property and is what the classifier trains against. Notebook 3 reads the scheme back from
the samples themselves.

For reference, the published TDP pilot used (D4.6 Table 1):

| Code | Class | Colour |
|------|-------|--------|
| 1 | Natural Vegetation | `#90EE90` |
| 2 | Bare Soil / Rocky | `#D3D3D3` |
| 3 | Water / Snow | `#1E90FF` |
| 4 | Built-up / Residential | `#FF0000` |
| 5 | Agriculture (Cropland) | `#FF8C00` |

**Predictors.** D4.6 §3.1 asks for "N raster layers, where N represents the unique
combination of bands/indices and compositing metrics specified by the user". That is one
chained reducer, not a hand-written list:

```python
reducers = (ee.Reducer.mean()
            .combine(ee.Reducer.minMax(), sharedInputs=True)
            .combine(ee.Reducer.stdDev(), sharedInputs=True))

predictors = (collection.select(INDICES).reduce(reducers)
              .addBands(collection.select("SR_B.").median()))
```

Five indices × four statistics + seven median optical bands = **27 layers**, named
automatically as `NDVI_mean`, `NDVI_min`, `NDVI_max`, `NDVI_stdDev`, … Add percentiles
with another `.combine(ee.Reducer.percentile([5, 95]), sharedInputs=True)`; amplitude and
coefficient of variation are one line of arithmetic each (Notebook 2 §3).


**Sensor.** Landsat 9 Collection 2 Level-2 (`LANDSAT/LC09/C02/T1_L2`), 30 m. Cloud
masking and scale factors use the official USGS/Google `maskL8sr` function, adapted to
Python. Note Landsat 9 only became operational in early 2022 — seasons before that need
Landsat 8 (`LC08`, same bands and QA structure, so the function works unchanged) or the
HLS collection used in the published pilot. Notebook 1 §8 covers both.

**Scale factors.** Level-2 surface reflectance is `DN × 0.0000275 − 0.2` and surface
temperature `DN × 0.00341802 + 149.0`. The Level-3 ET product used in Notebook 5 does
**not** share them: ETA and ETUN are `DN × 0.001` mm and ETF is `DN × 0.0001`
(dimensionless), fill value −9999, stored as INT16. Both sets are marked `>>> FIXED` in
the code.

**Data sources.**

| What | Source | Resolution |
|---|---|---|
| Optical imagery | Landsat 9 C2 L2 via Earth Engine | 30 m |
| Actual evapotranspiration | Landsat C2 L3 Provisional ET (SSEBop) via USGS ESPA | 30 m |
| Rainfall | CHIRPS v3 daily via Earth Engine | 0.05° (≈ 5.5 km) |
| Runoff coefficients | SCS curve numbers, TR-55 tables, set per class | — |

---

## Folder layout

```
Monitoring Toolbox/
├── README.md
├── requirements.txt
├── 01_gee_basics.ipynb
├── 02_spectral_indices_timeseries.ipynb
├── 03_training_samples_classification.ipynb
├── 04_validation_accuracy.ipynb
├── 05_water_use_quantification.ipynb
├── landcover_pipeline/                   (local HLS pipeline, larger areas)
│   ├── HLS_Seasonal_Extract_Export.js    (Earth Engine: points + predictor tiles)
│   ├── landcover_year_workflow.ipynb     (one year, run the notebook top to bottom)
│   ├── run_landcover_by_year.py          (one year or a range, tile by tile)
│   ├── summarize_accuracy_by_year.py
│   ├── summarize_area_by_year.py
│   ├── build_multi_year_confusion_panel.py
│   └── build_multi_year_map_panel.py
├── Asset/
│   ├── training_samples.geojson          (from Sample Collector)
│   └── training_samples.csv
└── outputs/                              (created on first run)
    ├── results/                          (local pipeline: results/{year}/)
    ├── landcover_gee.tif                 (Notebook 3; read by 4 and 5)
    ├── eta/                              (Notebook 5)
    │   ├── order_id.txt                  the ESPA order, so a re-run resumes it
    │   └── Stacked_Images/               one *_STACKED.tif per scene
    └── water/                            (Notebook 5 results)
        ├── water_balance.csv             per window and class, mm and Mm3
        ├── effective_rainfall_methods.csv    the four methods side by side
        ├── chirps_daily.csv              the rainfall series behind it all
        ├── chirps_year_total.tif         only on the raster branch
        ├── balance_Q1_Oct_Dec.tif        P, runoff, Peff, ETa, green, blue,
        ├── balance_Q2_Jan_Mar.tif        residual, observations — one band each
        ├── balance_Q3_Apr_Jun.tif
        ├── balance_Q4_Jul_Sep.tif
        └── eta_scenes.png                the contact sheet
```

The ESPA archives and the loose bands extracted from them are deleted once a scene is
stacked, so `outputs/eta/` holds the stacks and nothing else. An order stays available on
the USGS side for about ten days; after that a re-run re-orders.

Nothing is written outside `outputs/`; the notebooks never modify the shared `asset/` or
`result/` folders of the parent project. Inputs under `Asset/` are read-only from the
notebooks' point of view.

The local HLS pipeline (`landcover_pipeline/`) is separate from Notebooks 1–5. Use it
when the area is too large to classify in one Earth Engine call — the Titicaca basin
in this project — and the work should run as separate tiles, for one year or for a
time series.

Samples are collected in the Sample Collector app and exported as an Earth Engine
asset:

<https://ee-christhianscunha.projects.earthengine.app/view/transcend-samplecollector>

Paste that asset path into `cropPoints` in `landcover_pipeline/HLS_Seasonal_Extract_Export.js`
and run it in the Code Editor. For each season (1 Oct to 1 Oct, 2015–2024 in the
script) it writes two Drive exports, using the same 24 predictors:

- `HLS_Points_{year}.csv` — predictor values at each sample point
- `HLS_Image_{year}_Tile_{n}.tif` — those predictors split into ~185 km tiles

Copy both into `Titicaca-new/asset/`, next to `Desaguadero_Mauri_Caplina_basin.shp`.
Classification then happens locally. Two ways to run it:

- **Time series, tile by tile.** From `landcover_pipeline/`:

  ```text
  python run_landcover_by_year.py --from-year 2015 --to-year 2024
  ```

  One year at a time is `python run_landcover_by_year.py --year 2024`. Each year
  trains a Random Forest on that year's CSV, classifies every tile, mosaics the
  tiles, and clips the map to the basin. Results are created under
  `outputs/results/{year}/` if that folder does not exist yet. Add `--workers 2`
  to run more than one year at once.

- **One year in the notebook.** Open `landcover_pipeline/landcover_year_workflow.ipynb`,
  set `YEAR`, and run the cells from top to bottom. Repeat with another year when
  that run finishes. This notebook writes `Titicaca-new/result/{YEAR}/`.

After a multi-year script run, the four summary scripts in the same folder build
the cross-year tables and figures (`summarize_accuracy_by_year.py`,
`summarize_area_by_year.py`, `build_multi_year_confusion_panel.py`,
`build_multi_year_map_panel.py`). They are not called by the classifier. Run each
one yourself from `landcover_pipeline/`.
