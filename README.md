# TRANSCEND Monitoring Toolbox — Notebook Workflows

Python/Jupyter implementation of the workflows described in **Deliverable 4.6,
Section 3 (Toolbox Architecture and Design Principles)**, developed for the
Titicaca–Desaguadero–Poopó (TDP) living lab.

Everything runs against the **Google Earth Engine** Python API through `geemap`, so no
satellite data is downloaded locally.

---

## Notebooks

| # | Notebook | D4.6 section | Status |
|---|----------|--------------|--------|
| 1 | `01_gee_basics.ipynb` | §3.1 Pre-processing | Ready |
| 2 | `02_spectral_indices_timeseries.ipynb` | §3.1 (spectral–temporal metrics) | Ready |
| 3 | `03_training_samples_classification.ipynb` | §3.2 Train + §3.4 Training data | Ready |
| 4 | `04_validation_accuracy.ipynb` | §3.4 Validation, Olofsson et al. (2014) | Ready |
| 5 | `05_water_use_quantification.ipynb` | §3.5 Blue/green water | Outline only |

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
`outputs/landcover_gee.tif` for Notebook 4.

**4 — Map validation.** Independent stratified random sample (Olofsson et al., 2014),
reference interpretation against seasonal Sentinel-2 composites, error matrix, overall /
user's / producer's accuracy with standard errors, and error-adjusted area estimates.
The classified map from Notebook 3 enters frozen — this notebook does not retrain.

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

### 2. Packages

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

**Notebook 3** — a smaller ~5.9 × 4.5 km test area (≈ 26 km², UTM 22S) where a full
train-classify-export cycle runs in a couple of minutes:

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
surface that has moved on, and cropland is the class that suffers most.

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

> The published TDP results (D4.6 §4.1.4) use a specific 24-variable set with different
> names — `maxNdvi`, `baseNdvi`, `peakMonth`, `slope` and so on — which is what
> `landcover_pipeline/constants.py` expects. Those are pilot choices layered on the
> generic §3.1 framework used here. Notebook 2 §6 notes what to add to reproduce them.

**Sensor.** Landsat 9 Collection 2 Level-2 (`LANDSAT/LC09/C02/T1_L2`), 30 m. Cloud
masking and scale factors use the official USGS/Google `maskL8sr` function, adapted to
Python. Note Landsat 9 only became operational in early 2022 — seasons before that need
Landsat 8 (`LC08`, same bands and QA structure, so the function works unchanged) or the
HLS collection used in the published pilot. Notebook 1 §8 covers both.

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
├── 05_water_use_quantification.ipynb     (outline)
├── Asset/
│   ├── training_samples.geojson          (from Sample Collector)
│   └── training_samples.csv
└── outputs/                              (created on first run)
```

Nothing is written outside `outputs/`; the notebooks never modify the shared `asset/` or
`result/` folders of the parent project. Inputs under `Asset/` are read-only from the
notebooks' point of view.
