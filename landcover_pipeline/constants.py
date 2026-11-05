"""
Shared configuration for the land-cover pipeline.

Inputs stay in the parent project `asset/` folder (HLS CSV, tiles, basin shapefile).
Outputs go to `Monitoring Toolbox/outputs/results/{year}/`.
Model hyperparameters mirror main.ipynb where noted.

The CSV and tiles are not built here. Samples are collected in
https://ee-christhianscunha.projects.earthengine.app/view/transcend-samplecollector
and the 24 predictors plus image tiles are exported by
1_First_Derivable/Titicaca-new/HLS_Seasonal_Extract_Export.js
Place HLS_Points_{year}.csv and HLS_Image_{year}_Tile_*.tif in asset/ before running.
"""

from pathlib import Path

# --- Project paths ---
# This file lives in Monitoring Toolbox/landcover_pipeline/.
TOOLBOX_ROOT = Path(__file__).resolve().parent.parent
PROJECT_ROOT = TOOLBOX_ROOT.parent  # Titicaca-new
ASSET_DIR = PROJECT_ROOT / "asset"  # HLS CSV + GeoTIFF tiles live here (root only)
RESULT_ROOT = TOOLBOX_ROOT / "outputs" / "results"  # outputs/results/2024/, ...

BASIN_SHP = ASSET_DIR / "Desaguadero_Mauri_Caplina_basin.shp"

# --- 5-class product (All Classes): features and labels ---
# Full 24-band stack order when tiles export every index used in training.
ALL_FEATURES = [
    "maxNdvi", "maxMsavi", "maxMndwi", "maxNdmi", "maxEvi", "baseNdvi", "baseMsavi", "baseEvi",
    "ampNdvi", "ampEvi", "stdNdvi", "stdEvi", "stdMsavi", "p95Ndvi", "p95Evi", "peakMonth",
    "B1", "B2", "B3", "B4", "B5", "B6", "B7", "slope",
]

CLASS_LABELS = [1, 2, 3, 4, 5]
CLASS_NAMES = ["Natural Veg", "Bare/Rocky", "Water/Snow", "Built-up", "Agriculture"]

# Display / GeoTIFF colormap for 5-class outputs
CLASS_COLORS_HEX = [
    "#90EE90",
    "#D3D3D3",
    "#1E90FF",
    "#FF0000",
    "#FF8C00",
]

CLASS_COLORMAP = {
    1: (144, 238, 144, 255),
    2: (211, 211, 211, 255),
    3: (30, 144, 255, 255),
    4: (255, 0, 0, 255),
    5: (255, 140, 0, 255),
    255: (0, 0, 0, 0),
}

# Random Forest — multiclass (matches main.ipynb default after validation curve)
N_ESTIMATORS = 250
TEST_SIZE = 0.2
RANDOM_STATE = 42

# --- Binary Cropland product: class 5 (Agriculture) vs all other classes ---
N_ESTIMATORS_CROPLAND = 250
TEST_SIZE_CROPLAND = 0.2
CROPLAND_CLASS_LABELS = [0, 1]
CROPLAND_CLASS_NAMES = ["Non-Cropland", "Cropland"]
CROPLAND_COLORMAP = {
    0: (200, 200, 200, 255),
    1: (255, 165, 0, 255),
    255: (0, 0, 0, 0),
}
CROPLAND_MAP_COLORS = ("#B0B0B0", "#FF8C00")

# --- RGB mosaic (true colour from HLS bands in each tile) ---
RGB_BANDS = ("B4", "B3", "B2")
RGB_STRETCH_PERCENTILES = (2, 98)

# Alternate 18-band tile order (when exports omit some temporal indices)
FEATURES_V18 = [
    "B1", "B2", "B3", "B4", "B5", "B6", "B7",
    "ampEvi", "ampNdvi", "baseEvi", "baseMsavi", "baseNdvi",
    "maxEvi", "maxMndwi", "maxMsavi", "maxNdmi", "maxNdvi", "slope",
]

# CSV columns that are not model features
POINT_META_COLUMNS = {
    "system:index",
    "class",
    "class_name",
    "latitude",
    "longitude",
    "poly_id",
    "year_id",
    ".geo",
}
