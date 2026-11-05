"""
Per-year land-cover pipeline (Random Forest), aligned with main.ipynb core steps.

Execution order inside run_year()
-------------------------------
1. Resolve inputs (io_paths.resolve_year_assets) → CSV + tiles + feature names
2. Train RF — 5 classes → point metrics (CSV, TXT, confusion matrices, feature importance)
3. Train RF — Cropland binary (class 5 vs rest) → same metric outputs with Cropland tag
4. If tiles present and not skip_tiles:
   a. Classify all tiles → mosaic → clip to basin → All_Classes_{year}_basin.tif
   b. Same for Cropland model → Cropland_{year}_basin.tif + Cropland_Map_{year}.png
   c. RGB mosaic (B4,B3,B2) clipped → RGB_{year}_basin_8bit.tif
   d. Side-by-side PNG: Comparison_RGB_vs_AllClasses_{year}.png
   e. Side-by-side PNG: Comparison_RGB_vs_Cropland_{year}.png

Intermediate per-tile GeoTIFFs are written only to a temp directory and deleted.

Inputs are prepared outside this package. Collect samples in
https://ee-christhianscunha.projects.earthengine.app/view/transcend-samplecollector
export them as an Earth Engine asset, then run
1_First_Derivable/Titicaca-new/HLS_Seasonal_Extract_Export.js
to write HLS_Points_{year}.csv and HLS_Image_{year}_Tile_*.tif into asset/.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
import seaborn as sns
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.patches import Patch
from rasterio.enums import Resampling
from rasterio.merge import merge
from rasterio.mask import mask as rio_mask
from rasterio.io import MemoryFile
from rasterio.plot import plotting_extent
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)
from sklearn.model_selection import GroupShuffleSplit

from .constants import (
    ASSET_DIR,
    BASIN_SHP,
    CLASS_COLORMAP,
    CLASS_COLORS_HEX,
    CLASS_LABELS,
    CLASS_NAMES,
    CROPLAND_CLASS_LABELS,
    CROPLAND_CLASS_NAMES,
    CROPLAND_COLORMAP,
    CROPLAND_MAP_COLORS,
    N_ESTIMATORS,
    N_ESTIMATORS_CROPLAND,
    RANDOM_STATE,
    RESULT_ROOT,
    RGB_BANDS,
    RGB_STRETCH_PERCENTILES,
    TEST_SIZE,
    TEST_SIZE_CROPLAND,
)
from .io_paths import resolve_year_assets, year_output_dir


# ---------------------------------------------------------------------------
# Step A — Training data split (spatial blocks, same idea as main.ipynb)
# ---------------------------------------------------------------------------


def _spatial_split(
    df: pd.DataFrame, X: pd.DataFrame, y: pd.Series, test_size: float = TEST_SIZE
):
    block_id = (
        df["latitude"].round(1).astype(str) + "_" + df["longitude"].round(1).astype(str)
    )
    groups = block_id
    gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=RANDOM_STATE)
    train_idx, test_idx = next(gss.split(X, y, groups=groups))
    return (
        X.iloc[train_idx],
        X.iloc[test_idx],
        y.iloc[train_idx],
        y.iloc[test_idx],
    )


# ---------------------------------------------------------------------------
# Step B — Random Forest training (multiclass or Cropland binary)
# ---------------------------------------------------------------------------


def train_random_forest(
    points_csv: Path,
    feature_names: list[str],
    rf_n_jobs: int = -1,
    *,
    n_estimators: int = N_ESTIMATORS,
    test_size: float = TEST_SIZE,
    binary_cropland: bool = False,
) -> tuple[RandomForestClassifier, pd.Series, np.ndarray]:
    df = pd.read_csv(points_csv)
    X = df[feature_names]
    if binary_cropland:
        y = (df["class"].astype(int) == 5).astype(int)
    else:
        y = df["class"].astype(int)
    X_train, X_test, y_train, y_test = _spatial_split(df, X, y, test_size=test_size)

    model = RandomForestClassifier(
        n_estimators=n_estimators,
        class_weight="balanced",
        random_state=RANDOM_STATE,
        n_jobs=rf_n_jobs,
    )
    model.fit(X_train, y_train)
    return model, y_test, model.predict(X_test)


# ---------------------------------------------------------------------------
# Step C — Hold-out metrics exported to outputs/results/{year}/ (names include product + year)
# ---------------------------------------------------------------------------


def save_point_metrics(
    year: int,
    out_dir: Path,
    y_test: pd.Series,
    y_pred: np.ndarray,
    model: RandomForestClassifier,
    feature_names: list[str],
    *,
    class_labels: list[int] = CLASS_LABELS,
    class_names: list[str] = CLASS_NAMES,
    product_tag: str = "AllClasses",
) -> float:
    oa = accuracy_score(y_test, y_pred)
    report_text = classification_report(
        y_test,
        y_pred,
        labels=class_labels,
        target_names=class_names,
    )
    summary_path = (
        out_dir / f"Overall_Accuracy_and_Classification_Report_{product_tag}_{year}.txt"
    )
    with open(summary_path, "w", encoding="utf-8") as f:
        f.write(f"Year: {year}\n")
        f.write(f"Overall Accuracy: {oa:.4%}\n\n")
        f.write("Classification Report:\n")
        f.write(report_text)

    report_dict = classification_report(
        y_test,
        y_pred,
        labels=class_labels,
        target_names=class_names,
        output_dict=True,
    )
    rows = []
    for name in class_names:
        stats = report_dict[name]
        rows.append(
            {
                "year": year,
                "class": name,
                "precision": stats["precision"],
                "recall": stats["recall"],
                "f1-score": stats["f1-score"],
                "support": stats["support"],
            }
        )
    for key in ("macro avg", "weighted avg"):
        if key in report_dict:
            stats = report_dict[key]
            rows.append(
                {
                    "year": year,
                    "class": key,
                    "precision": stats.get("precision", np.nan),
                    "recall": stats.get("recall", np.nan),
                    "f1-score": stats.get("f1-score", np.nan),
                    "support": stats.get("support", np.nan),
                }
            )
    if "accuracy" in report_dict:
        rows.append(
            {
                "year": year,
                "class": "accuracy",
                "precision": np.nan,
                "recall": np.nan,
                "f1-score": report_dict["accuracy"],
                "support": np.nan,
            }
        )
    pd.DataFrame(rows).to_csv(
        out_dir
        / f"Classification_Metrics_precision_recall_f1_support_{product_tag}_{year}.csv",
        index=False,
    )

    oa_df = pd.DataFrame([{"year": year, "overall_accuracy": oa}])
    oa_df.to_csv(out_dir / f"Overall_Accuracy_{product_tag}_{year}.csv", index=False)

    cm = confusion_matrix(y_test, y_pred, labels=class_labels)
    plt.figure(figsize=(8, 6))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
    )
    plt.title(f"Confusion Matrix (counts) — {product_tag} — {year}")
    plt.ylabel("Actual Class")
    plt.xlabel("Predicted Class")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.savefig(out_dir / f"Confusion_Matrix_Counts_{product_tag}_{year}.png", dpi=300)
    plt.close()

    cm_norm = confusion_matrix(y_test, y_pred, labels=class_labels, normalize="true")
    plt.figure(figsize=(8, 6))
    sns.heatmap(
        cm_norm,
        annot=True,
        fmt=".2f",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
    )
    plt.title(f"Confusion Matrix (normalized) — {product_tag} — {year}")
    plt.ylabel("Actual Class")
    plt.xlabel("Predicted Class")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.savefig(out_dir / f"Confusion_Matrix_Normalized_{product_tag}_{year}.png", dpi=300)
    plt.close()

    importances = pd.Series(model.feature_importances_, index=feature_names).sort_values(
        ascending=False
    )
    figsize = (10, 6) if len(class_names) > 2 else (6, 4)
    plt.figure(figsize=figsize)
    sns.barplot(
        x=importances,
        y=importances.index,
        hue=importances.index,
        palette="viridis",
        legend=False,
    )
    plt.title(f"Random Forest Feature Importance — {product_tag} — {year}")
    plt.xlabel("Importance Score")
    plt.tight_layout()
    plt.savefig(out_dir / f"Feature_Importance_{product_tag}_{year}.png", dpi=300)
    plt.close()

    return oa


# ---------------------------------------------------------------------------
# Step D — Raster classification (tiles → mosaic → basin clip)
# Per-tile outputs stay in temp; only basin_clipped_tif is kept under outputs/results/{year}/
# ---------------------------------------------------------------------------


def classify_tiles(
    model: RandomForestClassifier,
    tile_paths: list[Path],
    feature_names: list[str],
    out_dir: Path,
    *,
    classified_subdir: str = "classified_tiles",
    file_prefix: str = "Classified_",
    colormap: dict[int, tuple[int, int, int, int]] | None = None,
) -> list[Path]:
    colormap = colormap or CLASS_COLORMAP
    classified_dir = out_dir / classified_subdir
    classified_dir.mkdir(parents=True, exist_ok=True)
    outputs: list[Path] = []

    for tile_path in tile_paths:
        tile_name = tile_path.name
        output_path = classified_dir / f"{file_prefix}{tile_name}"
        print(f"  Classifying tile: {tile_name}")

        with rasterio.open(tile_path) as src:
            meta = src.meta.copy()
            meta.update({"count": 1, "dtype": "uint8", "nodata": 255, "compress": "lzw"})

            with rasterio.open(output_path, "w", **meta) as dst:
                for _ji, window in src.block_windows(1):
                    img = src.read(window=window)
                    n_bands, height, width = img.shape
                    if not np.any(img):
                        continue

                    nodata_mask = (img[0, :, :] == 0) | np.isnan(img[0, :, :])
                    img_flat = img.reshape(n_bands, -1).T
                    img_flat = np.nan_to_num(img_flat)
                    df_flat = pd.DataFrame(img_flat, columns=feature_names)
                    predictions_flat = model.predict(df_flat)
                    predictions_img = predictions_flat.reshape(height, width)
                    predictions_img[nodata_mask] = 255
                    dst.write(predictions_img.astype(rasterio.uint8), 1, window=window)

                dst.write_colormap(1, colormap)

        outputs.append(output_path)
    return outputs


def classify_merge_clip_basin(
    model: RandomForestClassifier,
    tile_paths: list[Path],
    feature_names: list[str],
    basin_tif: Path,
    *,
    colormap: dict[int, tuple[int, int, int, int]] | None = None,
    file_prefix: str = "Classified_",
) -> Path:
    """Classify tiles in a temp folder, mosaic, write only the basin-clipped GeoTIFF."""
    colormap = colormap or CLASS_COLORMAP
    with tempfile.TemporaryDirectory(prefix="hls_classify_") as tmp:
        work = Path(tmp)
        classified = classify_tiles(
            model,
            tile_paths,
            feature_names,
            work,
            classified_subdir="tiles",
            file_prefix=file_prefix,
            colormap=colormap,
        )
        merged = work / "merged.tif"
        merge_classified_tiles(classified, merged, colormap)
        return clip_to_basin(merged, basin_tif, colormap)


def merge_classified_tiles(
    classified_tiles: list[Path],
    merged_tif: Path,
    colormap: dict[int, tuple[int, int, int, int]] | None = None,
) -> Path:
    colormap = colormap or CLASS_COLORMAP
    src_files = [rasterio.open(str(t)) for t in classified_tiles]
    mosaic, out_trans = merge(src_files, nodata=255)
    meta = src_files[0].meta.copy()
    meta.update(
        {
            "height": mosaic.shape[1],
            "width": mosaic.shape[2],
            "transform": out_trans,
            "count": 1,
            "dtype": "uint8",
            "nodata": 255,
            "compress": "lzw",
        }
    )
    with rasterio.open(merged_tif, "w", **meta) as dst:
        dst.write(mosaic[0], 1)
        dst.write_colormap(1, colormap)
    for s in src_files:
        s.close()
    return merged_tif


def clip_to_basin(
    merged_tif: Path,
    clipped_tif: Path,
    colormap: dict[int, tuple[int, int, int, int]] | None = None,
) -> Path:
    colormap = colormap or CLASS_COLORMAP
    if not BASIN_SHP.is_file():
        raise FileNotFoundError(f"Basin shapefile not found: {BASIN_SHP}")

    with rasterio.open(merged_tif) as src:
        basin_r = gpd.read_file(BASIN_SHP).to_crs(src.crs)
        shapes = [geom for geom in basin_r.geometry]
        clipped, clip_trans = rio_mask(src, shapes, crop=True, nodata=255, filled=True)
        clip_meta = src.meta.copy()
        clip_meta.update(
            {
                "height": clipped.shape[1],
                "width": clipped.shape[2],
                "transform": clip_trans,
                "nodata": 255,
                "compress": "lzw",
            }
        )

    with rasterio.open(clipped_tif, "w", **clip_meta) as dst:
        dst.write(clipped[0], 1)
        dst.write_colormap(1, colormap)
    return clipped_tif


# ---------------------------------------------------------------------------
# Step E — PNG map products (optional visualisation; TIFs are the primary outputs)
# ---------------------------------------------------------------------------

# Full basin rasters are ~20k×17k; matplotlib OOMs if we imshow at native resolution.
PLOT_MAX_DIM = 4000


def _plot_out_shape(height: int, width: int, max_dim: int = PLOT_MAX_DIM) -> tuple[int, int]:
    longest = max(height, width)
    if longest <= max_dim:
        return height, width
    scale = max_dim / longest
    return max(1, int(round(height * scale))), max(1, int(round(width * scale)))


def _read_band_for_plot(src: rasterio.DatasetReader, index: int = 1) -> np.ndarray:
    out_h, out_w = _plot_out_shape(src.height, src.width)
    return src.read(index, out_shape=(out_h, out_w), resampling=Resampling.nearest)


def _read_rgb_for_plot(src: rasterio.DatasetReader) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    out_h, out_w = _plot_out_shape(src.height, src.width)
    rgb = src.read([1, 2, 3], out_shape=(3, out_h, out_w), resampling=Resampling.bilinear)
    return rgb[0], rgb[1], rgb[2]


def save_cropland_map(year: int, out_dir: Path, clipped_tif: Path) -> Path:
    output_png = out_dir / f"Cropland_Map_{year}.png"
    noncrop_color, crop_color = CROPLAND_MAP_COLORS

    with rasterio.open(clipped_tif) as src:
        band = _read_band_for_plot(src, 1)
        extent = plotting_extent(src)
        basin = gpd.read_file(BASIN_SHP).to_crs(src.crs)

    arr = band.astype(float)
    arr = np.where(arr == 255, np.nan, arr)

    cmap = ListedColormap([noncrop_color, crop_color])
    norm = BoundaryNorm([-0.5, 0.5, 1.5], cmap.N)

    fig, ax = plt.subplots(figsize=(11, 12))
    ax.imshow(arr, extent=extent, origin="upper", cmap=cmap, norm=norm, interpolation="nearest")
    basin.boundary.plot(ax=ax, edgecolor="red", linewidth=1.8)

    ax.set_xlim(extent[0], extent[1])
    ax.set_ylim(extent[2], extent[3])
    ax.grid(True, linestyle="--", linewidth=0.6, color="#999", alpha=0.5)
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.tick_params(labelsize=10)

    legend_items = [
        Patch(facecolor=crop_color, edgecolor="black", label="Cropland"),
        Patch(facecolor=noncrop_color, edgecolor="black", label="Non-Cropland"),
        Patch(facecolor="none", edgecolor="red", linewidth=1.8, label="Basin boundary"),
    ]
    ax.legend(
        handles=legend_items,
        loc="lower left",
        fontsize=11,
        frameon=True,
        facecolor="white",
        framealpha=0.9,
        title="Legend",
    )
    ax.set_title(
        f"Cropland Classification {year} — Desaguadero–Mauri–Caplina Basin",
        fontsize=14,
        fontweight="bold",
    )

    plt.tight_layout()
    plt.savefig(output_png, dpi=300, bbox_inches="tight")
    plt.close()
    return output_png


def build_rgb_mosaic(year: int, tile_paths: list[Path], feature_names: list[str], out_dir: Path) -> Path:
    """Merge RGB bands in memory, clip to basin, save 8-bit RGB GeoTIFF only."""
    rgb_indexes = [feature_names.index(b) + 1 for b in RGB_BANDS]
    p_low, p_high = RGB_STRETCH_PERCENTILES
    rgb_8bit_tif = out_dir / f"RGB_{year}_basin_8bit.tif"

    if not BASIN_SHP.is_file():
        raise FileNotFoundError(f"Basin shapefile not found: {BASIN_SHP}")

    src_files = [rasterio.open(str(t)) for t in tile_paths]
    mosaic, out_trans = merge(src_files, indexes=rgb_indexes, nodata=0)
    meta = src_files[0].meta.copy()
    for s in src_files:
        s.close()

    meta.update(
        {
            "height": mosaic.shape[1],
            "width": mosaic.shape[2],
            "transform": out_trans,
            "count": 3,
            "nodata": 0,
            "compress": "lzw",
        }
    )

    with MemoryFile() as mem:
        with mem.open(**meta) as dst:
            dst.write(mosaic)
        with mem.open() as src:
            basin_r = gpd.read_file(BASIN_SHP).to_crs(src.crs)
            rgb, rgb_trans = rio_mask(src, basin_r.geometry, crop=True, nodata=0, filled=True)
            rgb_meta = src.meta.copy()
            rgb_meta.update(
                {"height": rgb.shape[1], "width": rgb.shape[2], "transform": rgb_trans}
            )

    rgb = rgb.astype("float64")
    valid = np.isfinite(rgb).all(axis=0) & np.any(rgb != 0, axis=0)
    rgb8 = np.zeros(rgb.shape, dtype=np.uint8)
    for b in range(3):
        vals = rgb[b][valid]
        if vals.size:
            lo, hi = np.percentile(vals, [p_low, p_high])
            if hi > lo:
                rgb8[b][valid] = (
                    np.clip((rgb[b][valid] - lo) / (hi - lo), 0, 1) * 255
                ).astype(np.uint8)

    rgb_meta.update(
        {"dtype": "uint8", "count": 3, "nodata": 0, "compress": "lzw", "photometric": "RGB"}
    )
    with rasterio.open(rgb_8bit_tif, "w", **rgb_meta) as dst:
        dst.write(rgb8)
    return rgb_8bit_tif


def _adjust_contrast(band: np.ndarray, p_low: int = 2, p_high: int = 98) -> np.ndarray:
    band = band.astype(float)
    valid = band[(band > 0) & (band != 255) & ~np.isnan(band)]
    if len(valid) == 0:
        return np.zeros_like(band)
    vmin, vmax = np.percentile(valid, (p_low, p_high))
    stretched = np.clip((band - vmin) / (vmax - vmin), 0, 1)
    stretched[(band == 0) | (band == 255) | np.isnan(band)] = np.nan
    return stretched


def save_rgb_vs_classification_map(
    year: int,
    out_dir: Path,
    clipped_class_tif: Path,
    rgb_tif: Path,
) -> Path:
    output_png = out_dir / f"Comparison_RGB_vs_AllClasses_{year}.png"

    with rasterio.open(clipped_class_tif) as src_cls:
        class_band = _read_band_for_plot(src_cls, 1)
        extent_cls = plotting_extent(src_cls)
        basin = gpd.read_file(BASIN_SHP).to_crs(src_cls.crs)

    with rasterio.open(rgb_tif) as src_rgb:
        red, green, blue = _read_rgb_for_plot(src_rgb)
        extent_rgb = plotting_extent(src_rgb)

    rgb_img = np.dstack(
        [_adjust_contrast(red), _adjust_contrast(green), _adjust_contrast(blue)]
    )
    arr_cls = class_band.astype(float)
    arr_cls = np.where((arr_cls == 255) | (arr_cls == 0), np.nan, arr_cls)

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(18, 9), sharey=True, gridspec_kw={"wspace": 0.05}
    )

    ax1.imshow(rgb_img, extent=extent_rgb, origin="upper")
    basin.boundary.plot(ax=ax1, edgecolor="red", linewidth=1.5)
    ax1.set_xlim(extent_rgb[0], extent_rgb[1])
    ax1.set_ylim(extent_rgb[2], extent_rgb[3])
    ax1.grid(True, linestyle="--", linewidth=0.5, color="#999", alpha=0.5)
    ax1.set_xlabel("Longitude", fontsize=11)
    ax1.set_ylabel("Latitude", fontsize=11)
    ax1.set_title(f"True Color (RGB Composite) — {year}", fontsize=14, fontweight="bold", pad=10)

    cmap = ListedColormap(CLASS_COLORS_HEX)
    norm = BoundaryNorm([0.5, 1.5, 2.5, 3.5, 4.5, 5.5], cmap.N)
    ax2.imshow(
        arr_cls,
        extent=extent_cls,
        origin="upper",
        cmap=cmap,
        norm=norm,
        interpolation="nearest",
    )
    basin.boundary.plot(ax=ax2, edgecolor="red", linewidth=1.5)
    ax2.set_xlim(extent_cls[0], extent_cls[1])
    ax2.set_ylim(extent_cls[2], extent_cls[3])
    ax2.grid(True, linestyle="--", linewidth=0.5, color="#999", alpha=0.5)
    ax2.set_xlabel("Longitude", fontsize=11)
    ax2.set_title(f"All Classes Classification — {year}", fontsize=14, fontweight="bold", pad=10)

    legend_items = [
        Patch(facecolor=color, edgecolor="black", label=name)
        for name, color in zip(CLASS_NAMES, CLASS_COLORS_HEX)
    ]
    legend_items.append(
        Patch(facecolor="none", edgecolor="red", linewidth=1.5, label="Basin boundary")
    )
    fig.legend(
        handles=legend_items,
        loc="lower center",
        ncol=6,
        fontsize=11,
        frameon=True,
        facecolor="white",
        framealpha=0.95,
        bbox_to_anchor=(0.5, 0.02),
    )
    fig.suptitle(
        f"Desaguadero–Mauri–Caplina Basin — Land Cover {year}",
        fontsize=16,
        fontweight="bold",
        y=0.98,
    )
    plt.subplots_adjust(bottom=0.12)
    plt.savefig(output_png, dpi=300, bbox_inches="tight")
    plt.close()
    return output_png


def save_rgb_vs_cropland_map(
    year: int,
    out_dir: Path,
    clipped_cropland_tif: Path,
    rgb_tif: Path,
) -> Path:
    """Side-by-side RGB and Cropland / Non-Cropland classification."""
    output_png = out_dir / f"Comparison_RGB_vs_Cropland_{year}.png"
    noncrop_color, crop_color = CROPLAND_MAP_COLORS

    with rasterio.open(clipped_cropland_tif) as src_cls:
        class_band = _read_band_for_plot(src_cls, 1)
        extent_cls = plotting_extent(src_cls)
        basin = gpd.read_file(BASIN_SHP).to_crs(src_cls.crs)

    with rasterio.open(rgb_tif) as src_rgb:
        red, green, blue = _read_rgb_for_plot(src_rgb)
        extent_rgb = plotting_extent(src_rgb)

    rgb_img = np.dstack(
        [_adjust_contrast(red), _adjust_contrast(green), _adjust_contrast(blue)]
    )
    arr_cls = class_band.astype(float)
    arr_cls = np.where(arr_cls == 255, np.nan, arr_cls)

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(18, 9), sharey=True, gridspec_kw={"wspace": 0.05}
    )

    ax1.imshow(rgb_img, extent=extent_rgb, origin="upper")
    basin.boundary.plot(ax=ax1, edgecolor="red", linewidth=1.5)
    ax1.set_xlim(extent_rgb[0], extent_rgb[1])
    ax1.set_ylim(extent_rgb[2], extent_rgb[3])
    ax1.grid(True, linestyle="--", linewidth=0.5, color="#999", alpha=0.5)
    ax1.set_xlabel("Longitude", fontsize=11)
    ax1.set_ylabel("Latitude", fontsize=11)
    ax1.set_title(f"True Color (RGB Composite) — {year}", fontsize=14, fontweight="bold", pad=10)

    cmap = ListedColormap([noncrop_color, crop_color])
    norm = BoundaryNorm([-0.5, 0.5, 1.5], cmap.N)
    ax2.imshow(
        arr_cls,
        extent=extent_cls,
        origin="upper",
        cmap=cmap,
        norm=norm,
        interpolation="nearest",
    )
    basin.boundary.plot(ax=ax2, edgecolor="red", linewidth=1.5)
    ax2.set_xlim(extent_cls[0], extent_cls[1])
    ax2.set_ylim(extent_cls[2], extent_cls[3])
    ax2.grid(True, linestyle="--", linewidth=0.5, color="#999", alpha=0.5)
    ax2.set_xlabel("Longitude", fontsize=11)
    ax2.set_title(f"Cropland vs Non-Cropland — {year}", fontsize=14, fontweight="bold", pad=10)

    legend_items = [
        Patch(facecolor=crop_color, edgecolor="black", label="Cropland"),
        Patch(facecolor=noncrop_color, edgecolor="black", label="Non-Cropland"),
        Patch(facecolor="none", edgecolor="red", linewidth=1.5, label="Basin boundary"),
    ]
    fig.legend(
        handles=legend_items,
        loc="lower center",
        ncol=4,
        fontsize=11,
        frameon=True,
        facecolor="white",
        framealpha=0.95,
        bbox_to_anchor=(0.5, 0.02),
    )
    fig.suptitle(
        f"Desaguadero–Mauri–Caplina Basin — Cropland {year}",
        fontsize=16,
        fontweight="bold",
        y=0.98,
    )
    plt.subplots_adjust(bottom=0.12)
    plt.savefig(output_png, dpi=300, bbox_inches="tight")
    plt.close()
    return output_png


# ---------------------------------------------------------------------------
# Main orchestrator — called once per year (CLI or parallel worker)
# ---------------------------------------------------------------------------


def run_year(
    year: int,
    asset_dir: Path | None = None,
    result_root: Path | None = None,
    skip_tiles: bool = False,
    rf_n_jobs: int = -1,
) -> Path:
    asset_dir = asset_dir or ASSET_DIR
    result_root = result_root or RESULT_ROOT

    # --- 1. Inputs ---
    assets = resolve_year_assets(year, asset_dir)
    out_dir = year_output_dir(year, result_root)

    print(f"\n=== Year {year} ===")
    print(f"  Points CSV: {assets.points_csv}")
    print(f"  Output dir: {out_dir}")
    print(f"  Tiles: {len(assets.tile_paths)}")
    print(f"  Features ({len(assets.feature_names)}): {assets.feature_names[:5]}...")

    # --- 2. Multiclass RF + metrics ---
    print("Training Random Forest (5 classes)...")
    model, y_test, y_pred = train_random_forest(
        assets.points_csv, assets.feature_names, rf_n_jobs=rf_n_jobs
    )
    oa = save_point_metrics(
        year, out_dir, y_test, y_pred, model, assets.feature_names, product_tag="AllClasses"
    )
    print(f"  Overall Accuracy AllClasses (spatial hold-out): {oa:.2%}")

    # --- 3. Cropland RF + metrics ---
    print("Training Random Forest (Cropland binary)...")
    model_crop, y_test_c, y_pred_c = train_random_forest(
        assets.points_csv,
        assets.feature_names,
        rf_n_jobs=rf_n_jobs,
        n_estimators=N_ESTIMATORS_CROPLAND,
        test_size=TEST_SIZE_CROPLAND,
        binary_cropland=True,
    )
    oa_c = save_point_metrics(
        year,
        out_dir,
        y_test_c,
        y_pred_c,
        model_crop,
        assets.feature_names,
        class_labels=CROPLAND_CLASS_LABELS,
        class_names=CROPLAND_CLASS_NAMES,
        product_tag="Cropland",
    )
    print(f"  Overall Accuracy Cropland (spatial hold-out): {oa_c:.2%}")

    if skip_tiles or not assets.tile_paths:
        return out_dir

    # --- 4. Basin-clipped GeoTIFFs + maps ---
    print("Final 5-class classification → basin-clipped GeoTIFF...")
    clipped = classify_merge_clip_basin(
        model,
        assets.tile_paths,
        assets.feature_names,
        out_dir / f"All_Classes_{year}_basin.tif",
        colormap=CLASS_COLORMAP,
    )

    print("Final Cropland classification → basin-clipped GeoTIFF...")
    clipped_crop = classify_merge_clip_basin(
        model_crop,
        assets.tile_paths,
        assets.feature_names,
        out_dir / f"Cropland_{year}_basin.tif",
        colormap=CROPLAND_COLORMAP,
        file_prefix="Classified_Cropland_",
    )
    save_cropland_map(year, out_dir, clipped_crop)

    print("Building basin-clipped RGB mosaic...")
    rgb_tif = build_rgb_mosaic(year, assets.tile_paths, assets.feature_names, out_dir)

    write_comparison_maps(year, out_dir, clipped, clipped_crop, rgb_tif)

    print(f"Done: {out_dir}")
    return out_dir


def write_comparison_maps(
    year: int,
    out_dir: Path,
    clipped_all: Path,
    clipped_crop: Path,
    rgb_tif: Path,
) -> None:
    """Write both RGB comparison PNGs (downsampled for memory safety)."""
    print("Saving comparison map: RGB vs All Classes...")
    save_rgb_vs_classification_map(year, out_dir, clipped_all, rgb_tif)

    print("Saving comparison map: RGB vs Cropland / Non-Cropland...")
    save_rgb_vs_cropland_map(year, out_dir, clipped_crop, rgb_tif)


def write_comparison_maps_from_existing(year: int, result_root: Path | None = None) -> Path:
    """
    Rebuild Comparison_RGB_vs_*.png from basin GeoTIFFs already on disk.
    Useful when a previous run wrote TIFs but crashed during PNG export.
    """
    result_root = result_root or RESULT_ROOT
    out_dir = year_output_dir(year, result_root)
    clipped_all = out_dir / f"All_Classes_{year}_basin.tif"
    clipped_crop = out_dir / f"Cropland_{year}_basin.tif"
    rgb_tif = out_dir / f"RGB_{year}_basin_8bit.tif"

    missing = [p.name for p in (clipped_all, clipped_crop, rgb_tif) if not p.is_file()]
    if missing:
        raise FileNotFoundError(
            f"Year {year}: cannot build comparison maps; missing: {', '.join(missing)}"
        )

    print(f"\n=== Year {year} (maps-only) ===")
    print(f"  Output dir: {out_dir}")
    write_comparison_maps(year, out_dir, clipped_all, clipped_crop, rgb_tif)
    if not (out_dir / f"Cropland_Map_{year}.png").is_file():
        print("Saving Cropland_Map PNG...")
        save_cropland_map(year, out_dir, clipped_crop)
    print(f"Done: {out_dir}")
    return out_dir
