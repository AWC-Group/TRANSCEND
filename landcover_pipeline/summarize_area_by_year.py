#!/usr/bin/env python
"""
Calculate mapped area (ha / km²) from classified basin GeoTIFFs, year by year.

Reads per-year rasters from outputs/results/{year}/:
  - All_Classes_{year}_basin.tif   (classes 1–5; nodata 255)
  - Cropland_{year}_basin.tif      (classes 0–1; nodata 255)

Writes spreadsheets and charts:
  - outputs/results/summary_area_all_classes.csv / .png / _stacked.png
  - outputs/results/summary_area_cropland.csv / .png / _stacked.png

Geographic CRS (degrees) uses latitude-dependent pixel area (WGS84).
Projected CRS (metres) uses |res_x × res_y|.

Examples:
  python summarize_area_by_year.py
  python summarize_area_by_year.py --from-year 2015 --to-year 2024
  python summarize_area_by_year.py --years 2022 2023 2024
"""
from __future__ import annotations

import sys
from pathlib import Path

_TOOLBOX_ROOT = Path(__file__).resolve().parent.parent
if str(_TOOLBOX_ROOT) not in sys.path:
    sys.path.insert(0, str(_TOOLBOX_ROOT))

import argparse

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio

from landcover_pipeline.constants import (
    CLASS_COLORS_HEX,
    CLASS_LABELS,
    CLASS_NAMES,
    CROPLAND_CLASS_LABELS,
    CROPLAND_CLASS_NAMES,
    CROPLAND_MAP_COLORS,
    RESULT_ROOT,
)

SUMMARY_CLASSES_CSV = "summary_area_all_classes.csv"
SUMMARY_CROPLAND_CSV = "summary_area_cropland.csv"
SUMMARY_CLASSES_PNG = "summary_area_all_classes.png"
SUMMARY_CROPLAND_PNG = "summary_area_cropland.png"
SUMMARY_CLASSES_STACKED_PNG = "summary_area_all_classes_stacked.png"
SUMMARY_CROPLAND_STACKED_PNG = "summary_area_cropland_stacked.png"
NODATA_VALUE = 255
M2_PER_HA = 10_000.0
M2_PER_KM2 = 1_000_000.0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Calcula área por classe dos GeoTIFFs classificados, ano a ano."
    )
    parser.add_argument(
        "--result-dir",
        type=Path,
        default=RESULT_ROOT,
        help="Pasta raiz com subpastas por ano (padrão: outputs/results/)",
    )
    parser.add_argument("--from-year", type=int, default=None)
    parser.add_argument("--to-year", type=int, default=None)
    parser.add_argument(
        "--years",
        type=int,
        nargs="*",
        default=None,
        help="Lista explícita de anos (sobrescreve --from-year/--to-year)",
    )
    return parser.parse_args()


def discover_years(result_dir: Path) -> list[int]:
    years: list[int] = []
    for path in result_dir.iterdir():
        if path.is_dir() and path.name.isdigit():
            years.append(int(path.name))
    return sorted(years)


def filter_years(
    all_years: list[int],
    *,
    years: list[int] | None,
    from_year: int | None,
    to_year: int | None,
) -> list[int]:
    if years:
        return sorted(set(years))
    if from_year is not None or to_year is not None:
        start = from_year if from_year is not None else min(all_years)
        end = to_year if to_year is not None else max(all_years)
        return [y for y in all_years if start <= y <= end]
    return all_years


def _safe_col(name: str) -> str:
    return (
        name.replace("/", "_")
        .replace(" ", "_")
        .replace("-", "_")
        .replace("(", "")
        .replace(")", "")
    )


def _crs_is_geographic(crs) -> bool:
    if crs is None:
        return True
    try:
        return bool(crs.is_geographic)
    except Exception:
        return "GEOGCS" in str(crs).upper() or "DEGREE" in str(crs).upper()


def row_pixel_areas_m2(src: rasterio.DatasetReader) -> np.ndarray:
    """Return 1D array (height,) with area of one pixel in each row [m²]."""
    transform = src.transform
    height = src.height
    res_x = abs(transform.a)
    res_y = abs(transform.e)

    if not _crs_is_geographic(src.crs):
        return np.full(height, res_x * res_y, dtype=np.float64)

    # WGS84 / spherical approximation (good for ~30 m HLS pixels).
    # Latitude at pixel center of each row.
    row_idx = np.arange(height, dtype=np.float64)
    lat = transform.f + (row_idx + 0.5) * transform.e
    lat_rad = np.deg2rad(lat)

    # Metres per degree (WGS84 series).
    m_per_deg_lat = (
        111132.92
        - 559.82 * np.cos(2.0 * lat_rad)
        + 1.175 * np.cos(4.0 * lat_rad)
        - 0.0023 * np.cos(6.0 * lat_rad)
    )
    m_per_deg_lon = (
        111412.84 * np.cos(lat_rad)
        - 93.5 * np.cos(3.0 * lat_rad)
        + 0.118 * np.cos(5.0 * lat_rad)
    )
    return (res_x * m_per_deg_lon) * (res_y * m_per_deg_lat)


def class_areas_m2(band: np.ndarray, row_area_m2: np.ndarray, labels: list[int]) -> dict[int, float]:
    """Sum pixel areas per class using per-row pixel area."""
    areas: dict[int, float] = {}
    for label in labels:
        counts_per_row = np.count_nonzero(band == label, axis=1).astype(np.float64)
        areas[label] = float(np.dot(counts_per_row, row_area_m2))
    return areas


def class_pixel_counts(band: np.ndarray, labels: list[int]) -> dict[int, int]:
    counts = {label: 0 for label in labels}
    for label in labels:
        counts[label] = int(np.count_nonzero(band == label))
    return counts


def summarize_raster(
    tif_path: Path,
    *,
    labels: list[int],
    names: list[str],
    year: int,
) -> dict[str, float | int] | None:
    if not tif_path.is_file():
        return None

    with rasterio.open(tif_path) as src:
        band = src.read(1)
        row_area = row_pixel_areas_m2(src)
        nodata = src.nodata if src.nodata is not None else NODATA_VALUE

    areas_m2 = class_areas_m2(band, row_area, labels)
    pixels = class_pixel_counts(band, labels)
    nodata_pixels = int(np.count_nonzero(band == nodata))

    classified_m2 = sum(areas_m2.values())
    classified_pixels = sum(pixels.values())

    row: dict[str, float | int] = {
        "year": year,
        "tif": tif_path.name,
        "classified_pixels": classified_pixels,
        "classified_ha": classified_m2 / M2_PER_HA,
        "classified_km2": classified_m2 / M2_PER_KM2,
        "nodata_pixels": nodata_pixels,
    }

    for label, name in zip(labels, names):
        col = _safe_col(name)
        area_m2 = areas_m2[label]
        row[f"{col}_pixels"] = pixels[label]
        row[f"{col}_ha"] = area_m2 / M2_PER_HA
        row[f"{col}_km2"] = area_m2 / M2_PER_KM2
        row[f"{col}_pct"] = (
            (100.0 * area_m2 / classified_m2) if classified_m2 > 0 else 0.0
        )

    return row


def build_summary_table(
    years: list[int],
    result_dir: Path,
    *,
    filename_template: str,
    labels: list[int],
    names: list[str],
) -> pd.DataFrame:
    rows: list[dict[str, float | int]] = []
    for year in years:
        tif_path = result_dir / str(year) / filename_template.format(year=year)
        print(f"  {tif_path.name} ...", end=" ", flush=True)
        row = summarize_raster(tif_path, labels=labels, names=names, year=year)
        if row is None:
            print("ausente", flush=True)
            continue
        print(
            f"OK  ({row['classified_km2']:.1f} km² classificados)",
            flush=True,
        )
        rows.append(row)

    if not rows:
        return pd.DataFrame()

    df = pd.DataFrame(rows).sort_values("year").reset_index(drop=True)
    # Round area/pct columns for spreadsheet readability.
    for col in df.columns:
        if col.endswith(("_ha", "_km2", "_pct")):
            df[col] = df[col].astype(float).round(4)
    return df


def plot_area_by_year(
    df: pd.DataFrame,
    *,
    class_names: list[str],
    colors: list[str] | tuple[str, ...],
    output_png: Path,
    title: str,
) -> Path:
    """Grouped bar chart: X = year, Y = area (ha), one bar series per class."""
    years = df["year"].astype(int).tolist()
    series: list[tuple[str, np.ndarray, str]] = []
    for name, color in zip(class_names, colors):
        col = f"{_safe_col(name)}_ha"
        if col not in df.columns:
            continue
        series.append((name, df[col].astype(float).to_numpy(), color))

    n_groups = len(years)
    n_series = len(series)
    if n_series == 0:
        raise ValueError("Nenhuma coluna de área (ha) encontrada para plotar.")

    x = np.arange(n_groups, dtype=float)
    width = min(0.8 / n_series, 0.18)
    offsets = (np.arange(n_series) - (n_series - 1) / 2.0) * width

    fig_w = max(10.0, 0.9 * n_groups + 4.0)
    fig, ax = plt.subplots(figsize=(fig_w, 6))

    for offset, (name, values, color) in zip(offsets, series):
        ax.bar(
            x + offset,
            values,
            width=width * 0.92,
            color=color,
            edgecolor="black",
            linewidth=0.4,
            label=name,
        )

    ax.set_xlabel("Year", fontsize=12)
    ax.set_ylabel("Area (ha)", fontsize=12)
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([str(y) for y in years])
    ax.ticklabel_format(axis="y", style="scientific", scilimits=(0, 0))
    ax.grid(True, axis="y", linestyle="--", linewidth=0.6, alpha=0.6)
    ax.set_axisbelow(True)
    ax.legend(
        loc="upper left",
        bbox_to_anchor=(1.02, 1.0),
        borderaxespad=0.0,
        frameon=True,
        fontsize=10,
    )
    fig.tight_layout()
    fig.savefig(output_png, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return output_png


def plot_area_stacked_by_year(
    df: pd.DataFrame,
    *,
    class_names: list[str],
    colors: list[str] | tuple[str, ...],
    output_png: Path,
    title: str,
) -> Path:
    """
    Stacked bar chart: one bar per year, classes stacked, Y = area (ha).
    White background, legend outside.
    """
    years = df["year"].astype(int).to_numpy()
    series: list[tuple[str, np.ndarray, str]] = []
    for name, color in zip(class_names, colors):
        col = f"{_safe_col(name)}_ha"
        if col not in df.columns:
            continue
        series.append((name, df[col].astype(float).to_numpy(), color))

    if not series:
        raise ValueError("Nenhuma coluna de área (ha) encontrada para plotar.")

    fig_w = max(10.0, 0.55 * len(years) + 4.0)
    fig, ax = plt.subplots(figsize=(fig_w, 6), facecolor="white")
    ax.set_facecolor("white")

    bottoms = np.zeros(len(years), dtype=float)
    bar_width = 0.85
    for name, values, color in series:
        ax.bar(
            years,
            values,
            bottom=bottoms,
            width=bar_width,
            color=color,
            edgecolor="white",
            linewidth=0.4,
            label=name,
        )
        bottoms += values

    ax.set_xlabel("")
    ax.set_ylabel("Hectares", fontsize=12, color="black")
    ax.set_title(title, fontsize=14, fontweight="bold", color="black", pad=12)
    ax.set_xticks(years)
    ax.set_xticklabels([str(y) for y in years], color="black")
    ax.tick_params(axis="y", colors="black")
    ax.tick_params(axis="x", colors="black")
    ax.ticklabel_format(axis="y", style="scientific", scilimits=(0, 0))
    ax.yaxis.grid(True, linestyle="--", linewidth=0.7, color="#bbbbbb", alpha=0.9)
    ax.set_axisbelow(True)
    for spine in ax.spines.values():
        spine.set_color("#444444")
    ax.set_xlim(years.min() - 0.6, years.max() + 0.6)
    ax.set_ylim(0, bottoms.max() * 1.05 if bottoms.max() > 0 else 1)

    legend = ax.legend(
        loc="upper left",
        bbox_to_anchor=(1.02, 1.0),
        borderaxespad=0.0,
        frameon=True,
        fontsize=10,
        labelcolor="black",
    )
    legend.get_frame().set_facecolor("white")
    legend.get_frame().set_edgecolor("#cccccc")

    fig.tight_layout()
    fig.savefig(output_png, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return output_png


def main() -> None:
    args = parse_args()
    result_dir = args.result_dir.resolve()
    if not result_dir.is_dir():
        raise FileNotFoundError(f"Pasta de resultados não encontrada: {result_dir}")

    all_years = discover_years(result_dir)
    if not all_years:
        raise FileNotFoundError(f"Nenhuma subpasta de ano em: {result_dir}")

    years = filter_years(
        all_years,
        years=args.years,
        from_year=args.from_year,
        to_year=args.to_year,
    )
    if not years:
        raise ValueError("Nenhum ano selecionado para processar.")

    print("Área — 5 classes (All_Classes_*_basin.tif)", flush=True)
    df_classes = build_summary_table(
        years,
        result_dir,
        filename_template="All_Classes_{year}_basin.tif",
        labels=CLASS_LABELS,
        names=CLASS_NAMES,
    )
    out_classes = result_dir / SUMMARY_CLASSES_CSV
    out_classes_png = result_dir / SUMMARY_CLASSES_PNG
    if df_classes.empty:
        print("  Nenhum raster de 5 classes encontrado.", flush=True)
    else:
        df_classes.to_csv(out_classes, index=False)
        print(f"  Salvo: {out_classes}", flush=True)
        plot_area_by_year(
            df_classes,
            class_names=CLASS_NAMES,
            colors=CLASS_COLORS_HEX,
            output_png=out_classes_png,
            title="Land cover area by class (5 classes)",
        )
        print(f"  Salvo: {out_classes_png}", flush=True)
        out_classes_stacked = result_dir / SUMMARY_CLASSES_STACKED_PNG
        plot_area_stacked_by_year(
            df_classes,
            class_names=CLASS_NAMES,
            colors=CLASS_COLORS_HEX,
            output_png=out_classes_stacked,
            title="Land cover area (stacked) — 5 classes",
        )
        print(f"  Salvo: {out_classes_stacked}", flush=True)

    print("Área — 2 classes (Cropland_*_basin.tif)", flush=True)
    df_crop = build_summary_table(
        years,
        result_dir,
        filename_template="Cropland_{year}_basin.tif",
        labels=CROPLAND_CLASS_LABELS,
        names=CROPLAND_CLASS_NAMES,
    )
    out_crop = result_dir / SUMMARY_CROPLAND_CSV
    out_crop_png = result_dir / SUMMARY_CROPLAND_PNG
    if df_crop.empty:
        print("  Nenhum raster de 2 classes encontrado.", flush=True)
    else:
        df_crop.to_csv(out_crop, index=False)
        print(f"  Salvo: {out_crop}", flush=True)
        plot_area_by_year(
            df_crop,
            class_names=CROPLAND_CLASS_NAMES,
            colors=CROPLAND_MAP_COLORS,
            output_png=out_crop_png,
            title="Cropland vs Non-Cropland area by year",
        )
        print(f"  Salvo: {out_crop_png}", flush=True)
        out_crop_stacked = result_dir / SUMMARY_CROPLAND_STACKED_PNG
        plot_area_stacked_by_year(
            df_crop,
            class_names=CROPLAND_CLASS_NAMES,
            colors=CROPLAND_MAP_COLORS,
            output_png=out_crop_stacked,
            title="Cropland area (stacked) — binary",
        )
        print(f"  Salvo: {out_crop_stacked}", flush=True)


if __name__ == "__main__":
    main()
