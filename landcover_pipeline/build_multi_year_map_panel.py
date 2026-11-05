#!/usr/bin/env python
"""
Build a single multi-year figure: RGB | 5-class | Cropland binary.

Layout: 3 columns × N rows (default 2015–2024 → 10 rows).

Preferred inputs (fast, same products as the comparison maps):
  - Comparison_RGB_vs_AllClasses_{year}.png  → RGB (left) + 5 classes (right)
  - Comparison_RGB_vs_Cropland_{year}.png      → Cropland binary (right panel)

Fallback when comparison PNGs are missing:
  - RGB_{year}_basin_8bit.tif
  - All_Classes_{year}_basin.tif
  - Cropland_{year}_basin.tif

Examples:
  python build_multi_year_map_panel.py
  python build_multi_year_map_panel.py --paper a3 --orientation landscape
  python build_multi_year_map_panel.py --from-year 2018 --to-year 2024
  python build_multi_year_map_panel.py --years 2020 2022 2024
"""
from __future__ import annotations

import sys
from pathlib import Path

_TOOLBOX_ROOT = Path(__file__).resolve().parent.parent
if str(_TOOLBOX_ROOT) not in sys.path:
    sys.path.insert(0, str(_TOOLBOX_ROOT))

import argparse
from dataclasses import dataclass

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch
from PIL import Image

from landcover_pipeline.constants import (
    BASIN_SHP,
    CLASS_COLORS_HEX,
    CLASS_NAMES,
    CROPLAND_MAP_COLORS,
    RESULT_ROOT,
)

# ISO paper sizes in inches
A4_WIDTH_IN = 210 / 25.4
A4_HEIGHT_IN = 297 / 25.4
A3_WIDTH_IN = 297 / 25.4
A3_HEIGHT_IN = 420 / 25.4

PAPER_SIZES = {
    ("a4", "portrait"): (A4_WIDTH_IN, A4_HEIGHT_IN),
    ("a4", "landscape"): (A4_HEIGHT_IN, A4_WIDTH_IN),
    ("a3", "portrait"): (A3_WIDTH_IN, A3_HEIGHT_IN),
    ("a3", "landscape"): (A3_HEIGHT_IN, A3_WIDTH_IN),
}


@dataclass(frozen=True)
class YearImages:
    year: int
    rgb: np.ndarray
    all_classes: np.ndarray
    cropland: np.ndarray


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Monta painel único RGB + 5 classes + binário por ano."
    )
    parser.add_argument("--result-dir", type=Path, default=RESULT_ROOT)
    parser.add_argument("--from-year", type=int, default=2015)
    parser.add_argument("--to-year", type=int, default=2024)
    parser.add_argument("--years", type=int, nargs="*", default=None)
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="PNG de saída (padrão: outputs/results/multi_year_maps_panel_{from}_{to}.png)",
    )
    parser.add_argument(
        "--paper",
        choices=("a3", "a4"),
        default="a3",
        help="Formato do papel (padrão: a3)",
    )
    parser.add_argument(
        "--orientation",
        choices=("landscape", "portrait"),
        default="landscape",
        help="Orientação (padrão: landscape / paisagem)",
    )
    parser.add_argument("--dpi", type=int, default=300, help="DPI para exportação")
    return parser.parse_args()


def years_to_plot(args: argparse.Namespace) -> list[int]:
    if args.years:
        return sorted(set(args.years))
    return list(range(args.from_year, args.to_year + 1))


def _trim_array(
    arr: np.ndarray,
    *,
    top: float = 0.0,
    bottom: float = 0.0,
    left: float = 0.0,
    right: float = 0.0,
) -> np.ndarray:
    height, width = arr.shape[:2]
    y0 = int(height * top)
    y1 = int(height * (1.0 - bottom))
    x0 = int(width * left)
    x1 = int(width * (1.0 - right))
    return arr[y0:y1, x0:x1]


def _split_comparison_png(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Split a side-by-side comparison PNG; trim only titles/legend, keep full map area."""
    img = Image.open(path).convert("RGB")
    width, height = img.size

    # Light trim: remove suptitle and bottom legend only (no side crop).
    top = int(height * 0.085)
    bottom = int(height * 0.145)
    img = img.crop((0, top, width, height - bottom))
    width, height = img.size

    mid = width // 2
    left = np.asarray(img.crop((0, 0, mid, height)))
    right = np.asarray(img.crop((mid, 0, width, height)))
    return left, right


def _light_trim_map_png(arr: np.ndarray) -> np.ndarray:
    """Remove only bottom legend band from standalone map PNGs."""
    return _trim_array(arr, bottom=0.10)


def load_from_standalone_pngs(year: int, year_dir: Path) -> YearImages | None:
    rgb_png = year_dir / f"RGB_Mosaic_{year}.png"
    all_png = year_dir / f"All_Classes_Map_{year}.png"
    crop_png = year_dir / f"Cropland_Map_{year}.png"
    if not all(p.is_file() for p in (rgb_png, all_png, crop_png)):
        return None

    rgb = _light_trim_map_png(np.asarray(Image.open(rgb_png).convert("RGB")))
    all_classes = _light_trim_map_png(np.asarray(Image.open(all_png).convert("RGB")))
    cropland = _light_trim_map_png(np.asarray(Image.open(crop_png).convert("RGB")))
    return YearImages(year, rgb, all_classes, cropland)


def _class_band_to_rgb(band: np.ndarray, *, binary: bool) -> np.ndarray:
    from matplotlib.colors import BoundaryNorm, ListedColormap

    arr = band.astype(float)
    if binary:
        invalid = band == 255
        arr[invalid] = np.nan
        noncrop_color, crop_color = CROPLAND_MAP_COLORS
        cmap = ListedColormap([noncrop_color, crop_color])
        norm = BoundaryNorm([-0.5, 0.5, 1.5], cmap.N)
    else:
        invalid = (band == 0) | (band == 255)
        arr[invalid] = np.nan
        cmap = ListedColormap(CLASS_COLORS_HEX)
        norm = BoundaryNorm([0.5, 1.5, 2.5, 3.5, 4.5, 5.5], cmap.N)

    rgba = cmap(norm(np.ma.masked_invalid(arr)))
    rgb = (rgba[:, :, :3] * 255).astype(np.uint8)
    rgb[invalid] = 255
    return rgb


def _draw_basin_boundary(ax: plt.Axes, basin) -> None:
    basin.boundary.plot(ax=ax, edgecolor="red", linewidth=0.8)


def _render_geotiff_rgb(ax: plt.Axes, rgb_tif: Path, basin) -> None:
    import rasterio
    from rasterio.plot import plotting_extent

    with rasterio.open(rgb_tif) as src:
        rgb = np.transpose(src.read([1, 2, 3]), (1, 2, 0)).astype(np.uint8)
        extent = plotting_extent(src)
        basin_plot = basin.to_crs(src.crs)

    valid = np.any(rgb > 0, axis=2)
    display = np.full_like(rgb, 255)
    display[valid] = rgb[valid]

    ax.imshow(display, extent=extent, origin="upper", interpolation="nearest")
    _draw_basin_boundary(ax, basin_plot)
    ax.set_xlim(extent[0], extent[1])
    ax.set_ylim(extent[2], extent[3])
    ax.set_aspect("equal", adjustable="box")


def _render_geotiff_classified(ax: plt.Axes, class_tif: Path, basin, *, binary: bool) -> None:
    import rasterio
    from rasterio.plot import plotting_extent

    with rasterio.open(class_tif) as src:
        band = src.read(1)
        extent = plotting_extent(src)
        basin_plot = basin.to_crs(src.crs)

    display = _class_band_to_rgb(band, binary=binary)
    ax.imshow(display, extent=extent, origin="upper", interpolation="nearest")
    _draw_basin_boundary(ax, basin_plot)
    ax.set_xlim(extent[0], extent[1])
    ax.set_ylim(extent[2], extent[3])
    ax.set_aspect("equal", adjustable="box")


def _figure_to_rgb_array(draw_fn) -> np.ndarray:
    fig = plt.figure(figsize=(6, 6), dpi=120)
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    draw_fn(ax)
    ax.axis("off")
    fig.canvas.draw()
    arr = np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy()
    plt.close(fig)
    return arr


def load_from_comparison_pngs(year: int, year_dir: Path) -> YearImages | None:
    comp_all = year_dir / f"Comparison_RGB_vs_AllClasses_{year}.png"
    comp_crop = year_dir / f"Comparison_RGB_vs_Cropland_{year}.png"
    if not comp_all.is_file() or not comp_crop.is_file():
        return None

    rgb, all_classes = _split_comparison_png(comp_all)
    _, cropland = _split_comparison_png(comp_crop)
    return YearImages(year, rgb, all_classes, cropland)


def load_from_geotiffs(year: int, year_dir: Path) -> YearImages | None:
    import geopandas as gpd

    rgb_tif = year_dir / f"RGB_{year}_basin_8bit.tif"
    all_classes_tif = year_dir / f"All_Classes_{year}_basin.tif"
    cropland_tif = year_dir / f"Cropland_{year}_basin.tif"
    if not all(p.is_file() for p in (rgb_tif, all_classes_tif, cropland_tif)):
        return None

    if not BASIN_SHP.is_file():
        raise FileNotFoundError(f"Shapefile da bacia não encontrado: {BASIN_SHP}")

    basin = gpd.read_file(BASIN_SHP)

    rgb = _figure_to_rgb_array(lambda ax: _render_geotiff_rgb(ax, rgb_tif, basin))
    all_classes = _figure_to_rgb_array(
        lambda ax: _render_geotiff_classified(ax, all_classes_tif, basin, binary=False)
    )
    cropland = _figure_to_rgb_array(
        lambda ax: _render_geotiff_classified(ax, cropland_tif, basin, binary=True)
    )
    return YearImages(year, rgb, all_classes, cropland)


def load_year_images(year: int, result_dir: Path) -> YearImages | None:
    year_dir = result_dir / str(year)

    images = load_from_geotiffs(year, year_dir)
    if images is not None:
        print(f"  {year}: GeoTIFFs (área completa)", flush=True)
        return images

    images = load_from_standalone_pngs(year, year_dir)
    if images is not None:
        print(f"  {year}: PNGs individuais", flush=True)
        return images

    images = load_from_comparison_pngs(year, year_dir)
    if images is not None:
        print(f"  {year}: PNGs de comparação", flush=True)
        return images

    print(f"  WARNING — {year}: dados incompletos (sem PNGs ou TIFs)", flush=True)
    return None


def _pad_to_shape(arr: np.ndarray, target_hw: tuple[int, int]) -> np.ndarray:
    """Pad with white margins instead of stretching unlike-sized panels."""
    target_h, target_w = target_hw
    h, w = arr.shape[:2]
    if (h, w) == (target_h, target_w):
        return arr
    out = np.full((target_h, target_w, 3), 255, dtype=arr.dtype)
    out[: min(h, target_h), : min(w, target_w)] = arr[: min(h, target_h), : min(w, target_w)]
    return out


def _figsize(paper: str, orientation: str) -> tuple[float, float]:
    return PAPER_SIZES[(paper.lower(), orientation.lower())]


def plot_map(ax: plt.Axes, arr: np.ndarray) -> None:
    """Draw map preserving native proportions (no stretch)."""
    height, width = arr.shape[:2]
    ax.imshow(
        arr,
        extent=(0, width, height, 0),
        aspect="equal",
        interpolation="nearest",
    )
    ax.set_xlim(0, width)
    ax.set_ylim(height, 0)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)


def plot_missing(ax: plt.Axes) -> None:
    ax.set_facecolor("#f0f0f0")
    ax.text(
        0.5,
        0.5,
        "No data",
        transform=ax.transAxes,
        ha="center",
        va="center",
        fontsize=10,
        color="#666666",
    )
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_aspect("equal", adjustable="box")


def _draw_year_block(
    fig: plt.Figure,
    gs,
    *,
    years: list[int],
    images_by_year: dict[int, YearImages],
    col_offset: int,
    show_column_titles: bool,
) -> None:
    col_titles = ["RGB", "5 Classes", "Cropland (binary)"]
    if show_column_titles:
        for col_idx, title in enumerate(col_titles):
            ax_title = fig.add_subplot(gs[0, col_offset + col_idx])
            ax_title.axis("off")
            ax_title.text(
                0.5,
                0.05,
                title,
                ha="center",
                va="bottom",
                fontsize=11,
                fontweight="bold",
            )

    for row_idx, year in enumerate(years):
        ax_rgb = fig.add_subplot(gs[row_idx + 1, col_offset])
        ax_all = fig.add_subplot(gs[row_idx + 1, col_offset + 1])
        ax_crop = fig.add_subplot(gs[row_idx + 1, col_offset + 2])
        ax_rgb.set_ylabel(
            str(year),
            fontsize=11,
            fontweight="bold",
            rotation=0,
            labelpad=22,
            va="center",
        )

        images = images_by_year.get(year)
        if images is None:
            for ax in (ax_rgb, ax_all, ax_crop):
                plot_missing(ax)
            continue

        ref_shape = images.rgb.shape[:2]
        panels = (
            images.rgb,
            _pad_to_shape(images.all_classes, ref_shape),
            _pad_to_shape(images.cropland, ref_shape),
        )
        for ax, arr in zip((ax_rgb, ax_all, ax_crop), panels):
            plot_map(ax, arr)


def build_panel(
    years: list[int],
    result_dir: Path,
    output_png: Path,
    dpi: int,
    *,
    paper: str = "a3",
    orientation: str = "landscape",
) -> Path:
    print("Carregando imagens por ano...", flush=True)
    images_by_year: dict[int, YearImages] = {}
    for year in years:
        images = load_year_images(year, result_dir)
        if images is not None:
            images_by_year[year] = images

    if not images_by_year:
        raise FileNotFoundError(
            "Nenhum ano com Comparison_RGB_vs_* PNGs ou GeoTIFFs completos foi encontrado."
        )

    # Em A3 paisagem com muitos anos: duas pilhas lado a lado → mapas bem maiores.
    split_layout = orientation == "landscape" and len(years) >= 6
    if split_layout:
        mid = (len(years) + 1) // 2
        year_blocks = [years[:mid], years[mid:]]
        n_rows = max(len(block) for block in year_blocks)
        n_cols = 6
    else:
        year_blocks = [years]
        n_rows = len(years)
        n_cols = 3

    fig = plt.figure(figsize=_figsize(paper, orientation))
    # Margens apertadas: mais altura para os mapas; legenda baixa e compacta.
    title_ratio = 0.12 if n_rows <= 2 else 0.08
    legend_ratio = 0.14 if n_rows <= 2 else 0.10
    gs = fig.add_gridspec(
        nrows=n_rows + 2,
        ncols=n_cols,
        height_ratios=[title_ratio, *[1.0] * n_rows, legend_ratio],
        hspace=0.06,
        wspace=0.05,
        top=0.965,
        bottom=0.018,
        left=0.045,
        right=0.995,
    )

    for block_idx, block_years in enumerate(year_blocks):
        _draw_year_block(
            fig,
            gs,
            years=block_years,
            images_by_year=images_by_year,
            col_offset=block_idx * 3,
            show_column_titles=True,
        )
        # Preenche linhas vazias no bloco mais curto (layout dividido).
        for empty_row in range(len(block_years), n_rows):
            for col in range(3):
                ax = fig.add_subplot(gs[empty_row + 1, block_idx * 3 + col])
                ax.axis("off")

    ax_legend = fig.add_subplot(gs[-1, :])
    ax_legend.axis("off")

    noncrop_color, crop_color = CROPLAND_MAP_COLORS
    legend_items = [
        Patch(facecolor=color, edgecolor="black", label=name)
        for name, color in zip(CLASS_NAMES, CLASS_COLORS_HEX)
    ]
    legend_items.extend(
        [
            Patch(facecolor=crop_color, edgecolor="black", label="Cropland"),
            Patch(facecolor=noncrop_color, edgecolor="black", label="Non-Cropland"),
            Patch(facecolor="none", edgecolor="red", linewidth=1.2, label="Basin boundary"),
        ]
    )

    ax_legend.legend(
        handles=legend_items,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.0),
        ncol=8 if split_layout else 4,
        fontsize=8,
        frameon=True,
        facecolor="white",
        framealpha=0.95,
        borderaxespad=0.0,
    )

    fig.suptitle(
        f"Desaguadero–Mauri–Caplina Basin — Land Cover {years[0]}–{years[-1]}",
        fontsize=14,
        fontweight="bold",
        y=0.992,
    )

    output_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_png, dpi=dpi)
    plt.close(fig)
    return output_png


def main() -> None:
    args = parse_args()
    years = years_to_plot(args)
    output_png = args.output or (
        args.result_dir / f"multi_year_maps_panel_{years[0]}_{years[-1]}.png"
    )

    panel_path = build_panel(
        years,
        args.result_dir.resolve(),
        output_png,
        args.dpi,
        paper=args.paper,
        orientation=args.orientation,
    )
    print(f"Painel salvo em: {panel_path}", flush=True)


if __name__ == "__main__":
    main()
