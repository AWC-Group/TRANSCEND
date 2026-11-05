#!/usr/bin/env python
"""
Build multi-year panels of normalized confusion matrices.

Default panels (PNG collage, compact):
  - outputs/results/summary_confusion_normalized_all_classes.png
  - outputs/results/summary_confusion_normalized_cropland.png

A4 4-row panels (recomputed heatmaps, large annotations for print):
  - outputs/results/summary_confusion_normalized_all_classes_4rows.png
  - outputs/results/summary_confusion_normalized_cropland_4rows.png

Examples:
  python build_multi_year_confusion_panel.py
  python build_multi_year_confusion_panel.py --from-year 2015 --to-year 2024
"""
from __future__ import annotations

import sys
from pathlib import Path

_TOOLBOX_ROOT = Path(__file__).resolve().parent.parent
if str(_TOOLBOX_ROOT) not in sys.path:
    sys.path.insert(0, str(_TOOLBOX_ROOT))

import argparse
import warnings

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from matplotlib.gridspec import GridSpec
from PIL import Image
from sklearn.metrics import confusion_matrix

from landcover_pipeline.constants import (
    ASSET_DIR,
    CLASS_LABELS,
    CLASS_NAMES,
    CROPLAND_CLASS_LABELS,
    CROPLAND_CLASS_NAMES,
    RESULT_ROOT,
)
from landcover_pipeline.io_paths import resolve_year_assets
from landcover_pipeline.year_run import train_random_forest

warnings.filterwarnings("ignore")

OUT_ALL = "summary_confusion_normalized_all_classes.png"
OUT_CROP = "summary_confusion_normalized_cropland.png"
OUT_ALL_4ROWS = "summary_confusion_normalized_all_classes_4rows.png"
OUT_CROP_4ROWS = "summary_confusion_normalized_cropland_4rows.png"

# ISO A4 in inches
A4_W_IN = 210 / 25.4
A4_H_IN = 297 / 25.4

# Short tick labels so A4 cells keep large numbers
CLASS_LABELS_SHORT = ["NV", "BR", "WS", "BU", "AG"]
CROPLAND_LABELS_SHORT = ["NonCrop", "Crop"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Monta painéis das matrizes de confusão normalizadas por ano."
    )
    parser.add_argument("--result-dir", type=Path, default=RESULT_ROOT)
    parser.add_argument("--asset-dir", type=Path, default=ASSET_DIR)
    parser.add_argument("--from-year", type=int, default=2015)
    parser.add_argument("--to-year", type=int, default=2024)
    parser.add_argument("--years", type=int, nargs="*", default=None)
    parser.add_argument("--dpi", type=int, default=300)
    parser.add_argument(
        "--skip-collage",
        action="store_true",
        help="Só gera os painéis A4 4 linhas (não regenera os collages PNG).",
    )
    return parser.parse_args()


def years_to_plot(args: argparse.Namespace) -> list[int]:
    if args.years:
        return sorted(set(args.years))
    return list(range(args.from_year, args.to_year + 1))


def discover_years_with_cm(result_dir: Path, product_tag: str, years: list[int]) -> list[int]:
    found: list[int] = []
    for year in years:
        path = (
            result_dir
            / str(year)
            / f"Confusion_Matrix_Normalized_{product_tag}_{year}.png"
        )
        if path.is_file():
            found.append(year)
    return found


def _trim_whitespace(arr: np.ndarray, threshold: int = 250) -> np.ndarray:
    if arr.ndim == 3:
        mask = np.any(arr < threshold, axis=2)
    else:
        mask = arr < threshold
    rows = np.where(mask.any(axis=1))[0]
    cols = np.where(mask.any(axis=0))[0]
    if rows.size == 0 or cols.size == 0:
        return arr
    return arr[rows[0] : rows[-1] + 1, cols[0] : cols[-1] + 1]


def load_cm_png(path: Path) -> np.ndarray:
    img = np.asarray(Image.open(path).convert("RGB"))
    return _trim_whitespace(img)


def build_panel_collage(
    years: list[int],
    result_dir: Path,
    product_tag: str,
    output_png: Path,
    *,
    title: str,
    dpi: int,
) -> Path | None:
    """Original compact collage from existing per-year PNGs."""
    images: list[tuple[int, np.ndarray]] = []
    for year in years:
        path = (
            result_dir
            / str(year)
            / f"Confusion_Matrix_Normalized_{product_tag}_{year}.png"
        )
        if not path.is_file():
            print(f"  WARNING — ausente: {path.name}", flush=True)
            continue
        images.append((year, load_cm_png(path)))

    if not images:
        print(f"  Nenhum PNG encontrado para {product_tag}.", flush=True)
        return None

    n = len(images)
    ncols = 5 if n >= 5 else n
    nrows = int(np.ceil(n / ncols))

    fig_w = 3.6 * ncols
    fig_h = 3.4 * nrows + 0.6
    fig, axes = plt.subplots(nrows, ncols, figsize=(fig_w, fig_h))
    axes_flat = np.atleast_1d(axes).ravel()

    for ax in axes_flat:
        ax.axis("off")

    for ax, (year, img) in zip(axes_flat, images):
        ax.imshow(img)
        ax.set_title(str(year), fontsize=12, fontweight="bold", pad=4)
        ax.axis("off")

    fig.suptitle(title, fontsize=16, fontweight="bold", y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    output_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_png, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return output_png


def compute_cm_norm(
    year: int,
    asset_dir: Path,
    result_dir: Path,
    *,
    binary_cropland: bool,
) -> np.ndarray | None:
    """
    Same hold-out CM as the pipeline (normalized by true class).
    Caches to outputs/results/{year}/ so A4 panels can be regenerated without retraining.
    """
    tag = "Cropland" if binary_cropland else "AllClasses"
    cache = result_dir / str(year) / f"Confusion_Matrix_Normalized_{tag}_{year}.csv"
    if cache.is_file():
        print(f"  {year}: cache {cache.name}", flush=True)
        return np.loadtxt(cache, delimiter=",")

    try:
        assets = resolve_year_assets(year, asset_dir)
    except FileNotFoundError as exc:
        print(f"  WARNING — {year}: {exc}", flush=True)
        return None

    print(f"  {year}: treino RF para matriz...", flush=True)
    if binary_cropland:
        _, y_test, y_pred = train_random_forest(
            assets.points_csv,
            assets.feature_names,
            rf_n_jobs=-1,
            binary_cropland=True,
        )
        labels = CROPLAND_CLASS_LABELS
    else:
        _, y_test, y_pred = train_random_forest(
            assets.points_csv,
            assets.feature_names,
            rf_n_jobs=-1,
        )
        labels = CLASS_LABELS

    cm = confusion_matrix(y_test, y_pred, labels=labels, normalize="true")
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savetxt(cache, cm, delimiter=",", fmt="%.8f")
    return cm


def _row_groups(n: int, nrows: int = 4) -> list[int]:
    """Distribute n items across nrows as evenly as possible (e.g. 10 → 3,3,2,2)."""
    base, rem = divmod(n, nrows)
    return [base + (1 if i < rem else 0) for i in range(nrows)]


def build_panel_a4_4rows(
    years: list[int],
    asset_dir: Path,
    result_dir: Path,
    output_png: Path,
    *,
    title: str,
    dpi: int,
    binary_cropland: bool,
) -> Path | None:
    """
    Exact A4 landscape, 4×3 equal cells, large annotations for print at 100%.
    """
    tick_labels = CROPLAND_LABELS_SHORT if binary_cropland else CLASS_LABELS_SHORT
    matrices: list[tuple[int, np.ndarray]] = []
    for year in years:
        cm = compute_cm_norm(
            year, asset_dir, result_dir, binary_cropland=binary_cropland
        )
        if cm is not None:
            matrices.append((year, cm))

    if not matrices:
        print("  Nenhuma matriz computada.", flush=True)
        return None

    n_cls = len(tick_labels)
    nrows, ncols = 4, 3
    title_fs = 13
    annot_fs = title_fs  # same size as year labels
    tick_fs = 11

    fig = plt.figure(figsize=(A4_H_IN, A4_W_IN), dpi=dpi)
    # Leave room on the right for colorbar + readable tick numbers
    gs = GridSpec(
        nrows,
        ncols,
        figure=fig,
        left=0.035,
        right=0.86,
        top=0.93,
        bottom=0.055,
        wspace=0.22,
        hspace=0.32,
    )
    last_im = None

    for slot in range(nrows * ncols):
        ax = fig.add_subplot(gs[slot // ncols, slot % ncols])
        if slot >= len(matrices):
            ax.axis("off")
            continue

        year, cm = matrices[slot]
        last_im = ax.imshow(
            cm,
            cmap="Blues",
            vmin=0.0,
            vmax=1.0,
            aspect="auto",
            interpolation="nearest",
        )
        for i in range(n_cls):
            for j in range(n_cls):
                val = float(cm[i, j])
                ax.text(
                    j,
                    i,
                    f"{val:.2f}",
                    ha="center",
                    va="center",
                    fontsize=annot_fs,
                    fontweight="bold",
                    color="white" if val >= 0.55 else "black",
                )

        r, c = divmod(slot, ncols)
        ax.set_yticks(range(n_cls), tick_labels if c == 0 else [], fontsize=tick_fs)
        ax.set_xticks(range(n_cls), tick_labels, fontsize=tick_fs)
        ax.set_title(str(year), fontsize=title_fs, fontweight="bold", pad=2)
        ax.tick_params(length=0, pad=1)
        ax.set_xlim(-0.5, n_cls - 0.5)
        ax.set_ylim(n_cls - 0.5, -0.5)

    if last_im is not None:
        # Dedicated axes so colorbar numbers are not clipped
        cax = fig.add_axes([0.90, 0.08, 0.028, 0.80])
        cb = fig.colorbar(last_im, cax=cax)
        cb.set_ticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
        cb.ax.tick_params(labelsize=14, length=4, width=1.0, pad=4)
        for label in cb.ax.get_yticklabels():
            label.set_fontsize(14)
            label.set_fontweight("bold")

    fig.suptitle(title, fontsize=14, fontweight="bold", y=0.975)
    if not binary_cropland:
        fig.text(
            0.5,
            0.012,
            "NV=Natural Veg · BR=Bare/Rocky · WS=Water/Snow · BU=Built-up · AG=Agriculture",
            ha="center",
            va="bottom",
            fontsize=8,
            color="#333333",
        )
    output_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_png, dpi=dpi)
    plt.close(fig)
    return output_png


def main() -> None:
    args = parse_args()
    result_dir = args.result_dir.resolve()
    asset_dir = args.asset_dir.resolve()
    years = years_to_plot(args)

    years_all = discover_years_with_cm(result_dir, "AllClasses", years)
    years_crop = discover_years_with_cm(result_dir, "Cropland", years)
    years_all_rf = years_all or years
    years_crop_rf = years_crop or years

    if not args.skip_collage:
        print("Painel collage — AllClasses", flush=True)
        out = build_panel_collage(
            years_all,
            result_dir,
            "AllClasses",
            result_dir / OUT_ALL,
            title="Normalized Confusion Matrices — 5 Classes",
            dpi=min(args.dpi, 200),
        )
        if out:
            print(f"  Salvo: {out}", flush=True)

        print("Painel collage — Cropland", flush=True)
        out = build_panel_collage(
            years_crop,
            result_dir,
            "Cropland",
            result_dir / OUT_CROP,
            title="Normalized Confusion Matrices — Cropland Binary",
            dpi=min(args.dpi, 200),
        )
        if out:
            print(f"  Salvo: {out}", flush=True)

    print("Painel A4 4 linhas — AllClasses (números grandes)", flush=True)
    out = build_panel_a4_4rows(
        years_all_rf,
        asset_dir,
        result_dir,
        result_dir / OUT_ALL_4ROWS,
        title="Normalized Confusion Matrices - 5 Classes",
        dpi=args.dpi,
        binary_cropland=False,
    )
    if out:
        print(f"  Salvo: {out}", flush=True)

    print("Painel A4 4 linhas — Cropland (números grandes)", flush=True)
    out = build_panel_a4_4rows(
        years_crop_rf,
        asset_dir,
        result_dir,
        result_dir / OUT_CROP_4ROWS,
        title="Normalized Confusion Matrices - Cropland",
        dpi=args.dpi,
        binary_cropland=True,
    )
    if out:
        print(f"  Salvo: {out}", flush=True)


if __name__ == "__main__":
    main()
