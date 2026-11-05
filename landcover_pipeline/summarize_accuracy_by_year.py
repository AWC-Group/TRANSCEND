#!/usr/bin/env python
"""
Build summary tables of model accuracy across years.

Reads per-year outputs from outputs/results/{year}/:
  - Classification_Metrics_precision_recall_f1_support_AllClasses_{year}.csv
  - Classification_Metrics_precision_recall_f1_support_Cropland_{year}.csv

Writes:
  - outputs/results/summary_accuracy_all_classes.csv
  - outputs/results/summary_accuracy_cropland.csv
  - outputs/results/summary_accuracy_all_classes.png
  - outputs/results/summary_accuracy_cropland.png

Examples:
  python summarize_accuracy_by_year.py
  python summarize_accuracy_by_year.py --from-year 2015 --to-year 2024
  python summarize_accuracy_by_year.py --years 2022 2023 2024
"""
from __future__ import annotations

import sys
from pathlib import Path

_TOOLBOX_ROOT = Path(__file__).resolve().parent.parent
if str(_TOOLBOX_ROOT) not in sys.path:
    sys.path.insert(0, str(_TOOLBOX_ROOT))

import argparse
import re

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from landcover_pipeline.constants import (
    CLASS_COLORS_HEX,
    CLASS_NAMES,
    CROPLAND_CLASS_NAMES,
    CROPLAND_MAP_COLORS,
    RESULT_ROOT,
)

SUMMARY_CLASSES_CSV = "summary_accuracy_all_classes.csv"
SUMMARY_CROPLAND_CSV = "summary_accuracy_cropland.csv"
SUMMARY_CLASSES_PNG = "summary_accuracy_all_classes.png"
SUMMARY_CROPLAND_PNG = "summary_accuracy_cropland.png"

AGGREGATE_ROWS = {"macro avg", "weighted avg", "accuracy"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Consolida acurácia geral e por classe para todos os anos."
    )
    parser.add_argument(
        "--result-dir",
        type=Path,
        default=RESULT_ROOT,
        help="Pasta raiz com subpastas por ano (padrão: outputs/results/)",
    )
    parser.add_argument(
        "--from-year",
        type=int,
        default=None,
        help="Primeiro ano do intervalo (inclusivo)",
    )
    parser.add_argument(
        "--to-year",
        type=int,
        default=None,
        help="Último ano do intervalo (inclusivo)",
    )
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


def metrics_csv_path(year: int, result_dir: Path, product_tag: str) -> Path:
    return (
        result_dir
        / str(year)
        / f"Classification_Metrics_precision_recall_f1_support_{product_tag}_{year}.csv"
    )


def parse_report_txt(year: int, result_dir: Path, product_tag: str) -> pd.DataFrame | None:
    """Fallback when only the TXT report exists (older runs)."""
    txt_path = (
        result_dir
        / str(year)
        / f"Overall_Accuracy_and_Classification_Report_{product_tag}_{year}.txt"
    )
    if not txt_path.is_file():
        return None

    text = txt_path.read_text(encoding="utf-8")
    overall_match = re.search(r"Overall Accuracy:\s*([\d.]+)%", text)
    if not overall_match:
        return None

    rows: list[dict[str, object]] = []
    for line in text.splitlines():
        match = re.match(
            r"^\s*([A-Za-z][\w /-]+?)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s*$",
            line,
        )
        if not match:
            continue
        class_name = match.group(1).strip()
        if class_name in {"accuracy", "macro avg", "weighted avg"}:
            continue
        rows.append(
            {
                "year": year,
                "class": class_name,
                "precision": float(match.group(2)),
                "recall": float(match.group(3)),
                "f1-score": float(match.group(4)),
                "support": float(match.group(5)),
            }
        )

    if not rows:
        return None

    df = pd.DataFrame(rows)
    df = pd.concat(
        [
            df,
            pd.DataFrame(
                [
                    {
                        "year": year,
                        "class": "accuracy",
                        "precision": pd.NA,
                        "recall": pd.NA,
                        "f1-score": float(overall_match.group(1)) / 100.0,
                        "support": pd.NA,
                    }
                ]
            ),
        ],
        ignore_index=True,
    )
    return df


def load_year_metrics(year: int, result_dir: Path, product_tag: str) -> pd.DataFrame | None:
    csv_path = metrics_csv_path(year, result_dir, product_tag)
    if csv_path.is_file():
        return pd.read_csv(csv_path)
    return parse_report_txt(year, result_dir, product_tag)


def overall_accuracy(df: pd.DataFrame) -> float | None:
    acc_row = df.loc[df["class"] == "accuracy", "f1-score"]
    if not acc_row.empty and pd.notna(acc_row.iloc[0]):
        return float(acc_row.iloc[0])

    oa_path_value = df.loc[df["class"] == "accuracy", "precision"]
    if not oa_path_value.empty and pd.notna(oa_path_value.iloc[0]):
        return float(oa_path_value.iloc[0])

    return None


def build_summary_table(
    years: list[int],
    result_dir: Path,
    product_tag: str,
    class_names: list[str],
) -> pd.DataFrame:
    summary_rows: list[dict[str, object]] = []

    for year in years:
        metrics = load_year_metrics(year, result_dir, product_tag)
        if metrics is None:
            print(f"WARNING — métricas não encontradas para {product_tag} / {year}")
            continue

        row: dict[str, object] = {"year": year}
        row["overall_accuracy"] = overall_accuracy(metrics)

        class_metrics = metrics[~metrics["class"].isin(AGGREGATE_ROWS)].copy()
        for class_name in class_names:
            class_row = class_metrics.loc[class_metrics["class"] == class_name]
            if class_row.empty:
                row[f"{class_name}_precision"] = pd.NA
                row[f"{class_name}_recall"] = pd.NA
                row[f"{class_name}_f1"] = pd.NA
                row[f"{class_name}_support"] = pd.NA
                continue

            values = class_row.iloc[0]
            row[f"{class_name}_precision"] = values["precision"]
            row[f"{class_name}_recall"] = values["recall"]
            row[f"{class_name}_f1"] = values["f1-score"]
            row[f"{class_name}_support"] = values["support"]

        summary_rows.append(row)

    if not summary_rows:
        return pd.DataFrame()

    summary = pd.DataFrame(summary_rows).sort_values("year").reset_index(drop=True)

    pct_cols = ["overall_accuracy"] + [
        col
        for col in summary.columns
        if col.endswith(("_precision", "_recall", "_f1"))
    ]
    for col in pct_cols:
        if col in summary.columns:
            summary[col] = summary[col].astype(float) * 100.0

    return summary


def format_for_display(df: pd.DataFrame) -> pd.DataFrame:
    display = df.copy()
    for col in display.columns:
        if col == "year" or col.endswith("_support"):
            continue
        display[col] = display[col].map(
            lambda value: f"{value:.2f}%" if pd.notna(value) else ""
        )
    return display


def plot_accuracy_by_year(
    df: pd.DataFrame,
    *,
    class_names: list[str],
    colors: list[str] | tuple[str, ...],
    output_png: Path,
    title: str,
) -> Path:
    """
    Grouped bars = F1-score (%) per class by year.
    Black line = overall accuracy (%).
    """
    years = df["year"].astype(int).tolist()
    series: list[tuple[str, np.ndarray, str]] = []
    for name, color in zip(class_names, colors):
        col = f"{name}_f1"
        if col not in df.columns:
            continue
        series.append((name, df[col].astype(float).to_numpy(), color))

    n_groups = len(years)
    n_series = len(series)
    if n_series == 0:
        raise ValueError("Nenhuma coluna *_f1 encontrada para plotar.")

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
            label=f"{name} (F1)",
        )

    if "overall_accuracy" in df.columns:
        oa = df["overall_accuracy"].astype(float).to_numpy()
        ax.plot(
            x,
            oa,
            color="black",
            marker="D",
            linewidth=2.0,
            markersize=6,
            label="Overall Accuracy",
            zorder=5,
        )

    ax.set_xlabel("Year", fontsize=12)
    ax.set_ylabel("Score (%)", fontsize=12)
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([str(y) for y in years])
    ax.set_ylim(0, 105)
    ax.grid(True, axis="y", linestyle="--", linewidth=0.6, alpha=0.6)
    ax.set_axisbelow(True)
    ax.legend(
        loc="upper left",
        bbox_to_anchor=(1.02, 1.0),
        borderaxespad=0.0,
        frameon=True,
        fontsize=9,
    )
    fig.tight_layout()
    fig.savefig(output_png, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return output_png


def main() -> None:
    args = parse_args()
    result_dir = args.result_dir.resolve()
    if not result_dir.is_dir():
        raise FileNotFoundError(f"Pasta de resultados não encontrada: {result_dir}")

    available_years = discover_years(result_dir)
    years = filter_years(
        available_years,
        years=args.years,
        from_year=args.from_year,
        to_year=args.to_year,
    )

    if not years:
        raise SystemExit(
            f"Nenhum ano encontrado em {result_dir}. "
            "Execute o pipeline antes ou ajuste --years / --from-year / --to-year."
        )

    all_classes = build_summary_table(years, result_dir, "AllClasses", CLASS_NAMES)
    cropland = build_summary_table(years, result_dir, "Cropland", CROPLAND_CLASS_NAMES)

    if all_classes.empty and cropland.empty:
        raise SystemExit("Nenhuma métrica foi carregada para os anos solicitados.")

    all_classes_path = result_dir / SUMMARY_CLASSES_CSV
    cropland_path = result_dir / SUMMARY_CROPLAND_CSV

    if not all_classes.empty:
        all_classes.to_csv(all_classes_path, index=False, float_format="%.4f")
        all_classes_png = result_dir / SUMMARY_CLASSES_PNG
        plot_accuracy_by_year(
            all_classes,
            class_names=CLASS_NAMES,
            colors=CLASS_COLORS_HEX,
            output_png=all_classes_png,
            title="Classification accuracy — 5 classes (F1 + Overall)",
        )
    if not cropland.empty:
        cropland.to_csv(cropland_path, index=False, float_format="%.4f")
        cropland_png = result_dir / SUMMARY_CROPLAND_PNG
        plot_accuracy_by_year(
            cropland,
            class_names=CROPLAND_CLASS_NAMES,
            colors=CROPLAND_MAP_COLORS,
            output_png=cropland_png,
            title="Classification accuracy — Cropland binary (F1 + Overall)",
        )

    print(f"\nAnos processados: {years}")
    print(f"Pasta de resultados: {result_dir}\n")

    if not all_classes.empty:
        print("=" * 80)
        print("Resumo — 5 classes")
        print("=" * 80)
        print(format_for_display(all_classes).to_string(index=False))
        print(f"\nSalvo em: {all_classes_path}")
        print(f"Gráfico: {result_dir / SUMMARY_CLASSES_PNG}")

    if not cropland.empty:
        print("\n" + "=" * 80)
        print("Resumo — Cropland binário")
        print("=" * 80)
        print(format_for_display(cropland).to_string(index=False))
        print(f"\nSalvo em: {cropland_path}")
        print(f"Gráfico: {result_dir / SUMMARY_CROPLAND_PNG}")


if __name__ == "__main__":
    main()
