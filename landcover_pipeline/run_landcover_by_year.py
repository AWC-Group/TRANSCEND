#!/usr/bin/env python
"""
CLI entry point: run the land-cover pipeline for one or many years.

Pipeline layout
---------------
  landcover_pipeline/run_landcover_by_year.py  (this file — parse args, dispatch)
    → year_run.run_year()                     (one year end-to-end)
    → parallel.py                             (optional: one process per year)
    → io_paths.py                             (find asset/HLS_Points_{y}.csv and tiles)
    → constants.py                            (paths, classes, RF settings)

Inputs (asset/ root only):
  HLS_Points_{year}.csv
  HLS_Image_{year}_Tile_*.tif
  Desaguadero_Mauri_Caplina_basin.shp  (required for basin-clipped GeoTIFFs)

Those CSV files and tiles are produced upstream:
  1. Collect samples in
     https://ee-christhianscunha.projects.earthengine.app/view/transcend-samplecollector
     and export the points as an Earth Engine asset.
  2. Paste that asset path into cropPoints in
     1_First_Derivable/Titicaca-new/HLS_Seasonal_Extract_Export.js
     That script samples the 24 predictors and exports HLS_Points_{year}.csv
     plus HLS_Image_{year}_Tile_*.tif.
  3. Copy both into Titicaca-new/asset/ and run this script.

Outputs:
  Monitoring Toolbox/outputs/results/{year}/  — metrics, basin TIFs, optional PNG maps

Examples:
  python run_landcover_by_year.py --year 2025
  python run_landcover_by_year.py --from-year 2024 --to-year 2025
  python run_landcover_by_year.py --from-year 2024 --to-year 2025 --workers 2
  python run_landcover_by_year.py --year 2025 --metrics-only
  python run_landcover_by_year.py --from-year 2015 --to-year 2016 --maps-only
"""
from __future__ import annotations

import sys
from pathlib import Path

# This script lives inside the package folder. The toolbox directory has to be
# on sys.path so `import landcover_pipeline` resolves to this folder.
_TOOLBOX_ROOT = Path(__file__).resolve().parent.parent
if str(_TOOLBOX_ROOT) not in sys.path:
    sys.path.insert(0, str(_TOOLBOX_ROOT))

import argparse
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed

from landcover_pipeline.constants import ASSET_DIR, RESULT_ROOT
from landcover_pipeline.parallel import (
    YearJob,
    default_worker_count,
    execute_year_job,
    rf_jobs_per_worker,
)
from landcover_pipeline.year_run import run_year, write_comparison_maps_from_existing

warnings.filterwarnings("ignore")


def parse_args() -> argparse.Namespace:
    """Define command-line flags (--year, --from-year, --workers, etc.)."""
    p = argparse.ArgumentParser(description="Classificação HLS por ano (Random Forest, 5 classes).")
    p.add_argument("--year", type=int, help="Ano único (ex.: 2025)")
    p.add_argument("--from-year", type=int, default=2015, help="Primeiro ano do intervalo")
    p.add_argument("--to-year", type=int, default=2025, help="Último ano do intervalo")
    p.add_argument("--asset-dir", type=Path, default=ASSET_DIR, help="Pasta com tiles e/ou CSVs")
    p.add_argument("--result-dir", type=Path, default=RESULT_ROOT, help="Pasta raiz de resultados")
    p.add_argument(
        "--metrics-only",
        action="store_true",
        help="Só treina modelo e salva métricas/planilhas/gráficos de pontos (sem tiles)",
    )
    p.add_argument(
        "--maps-only",
        action="store_true",
        help=(
            "Só regenera Comparison_RGB_vs_*.png (e Cropland_Map se faltar) "
            "a partir dos GeoTIFFs já existentes em outputs/results/{year}/"
        ),
    )
    p.add_argument(
        "--workers",
        "-j",
        type=int,
        default=None,
        help="Processos em paralelo (um ano por processo). Padrão: min(anos, CPUs) se >1 ano; 1 se um só ano.",
    )
    p.add_argument(
        "--sequential",
        action="store_true",
        help="Força execução ano a ano (equivalente a --workers 1).",
    )
    p.add_argument(
        "--rf-jobs",
        type=int,
        default=None,
        help="Threads do Random Forest por processo (padrão: reparte CPUs entre workers).",
    )
    return p.parse_args()


def years_to_run(args: argparse.Namespace) -> list[int]:
    """Single --year or inclusive range --from-year .. --to-year."""
    if args.year is not None:
        return [args.year]
    return list(range(args.from_year, args.to_year + 1))


def resolve_workers(args: argparse.Namespace, num_years: int) -> int:
    """How many parallel processes to use."""
    if args.sequential:
        return 1
    if args.workers is not None:
        return max(1, args.workers)
    return default_worker_count(num_years)


def run_sequential(
    years: list[int],
    asset_dir: Path,
    result_dir: Path,
    skip_tiles: bool,
    rf_n_jobs: int,
) -> list[tuple[int, str | None]]:
    """Process each year in the main process (easier to debug)."""
    outcomes: list[tuple[int, str | None]] = []
    for year in years:
        try:
            run_year(
                year,
                asset_dir=asset_dir,
                result_root=result_dir,
                skip_tiles=skip_tiles,
                rf_n_jobs=rf_n_jobs,
            )
            outcomes.append((year, None))
        except FileNotFoundError as exc:
            outcomes.append((year, str(exc)))
            print(f"WARNING — year {year} skipped: {exc}")
        except Exception as exc:
            outcomes.append((year, f"{type(exc).__name__}: {exc}"))
            print(f"ERROR — year {year}: {exc}")
    return outcomes


def run_parallel(
    years: list[int],
    asset_dir: Path,
    result_dir: Path,
    skip_tiles: bool,
    workers: int,
    rf_n_jobs: int,
) -> list[tuple[int, str | None]]:
    """One subprocess per year via ProcessPoolExecutor."""
    jobs = [
        YearJob(
            year=y,
            asset_dir=str(asset_dir.resolve()),
            result_root=str(result_dir.resolve()),
            skip_tiles=skip_tiles,
            rf_n_jobs=rf_n_jobs,
        )
        for y in years
    ]
    outcomes: list[tuple[int, str | None]] = []
    print(f"Parallel: {workers} worker(s), RF n_jobs={rf_n_jobs} per year, {len(years)} year(s).")

    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(execute_year_job, job): job.year for job in jobs}
        for future in as_completed(futures):
            year = futures[future]
            try:
                y, err = future.result()
                outcomes.append((y, err))
                if err:
                    print(f"WARNING — year {y}: {err}")
                else:
                    print(f"OK — year {y} completed.")
            except Exception as exc:
                outcomes.append((year, f"{type(exc).__name__}: {exc}"))
                print(f"ERROR — year {year}: {exc}")

    return outcomes


def main() -> None:
    args = parse_args()
    if args.metrics_only and args.maps_only:
        raise SystemExit("Use only one of --metrics-only or --maps-only.")

    years = years_to_run(args)

    if args.maps_only:
        outcomes: list[tuple[int, str | None]] = []
        for year in years:
            try:
                write_comparison_maps_from_existing(year, result_root=args.result_dir)
                outcomes.append((year, None))
            except FileNotFoundError as exc:
                outcomes.append((year, str(exc)))
                print(f"WARNING — year {year} skipped: {exc}")
            except Exception as exc:
                outcomes.append((year, f"{type(exc).__name__}: {exc}"))
                print(f"ERROR — year {year}: {exc}")
        failed = [(y, e) for y, e in outcomes if e]
        if failed:
            print("\nYears not processed or failed:")
            for year, msg in sorted(failed):
                print(f"  - {year}: {msg}")
        return

    workers = resolve_workers(args, len(years))
    rf_n_jobs = rf_jobs_per_worker(workers, args.rf_jobs)

    if workers == 1:
        outcomes = run_sequential(
            years,
            args.asset_dir,
            args.result_dir,
            args.metrics_only,
            rf_n_jobs,
        )
    else:
        outcomes = run_parallel(
            years,
            args.asset_dir,
            args.result_dir,
            args.metrics_only,
            workers,
            rf_n_jobs,
        )

    failed = [(y, e) for y, e in outcomes if e]
    if failed:
        print("\nYears not processed or failed:")
        for year, msg in sorted(failed):
            print(f"  - {year}: {msg}")


if __name__ == "__main__":
    main()
