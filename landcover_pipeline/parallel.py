"""
Run multiple years in parallel (one OS process per year).

Used by run_landcover_by_year.py when --workers > 1.
Each worker calls run_year() independently; outputs go to separate outputs/results/{year}/ folders.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class YearJob:
    """Pickle-friendly job payload for ProcessPoolExecutor (paths as strings)."""

    year: int
    asset_dir: str
    result_root: str
    skip_tiles: bool
    rf_n_jobs: int


def default_worker_count(num_years: int) -> int:
    """Parallel years capped by CPU count when more than one year is requested."""
    if num_years <= 1:
        return 1
    cpus = os.cpu_count() or 4
    return min(num_years, cpus)


def rf_jobs_per_worker(worker_count: int, rf_jobs_override: int | None = None) -> int:
    """
    Avoid oversubscribing CPUs: split threads across parallel year processes.

    Single-process run uses n_jobs=-1 (all cores). Multi-process uses cpus // workers.
    """
    if rf_jobs_override is not None:
        return rf_jobs_override
    if worker_count <= 1:
        return -1
    cpus = os.cpu_count() or 4
    return max(1, cpus // worker_count)


def execute_year_job(job: YearJob) -> tuple[int, str | None]:
    """
    Worker entry point: run full pipeline for one year.

    Returns (year, None) on success or (year, error_message) on failure.
    """
    from landcover_pipeline.year_run import run_year

    try:
        run_year(
            job.year,
            asset_dir=Path(job.asset_dir),
            result_root=Path(job.result_root),
            skip_tiles=job.skip_tiles,
            rf_n_jobs=job.rf_n_jobs,
        )
        return job.year, None
    except FileNotFoundError as exc:
        return job.year, str(exc)
    except Exception as exc:
        return job.year, f"{type(exc).__name__}: {exc}"
