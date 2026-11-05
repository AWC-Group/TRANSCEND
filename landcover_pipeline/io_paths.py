"""
Resolve input files for one calendar year.

All HLS inputs are read from the **root** of `asset/` only:
  - HLS_Points_{year}.csv
  - HLS_Image_{year}_Tile_*.tif

`resolve_year_assets()` is the single entry point used before `run_year()`.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import rasterio

from .constants import (
    ALL_FEATURES,
    ASSET_DIR,
    FEATURES_V18,
    POINT_META_COLUMNS,
)


@dataclass(frozen=True)
class YearAssets:
    """Paths and feature list for one year."""

    year: int
    points_csv: Path
    tile_paths: list[Path]
    feature_names: list[str]


def _asset_root(asset_dir: Path | None) -> Path:
    return (asset_dir or ASSET_DIR).resolve()


def find_tile_images(year: int, asset_dir: Path | None = None) -> list[Path]:
    """List HLS classification tiles for `year` in asset root (no subfolders)."""
    root = _asset_root(asset_dir)
    return sorted(root.glob(f"*HLS_Image_{year}_Tile_*.tif"))


def find_points_csv(year: int, asset_dir: Path | None = None) -> Path:
    """Path to training points CSV for `year` in asset root."""
    root = _asset_root(asset_dir)
    path = root / f"HLS_Points_{year}.csv"
    if not path.is_file():
        raise FileNotFoundError(
            f"File not found: {path}\n"
            f"Place HLS_Points_{year}.csv in the asset/ root "
            f"(alongside *HLS_Image_{year}_Tile_*.tif)."
        )
    return path


def resolve_feature_names(tile_path: Path, points_csv: Path) -> list[str]:
    """
    Band order for pixel-wise prediction must match GeoTIFF band order.

    Uses ALL_FEATURES (24), FEATURES_V18 (18), or CSV columns if band count matches.
    """
    with rasterio.open(tile_path) as src:
        n_bands = src.count

    if n_bands == len(ALL_FEATURES):
        return list(ALL_FEATURES)
    if n_bands == len(FEATURES_V18):
        return list(FEATURES_V18)

    header = pd.read_csv(points_csv, nrows=0).columns.tolist()
    from_csv = [c for c in header if c not in POINT_META_COLUMNS]
    if len(from_csv) == n_bands:
        return from_csv

    raise ValueError(
        f"Tile band count ({n_bands}) does not match known feature lists "
        f"({len(ALL_FEATURES)} or {len(FEATURES_V18)}) or CSV columns ({len(from_csv)}). "
        f"Tile: {tile_path}"
    )


def resolve_year_assets(year: int, asset_dir: Path | None = None) -> YearAssets:
    """
    Load CSV + tile list for `year` and infer the feature column order.

    If no tiles exist, returns empty tile_paths (metrics-only run still possible).
    """
    root = _asset_root(asset_dir)
    points_csv = find_points_csv(year, root)
    tiles = find_tile_images(year, root)

    if not tiles:
        header = pd.read_csv(points_csv, nrows=0).columns.tolist()
        features = [c for c in header if c not in POINT_META_COLUMNS]
        if not features:
            raise ValueError(f"No feature columns in {points_csv}")
        return YearAssets(year, points_csv, [], features)

    features = resolve_feature_names(tiles[0], points_csv)
    missing = [f for f in features if f not in pd.read_csv(points_csv, nrows=0).columns]
    if missing:
        raise ValueError(
            f"Missing columns in {points_csv.name}: {missing}. "
            "The CSV in asset/ root must match the tile feature set."
        )
    return YearAssets(year, points_csv, tiles, features)


def year_output_dir(year: int, result_root: Path) -> Path:
    """Create and return outputs/results/{year}/."""
    out = result_root / str(year)
    out.mkdir(parents=True, exist_ok=True)
    return out
