
from __future__ import annotations

import json
import hashlib
import math
import os
import platform
import shutil
import sys
import time
from dataclasses import dataclass, asdict
from pathlib import Path
from importlib.metadata import PackageNotFoundError, version as package_version
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio.features import shapes
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
from shapely.geometry import box, shape
from skimage.color import rgb2lab
from skimage.segmentation import slic

import argparse

RGB_PATH = Path("input_rgb.tif")
MANUAL_ITC_PATH = Path("reference_crowns.gpkg")
DATASET_TAG = ""
SITE_CODE = ""
RESULTS_ROOT = Path("results")
OUT_ROOT = RESULTS_ROOT
EXPERIMENT_ROOT = OUT_ROOT / "experiment"

RUN_ADAPTIVE_SELECTION = True
REUSE_SEARCH_CACHE = True
RANDOM_SEED = 42

EPS = 1e-6
K_NEIGHBORS = 7
TOL = 1e-12
NODATA = -9999.0
ACTIVE_DATASET_SIGNATURE = None

COMPONENTS = [
    "Lmean_n", "Lbmean_n", "CCA_s", "IBAE_s",
    "NBPI_n", "BVI_suit", "PPI_suit",
]
EQUAL_WEIGHTS = np.repeat(1.0 / len(COMPONENTS), len(COMPONENTS))

MAX_SLIC_CANDIDATES_PER_MODE = 4
TOP_N_SLIC_FOR_FINE = 2

SLIC_TARGET_SP_DIAMETERS_M = [
    0.50, 0.60, 0.70, 0.80, 1.00, 1.20, 1.50, 1.80, 2.10, 2.40
]
SLIC_STAGE1_COMPACTNESS = 10.0
SLIC_STAGE1_SIGMA = 1.0
SLIC_TOP_N_STAGE1_SIZES = 4
SLIC_COMPACTNESS_VALUES = [5.0, 10.0, 20.0]
SLIC_SIGMA_VALUES = [0.5, 1.0, 1.5]

SCORING_TILE_ROWS = 2
SCORING_TILE_COLS = 5
SCORING_TILE_COUNT = SCORING_TILE_ROWS * SCORING_TILE_COLS

CALIBRATION_TILE_IDS = (1, 5, 9)
INTERNAL_VALIDATION_TILE_IDS = (3, 7)
FINAL_TEST_TILE_IDS = (2, 4, 6, 8, 10)

if set(CALIBRATION_TILE_IDS) | set(INTERNAL_VALIDATION_TILE_IDS) | set(FINAL_TEST_TILE_IDS) != set(range(1, SCORING_TILE_COUNT + 1)):
    raise RuntimeError("Tile role IDs do not cover exactly all 10 scoring tiles.")
if (
    set(CALIBRATION_TILE_IDS) & set(INTERNAL_VALIDATION_TILE_IDS)
    or set(CALIBRATION_TILE_IDS) & set(FINAL_TEST_TILE_IDS)
    or set(INTERNAL_VALIDATION_TILE_IDS) & set(FINAL_TEST_TILE_IDS)
):
    raise RuntimeError("Tile role IDs overlap.")

LMF_COARSE_FACTORS = [0.60, 0.80, 1.00, 1.20, 1.40, 1.60]
LMF_FINE_HALF_WIDTH = 0.20
LMF_FINE_FACTOR_STEP = 0.05
LMF_FACTOR_MIN = 0.40
LMF_FACTOR_MAX = 1.80
LMF_RADIUS_ROUND_M = 0.05

WEIGHT_BANK_TOTAL = 1_000
WEIGHT_BANK_RANDOM_SEED = RANDOM_SEED + 424_242
WEIGHT_BATCH_SIZE = 32
WEIGHT_SELECTION_PROTOCOL_VERSION = "shared_weight_bank_blocked_calibration_pooled_f1_v4"
WEIGHT_CONVERGENCE_CHECKPOINTS = [1, 100, 250, 500, 750, 1000]
N_WEIGHT_CANDIDATES_COARSE = WEIGHT_BANK_TOTAL
N_WEIGHT_CANDIDATES_FINE = WEIGHT_BANK_TOTAL

SLIC_CACHE_PROTOCOL_VERSION = "lean_npz_components_v2_feature_signature"

SCORING_PROTOCOL_VERSION = "crown_first_tile_background_overlap_safe_v2"
FEATURE_PIPELINE_PROTOCOL_VERSION = "scas_components_rgb_lab_v2"
ROBUST_Q_LOW = 2.0
ROBUST_Q_HIGH = 98.0
RGB_PREPROCESSING_PROTOCOL = "bands_1_2_3_rgb_to_float01_no_explicit_mask_v1"
SCAS_FORMULA_PROTOCOL = (
    "Lmean_n=robust(Lmean);Lbmean_n=robust(knn_mean_Lmean);"
    "NBPI_n=robust(distance_rep_to_boundary/sqrt(area));"
    "PPI=(Lmax-Lmean)/(Lmean+EPS);"
    "IBAE=(Lmean-Lbmean)/(Lmean+EPS);"
    "CCA=(Lmean-Lbmean)/(Lmean-Lmin+EPS);"
    "BVI=mean(abs(Lbmean_i-Lbmean_knn));"
    "signed_norm_CCA_IBAE;BVI_suit=1-BVI_n;PPI_suit=1-PPI_n"
)

def _safe_package_version(name: str) -> str:
    try:
        return package_version(name)
    except PackageNotFoundError:
        return "not-installed"

ENVIRONMENT_VERSIONS = {
    "python": sys.version.split()[0],
    "numpy": _safe_package_version("numpy"),
    "pandas": _safe_package_version("pandas"),
    "geopandas": _safe_package_version("geopandas"),
    "rasterio": _safe_package_version("rasterio"),
    "scipy": _safe_package_version("scipy"),
    "scikit-image": _safe_package_version("scikit-image"),
    "shapely": _safe_package_version("shapely"),
}

_FEATURE_PIPELINE_PAYLOAD = {
    "protocol": FEATURE_PIPELINE_PROTOCOL_VERSION,
    "components": COMPONENTS,
    "k_neighbors": K_NEIGHBORS,
    "robust_q_low": ROBUST_Q_LOW,
    "robust_q_high": ROBUST_Q_HIGH,
    "eps": EPS,
    "nodata_output": NODATA,
    "rgb_preprocessing_protocol": RGB_PREPROCESSING_PROTOCOL,
    "formula_protocol": SCAS_FORMULA_PROTOCOL,
    "scikit_image_version": ENVIRONMENT_VERSIONS["scikit-image"],
}
FEATURE_PIPELINE_SIGNATURE = hashlib.sha256(
    json.dumps(_FEATURE_PIPELINE_PAYLOAD, sort_keys=True).encode("utf-8")
).hexdigest()

SLIC_CACHE_ROOT = (
    OUT_ROOT / "slic_cache_tilecv_pooled_safe"
    / SLIC_CACHE_PROTOCOL_VERSION
    / FEATURE_PIPELINE_SIGNATURE[:16]
)

SELECTION_MODE = "blocked_calibration_pooled"

@dataclass(frozen=True)
class SLICConfig:
    n_segments: int
    compactness: float
    sigma: float
    source: str = "experimental"

    @property
    def config_id(self) -> str:
        c = str(self.compactness).replace(".", "p")
        s = str(self.sigma).replace(".", "p")
        return f"n{self.n_segments}_c{c}_s{s}"

@dataclass
class TilePartition:
    signature: str
    tile_grid: gpd.GeoDataFrame
    calibration_tile_ids: Set[int]
    internal_validation_tile_ids: Set[int]
    final_test_tile_ids: Set[int]
    raster_extent_geometry: object

@dataclass
class TileSample:
    calibration_ids: Set[int]
    internal_validation_ids: Set[int]
    final_test_ids: Set[int]
    median_crown_radius_m: float
    split_signature: str

@dataclass
class CalibrationTileGroup:
    group_id: int
    crown_ids: Set[int]
    tile_ids: Set[int]
    crown_id_list: List[int]

@dataclass
class CrownMembershipIndex:
    primary: np.ndarray
    ambiguous_candidates: Dict[int, Tuple[int, ...]]

@dataclass
class AdaptiveModel:
    slic_config: SLICConfig
    mode: str
    weights: np.ndarray
    radius_factor: float
    radius_m: float
    median_crown_radius_m: float
    calibration_selection_summary: Dict[str, float]
    calibration_summary: Dict[str, float]
    internal_validation_summary: Dict[str, float]
    final_test_summary: Dict[str, float]
    values: np.ndarray
    seed_indices_final: np.ndarray

def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)

def remove_if_exists(path: Path) -> None:
    if path.exists():
        if path.is_dir():
            shutil.rmtree(path)
        else:
            path.unlink()

def write_json(path: Path, obj) -> None:
    ensure_dir(path.parent)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, default=float)

def robust_minmax(values, q_low=ROBUST_Q_LOW, q_high=ROBUST_Q_HIGH):
    x = np.asarray(values, dtype=np.float64)
    out = np.full_like(x, np.nan, dtype=np.float64)
    valid = np.isfinite(x)
    if valid.sum() == 0:
        return out
    lo, hi = np.nanpercentile(x[valid], [q_low, q_high])
    if not np.isfinite(lo) or not np.isfinite(hi) or abs(hi - lo) < EPS:
        out[valid] = 0.0
        return out
    out[valid] = (x[valid] - lo) / (hi - lo)
    out[valid] = np.clip(out[valid], 0, 1)
    return out

def zero_center_signed_norm(values, q_low=ROBUST_Q_LOW, q_high=ROBUST_Q_HIGH):
    x = np.asarray(values, dtype=np.float64)
    out = np.full_like(x, np.nan, dtype=np.float64)
    valid = np.isfinite(x)
    if valid.sum() == 0:
        return out

    xv = x[valid]
    neg = xv[xv < 0]
    pos = xv[xv > 0]

    if len(neg) > 0:
        q_neg = np.nanpercentile(neg, q_low)
        neg_scale = abs(q_neg)
        if neg_scale < EPS:
            neg_scale = abs(np.nanmin(neg)) + EPS
    else:
        neg_scale = 1.0

    if len(pos) > 0:
        q_pos = np.nanpercentile(pos, q_high)
        pos_scale = q_pos
        if pos_scale < EPS:
            pos_scale = np.nanmax(pos) + EPS
    else:
        pos_scale = 1.0

    out_valid = np.full_like(xv, 0.5, dtype=np.float64)
    neg_mask = xv < 0
    pos_mask = xv >= 0
    out_valid[neg_mask] = 0.5 - 0.5 * np.clip(
        np.abs(xv[neg_mask]) / neg_scale, 0, 1
    )
    out_valid[pos_mask] = 0.5 + 0.5 * np.clip(
        xv[pos_mask] / pos_scale, 0, 1
    )
    out[valid] = np.clip(out_valid, 0, 1)
    return out

def rgb_to_float01(rgb, dtype_name):
    rgb = rgb.astype(np.float32)
    finite = np.isfinite(rgb)
    if finite.sum() == 0:
        raise ValueError("The RGB image contains no valid values.")
    max_val = np.nanmax(rgb[finite])
    if np.issubdtype(np.dtype(dtype_name), np.integer):
        if max_val <= 255:
            scale = 255.0
        elif max_val <= 10000:
            scale = 10000.0
        else:
            scale = float(np.iinfo(np.dtype(dtype_name)).max)
    else:
        scale = 1.0 if max_val <= 1.0 else max_val
    return np.clip(rgb / (scale + EPS), 0, 1)

def n_segments_from_equivalent_diameter(area_m2: float, diameter_m: float) -> int:
    sp_area = math.pi * (diameter_m / 2.0) ** 2
    return max(10, int(round(area_m2 / sp_area)))

def equivalent_diameter_from_sp_area(sp_area_m2: float) -> float:
    return float(2.0 * math.sqrt(max(sp_area_m2, 0.0) / math.pi))

def unique_configs(configs: Iterable[SLICConfig]) -> List[SLICConfig]:
    seen = set()
    out = []
    for cfg in configs:
        key = (cfg.n_segments, cfg.compactness, cfg.sigma)
        if key not in seen:
            seen.add(key)
            out.append(cfg)
    return out

def load_inputs():
    global ACTIVE_DATASET_SIGNATURE
    if not RGB_PATH.exists():
        raise FileNotFoundError(f"RGB image not found: {RGB_PATH}")
    if not MANUAL_ITC_PATH.exists():
        raise FileNotFoundError(f"Reference crown polygons not found: {MANUAL_ITC_PATH}")

    with rasterio.open(RGB_PATH) as src:
        raster_crs = src.crs
        bounds = src.bounds
        raster_area = abs(
            (bounds.right - bounds.left) * (bounds.top - bounds.bottom)
        )
        raster_extent = box(bounds.left, bounds.bottom, bounds.right, bounds.top)
        raster_meta = {
            "width": int(src.width),
            "height": int(src.height),
            "count": int(src.count),
            "dtypes": list(src.dtypes),
            "nodata": src.nodata,
            "mask_flags": [[str(flag) for flag in flags] for flags in src.mask_flag_enums],
            "transform": tuple(src.transform),
            "crs": None if src.crs is None else src.crs.to_string(),
        }

    itc = gpd.read_file(MANUAL_ITC_PATH)
    if itc.crs is None:
        raise ValueError("Manuel ITC CRS bilgisi yok.")
    if raster_crs is None:
        raise ValueError("RGB raster CRS bilgisi yok.")
    if itc.crs != raster_crs:
        itc = itc.to_crs(raster_crs)

    itc = itc[itc.geometry.notnull() & ~itc.geometry.is_empty].copy()
    itc["geometry"] = itc.geometry.buffer(0)
    itc = itc[itc.geometry.notnull() & ~itc.geometry.is_empty].copy()
    itc = itc[itc.geometry.geom_type.isin(["Polygon", "MultiPolygon"])].copy()
    itc = itc.reset_index(drop=True)

    if "itc_id" not in itc.columns:
        itc["itc_id"] = np.arange(1, len(itc) + 1, dtype=int)
    else:
        raw_ids = pd.to_numeric(itc["itc_id"], errors="coerce")
        if raw_ids.isna().any() or raw_ids.duplicated().any():
            raise ValueError(
                "Missing or duplicate itc_id values. Each reference crown must have a unique itc_id."
            )
        itc["itc_id"] = raw_ids.astype(int)

    itc["_itc_key"] = np.arange(len(itc), dtype=int)
    itc["_crown_area_m2"] = itc.geometry.area.astype(float)
    itc["_crown_radius_m"] = np.sqrt(itc["_crown_area_m2"] / math.pi)
    itc["_crown_diameter_m"] = 2.0 * itc["_crown_radius_m"]

    sig_payload = {
        "rgb_path": str(RGB_PATH.resolve()),
        "rgb_size": RGB_PATH.stat().st_size,
        "rgb_mtime_ns": RGB_PATH.stat().st_mtime_ns,
        "itc_path": str(MANUAL_ITC_PATH.resolve()),
        "itc_size": MANUAL_ITC_PATH.stat().st_size,
        "itc_mtime_ns": MANUAL_ITC_PATH.stat().st_mtime_ns,
        "n_itc": int(len(itc)),
        "raster_meta": raster_meta,
    }
    dataset_signature = hashlib.sha256(
        json.dumps(sig_payload, sort_keys=True, default=str).encode("utf-8")
    ).hexdigest()
    ACTIVE_DATASET_SIGNATURE = dataset_signature

    return (
        itc, raster_crs, bounds, raster_area,
        raster_extent, dataset_signature,
    )

def _median_radius_for_ids(itc: gpd.GeoDataFrame, ids: Set[int]) -> float:
    vals = itc.loc[
        itc["_itc_key"].isin(ids), "_crown_radius_m"
    ].to_numpy(dtype=float)
    vals = vals[np.isfinite(vals) & (vals > 0)]
    if len(vals) == 0:
        raise ValueError("The median reference crown radius could not be calculated.")
    return float(np.median(vals))

def build_equal_area_tile_grid(raster_extent, crs) -> gpd.GeoDataFrame:
    minx, miny, maxx, maxy = raster_extent.bounds
    dx = (maxx - minx) / float(SCORING_TILE_COLS)
    dy = (maxy - miny) / float(SCORING_TILE_ROWS)
    if dx <= 0 or dy <= 0:
        raise ValueError("Invalid raster extent; the spatial tile grid could not be constructed.")

    cal = set(map(int, CALIBRATION_TILE_IDS))
    val = set(map(int, INTERNAL_VALIDATION_TILE_IDS))
    test = set(map(int, FINAL_TEST_TILE_IDS))

    rows = []
    for r in range(SCORING_TILE_ROWS):
        y_top = maxy - r * dy
        y_bottom = maxy - (r + 1) * dy
        for c in range(SCORING_TILE_COLS):
            x_left = minx + c * dx
            x_right = minx + (c + 1) * dx
            tile_id = r * SCORING_TILE_COLS + c + 1
            if tile_id in cal:
                role = "calibration"
            elif tile_id in val:
                role = "internal_validation"
            elif tile_id in test:
                role = "final_test"
            else:
                raise RuntimeError(f"Tile {tile_id} has no assigned role.")
            rows.append({
                "tile_id": int(tile_id),
                "row": int(r),
                "col": int(c),
                "role": role,
                "development": role in {"calibration", "internal_validation"},
                "geometry": box(x_left, y_bottom, x_right, y_top),
            })

    grid = gpd.GeoDataFrame(rows, crs=crs)
    if len(grid) != SCORING_TILE_COUNT:
        raise RuntimeError("The expected ten spatial tiles were not generated.")
    if not np.isclose(grid.geometry.area.sum(), raster_extent.area, rtol=0, atol=max(1e-8, raster_extent.area * 1e-10)):
        raise RuntimeError("The spatial tiles do not completely cover the raster extent.")
    return grid

def _point_xy_to_tile_ids(xs: np.ndarray, ys: np.ndarray, raster_extent) -> np.ndarray:
    xs = np.asarray(xs, dtype=float)
    ys = np.asarray(ys, dtype=float)
    minx, miny, maxx, maxy = raster_extent.bounds
    dx = (maxx - minx) / float(SCORING_TILE_COLS)
    dy = (maxy - miny) / float(SCORING_TILE_ROWS)

    cols = np.floor((xs - minx) / dx).astype(int)
    rows = np.floor((maxy - ys) / dy).astype(int)
    cols = np.clip(cols, 0, SCORING_TILE_COLS - 1)
    rows = np.clip(rows, 0, SCORING_TILE_ROWS - 1)
    return rows * SCORING_TILE_COLS + cols + 1

def assign_crown_owners(
    itc: gpd.GeoDataFrame,
    partition: TilePartition,
) -> gpd.GeoDataFrame:
    out = itc.copy()
    reps = out.geometry.representative_point()
    xs = reps.x.to_numpy(dtype=float)
    ys = reps.y.to_numpy(dtype=float)
    owner_tile = _point_xy_to_tile_ids(xs, ys, partition.raster_extent_geometry)

    role_map = partition.tile_grid.set_index("tile_id")["role"].to_dict()
    out["_owner_tile_id"] = owner_tile.astype(int)
    out["_owner_role"] = [role_map[int(t)] for t in owner_tile]

    tile_geoms = partition.tile_grid.set_index("tile_id")["geometry"].to_dict()
    role_by_tile = partition.tile_grid.set_index("tile_id")["role"].to_dict()
    crossed_tile_count = []
    crossed_role_count = []
    crossed_roles = []
    area_tol = max(1e-10, partition.raster_extent_geometry.area * 1e-14)
    for geom in out.geometry:
        touched = []
        roles = set()
        for tid, tg in tile_geoms.items():
            inter = geom.intersection(tg)
            if (not inter.is_empty) and inter.area > area_tol:
                touched.append(int(tid))
                roles.add(str(role_by_tile[int(tid)]))
        crossed_tile_count.append(len(touched))
        crossed_role_count.append(len(roles))
        crossed_roles.append(",".join(sorted(roles)))
    out["_n_positive_area_tiles"] = crossed_tile_count
    out["_n_positive_area_roles"] = crossed_role_count
    out["_positive_area_roles"] = crossed_roles
    out["_cross_role_boundary"] = out["_n_positive_area_roles"] > 1
    raster_boundary = partition.raster_extent_geometry.boundary
    with rasterio.open(RGB_PATH) as src:
        raster_edge_tolerance_m = max(abs(float(src.res[0])), abs(float(src.res[1])))
    boundary_distances = np.asarray([
        float(geom.distance(raster_boundary)) for geom in out.geometry
    ])
    out["_distance_to_raster_extent_boundary_m"] = boundary_distances
    out["_raster_edge_diagnostic_tolerance_m"] = raster_edge_tolerance_m
    out["_touches_raster_extent_boundary"] = (
        boundary_distances <= raster_edge_tolerance_m + EPS
    )
    return out

def _partition_signature(dataset_signature: str, itc: gpd.GeoDataFrame) -> str:
    payload = {
        "dataset_signature": dataset_signature,
        "tile_rows": SCORING_TILE_ROWS,
        "tile_cols": SCORING_TILE_COLS,
        "calibration_tiles": list(map(int, CALIBRATION_TILE_IDS)),
        "internal_validation_tiles": list(map(int, INTERNAL_VALIDATION_TILE_IDS)),
        "final_test_tiles": list(map(int, FINAL_TEST_TILE_IDS)),
        "crown_owner_tile": {
            int(k): int(v)
            for k, v in itc.set_index("_itc_key")["_owner_tile_id"].to_dict().items()
        },
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True).encode("utf-8")
    ).hexdigest()

def _sample_signature(partition_signature: str, sample: TileSample | None = None, **groups) -> str:
    if sample is not None:
        calibration_ids = sample.calibration_ids
        internal_validation_ids = sample.internal_validation_ids
        final_test_ids = sample.final_test_ids
    else:
        calibration_ids = groups["calibration_ids"]
        internal_validation_ids = groups["internal_validation_ids"]
        final_test_ids = groups["final_test_ids"]
    payload = {
        "partition_signature": partition_signature,
        "calibration_ids": sorted(map(int, calibration_ids)),
        "internal_validation_ids": sorted(map(int, internal_validation_ids)),
        "final_test_ids": sorted(map(int, final_test_ids)),
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True).encode("utf-8")
    ).hexdigest()

def make_tile_partition(
    itc: gpd.GeoDataFrame,
    raster_extent,
    raster_crs,
    dataset_signature: str,
) -> Tuple[TilePartition, gpd.GeoDataFrame]:
    out_dir = OUT_ROOT / "fixed_splits" / "tile_partition"
    ensure_dir(out_dir)

    grid = build_equal_area_tile_grid(raster_extent, raster_crs)
    provisional = TilePartition(
        signature="",
        tile_grid=grid,
        calibration_tile_ids=set(map(int, CALIBRATION_TILE_IDS)),
        internal_validation_tile_ids=set(map(int, INTERNAL_VALIDATION_TILE_IDS)),
        final_test_tile_ids=set(map(int, FINAL_TEST_TILE_IDS)),
        raster_extent_geometry=raster_extent,
    )
    itc_owned = assign_crown_owners(itc, provisional)
    signature = _partition_signature(dataset_signature, itc_owned)
    partition = TilePartition(
        signature=signature,
        tile_grid=grid,
        calibration_tile_ids=provisional.calibration_tile_ids,
        internal_validation_tile_ids=provisional.internal_validation_tile_ids,
        final_test_tile_ids=provisional.final_test_tile_ids,
        raster_extent_geometry=raster_extent,
    )

    tile_path = out_dir / "scoring_tiles.gpkg"
    crown_path = out_dir / "manual_itc_tile_roles.gpkg"
    remove_if_exists(tile_path)
    remove_if_exists(crown_path)
    grid.to_file(tile_path, layer="tiles", driver="GPKG")

    export_cols = [c for c in itc_owned.columns if not c.startswith("_crown_")]
    itc_owned[export_cols].to_file(crown_path, layer="itc_roles", driver="GPKG")

    pd.DataFrame([
        {
            "tile_id": int(r.tile_id),
            "role": str(r.role),
            "development": bool(r.development),
            "area_m2": float(r.geometry.area),
            "n_owner_crowns": int(np.sum(itc_owned["_owner_tile_id"] == int(r.tile_id))),
            "n_cross_role_boundary_crowns": int(np.sum(
                (itc_owned["_owner_tile_id"] == int(r.tile_id))
                & itc_owned["_cross_role_boundary"]
            )),
            "n_raster_extent_boundary_crowns": int(np.sum(
                (itc_owned["_owner_tile_id"] == int(r.tile_id))
                & itc_owned["_touches_raster_extent_boundary"]
            )),
            "median_owner_crown_diameter_m": float(
                itc_owned.loc[
                    itc_owned["_owner_tile_id"] == int(r.tile_id),
                    "_crown_diameter_m",
                ].median()
            ),
            "q25_owner_crown_diameter_m": float(
                itc_owned.loc[
                    itc_owned["_owner_tile_id"] == int(r.tile_id),
                    "_crown_diameter_m",
                ].quantile(0.25)
            ),
            "q75_owner_crown_diameter_m": float(
                itc_owned.loc[
                    itc_owned["_owner_tile_id"] == int(r.tile_id),
                    "_crown_diameter_m",
                ].quantile(0.75)
            ),
        }
        for r in grid.itertuples(index=False)
    ]).to_csv(out_dir / "tile_summary.csv", index=False)

    write_json(out_dir / "tile_partition.json", {
        "dataset_signature": dataset_signature,
        "partition_signature": signature,
        "tile_rows": SCORING_TILE_ROWS,
        "tile_cols": SCORING_TILE_COLS,
        "calibration_tile_ids": sorted(partition.calibration_tile_ids),
        "internal_validation_tile_ids": sorted(partition.internal_validation_tile_ids),
        "final_test_tile_ids": sorted(partition.final_test_tile_ids),
        "design": "whole_scene_inference_tile_scoring_full_crown_ownership",
        "crown_owner_rule": "representative_point_tile; full polygon retained",
        "background_rule": "crown-exterior prediction scored by prediction tile",
    })
    return partition, itc_owned

def make_tile_sample(
    itc: gpd.GeoDataFrame,
    partition: TilePartition,
) -> TileSample:
    calibration_ids = set(
        itc.loc[itc["_owner_role"] == "calibration", "_itc_key"].astype(int)
    )
    internal_validation_ids = set(
        itc.loc[itc["_owner_role"] == "internal_validation", "_itc_key"].astype(int)
    )
    final_test_ids = set(
        itc.loc[itc["_owner_role"] == "final_test", "_itc_key"].astype(int)
    )
    if not calibration_ids or not internal_validation_ids or not final_test_ids:
        raise RuntimeError(
            "At least one tile role has no reference crowns; check the crown distribution."
        )
    median_radius = _median_radius_for_ids(itc, calibration_ids)
    signature = _sample_signature(
        partition.signature,
        calibration_ids=calibration_ids,
        internal_validation_ids=internal_validation_ids,
        final_test_ids=final_test_ids,
    )
    sample = TileSample(
        calibration_ids=calibration_ids,
        internal_validation_ids=internal_validation_ids,
        final_test_ids=final_test_ids,
        median_crown_radius_m=median_radius,
        split_signature=signature,
    )

    out_dir = OUT_ROOT / "fixed_splits" / "tile_partition"
    write_json(out_dir / "crown_groups.json", {
        "partition_signature": partition.signature,
        "split_signature": signature,
        "calibration_ids": sorted(calibration_ids),
        "internal_validation_ids": sorted(internal_validation_ids),
        "final_test_ids": sorted(final_test_ids),
        "n_calibration": len(calibration_ids),
        "n_internal_validation": len(internal_validation_ids),
        "n_final_test": len(final_test_ids),
        "median_calibration_crown_radius_m": median_radius,
    })
    return sample

def build_calibration_tile_groups(
    sample: TileSample,
    itc: gpd.GeoDataFrame,
    partition: TilePartition,
) -> List[CalibrationTileGroup]:
    groups = []
    for group_id, tile_id in enumerate(sorted(partition.calibration_tile_ids), start=1):
        crown_ids = set(
            itc.loc[
                (itc["_owner_role"] == "calibration")
                & (itc["_owner_tile_id"] == int(tile_id)),
                "_itc_key",
            ].astype(int)
        )
        if not crown_ids:
            raise RuntimeError(f"Calibration tile {tile_id} contains no reference crowns.")
        groups.append(CalibrationTileGroup(
            group_id=int(group_id),
            crown_ids=crown_ids,
            tile_ids={int(tile_id)},
            crown_id_list=sorted(crown_ids),
        ))

    out = OUT_ROOT / "fixed_splits" / "tile_partition"
    pd.DataFrame([
        {
            "group_id": g.group_id,
            "calibration_tile_ids": ",".join(map(str, sorted(g.tile_ids))),
            "n_crowns": len(g.crown_ids),
            "crown_ids": ",".join(map(str, g.crown_id_list)),
        }
        for g in groups
    ]).to_csv(out / "calibration_tile_groups.csv", index=False)
    return groups

def audit_reference_crown_overlaps(
    itc: gpd.GeoDataFrame,
    out_dir: Path,
    area_tol: float = 1e-10,
) -> pd.DataFrame:
    ensure_dir(out_dir)
    ref = itc[["_itc_key", "itc_id", "_owner_role", "_owner_tile_id", "geometry"]].copy()
    pairs = gpd.sjoin(
        ref, ref, how="inner", predicate="intersects", lsuffix="L", rsuffix="R"
    )
    left_key = "_itc_key_L" if "_itc_key_L" in pairs.columns else "_itc_key_left"
    right_key = "_itc_key_R" if "_itc_key_R" in pairs.columns else "_itc_key_right"
    pairs = pairs[pairs[left_key] < pairs[right_key]].copy()
    geom_map = ref.set_index("_itc_key")["geometry"].to_dict()
    id_map = ref.set_index("_itc_key")["itc_id"].to_dict()
    role_map = ref.set_index("_itc_key")["_owner_role"].to_dict()
    tile_map = ref.set_index("_itc_key")["_owner_tile_id"].to_dict()
    rows = []
    overlap_geoms = []
    for a_raw, b_raw in pairs[[left_key, right_key]].itertuples(index=False, name=None):
        a, b = int(a_raw), int(b_raw)
        inter = geom_map[a].intersection(geom_map[b])
        area = float(inter.area) if not inter.is_empty else 0.0
        if area > area_tol:
            rows.append({
                "crown_key_a": a, "crown_key_b": b,
                "itc_id_a": int(id_map[a]), "itc_id_b": int(id_map[b]),
                "overlap_area_m2": area,
                "owner_role_a": str(role_map[a]), "owner_role_b": str(role_map[b]),
                "owner_tile_a": int(tile_map[a]), "owner_tile_b": int(tile_map[b]),
                "cross_role_overlap": str(role_map[a]) != str(role_map[b]),
                "cross_tile_overlap": int(tile_map[a]) != int(tile_map[b]),
            })
            overlap_geoms.append(inter)
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "reference_positive_area_overlaps.csv", index=False)
    if rows:
        gpd.GeoDataFrame(df.copy(), geometry=overlap_geoms, crs=itc.crs).to_file(
            out_dir / "reference_positive_area_overlaps.gpkg",
            layer="overlap_areas", driver="GPKG"
        )
    return df

def assert_tile_split_safe(
    sample: TileSample,
    groups: Sequence[CalibrationTileGroup],
    partition: TilePartition,
    itc: gpd.GeoDataFrame,
) -> None:
    cal = set(sample.calibration_ids)
    val = set(sample.internal_validation_ids)
    test = set(sample.final_test_ids)
    all_ids = set(itc["_itc_key"].astype(int))

    if cal & val or cal & test or val & test:
        raise RuntimeError("Data leakage: calibration, validation, and test crown sets overlap.")
    if cal | val | test != all_ids:
        raise RuntimeError("The partition does not cover all reference crowns.")

    role_sets = [
        set(partition.calibration_tile_ids),
        set(partition.internal_validation_tile_ids),
        set(partition.final_test_tile_ids),
    ]
    if role_sets[0] & role_sets[1] or role_sets[0] & role_sets[2] or role_sets[1] & role_sets[2]:
        raise RuntimeError("The spatial tile role sets overlap.")
    if set.union(*role_sets) != set(range(1, SCORING_TILE_COUNT + 1)):
        raise RuntimeError("The tile role sets do not cover all ten tiles.")

    group_union = set()
    seen_tiles = set()
    for group in groups:
        if not group.crown_ids <= cal:
            raise RuntimeError(f"Calibration group {group.group_id} includes crowns outside the calibration partition.")
        if not group.tile_ids <= partition.calibration_tile_ids:
            raise RuntimeError(f"Calibration group {group.group_id} contains a tile with an incorrect role.")
        if seen_tiles & group.tile_ids:
            raise RuntimeError("A calibration tile is assigned to more than one group.")
        seen_tiles |= set(group.tile_ids)
        group_union |= set(group.crown_ids)

    if group_union != cal:
        raise RuntimeError("Calibration crowns are not represented exactly once across tile groups.")
    if seen_tiles != set(partition.calibration_tile_ids):
        raise RuntimeError("Calibration tiles are not represented exactly once.")

    print("Tile partition verified: calibration, validation, and test sets are disjoint.")

def metric_dir(cfg: SLICConfig) -> Path:
    return SLIC_CACHE_ROOT / cfg.config_id

def _label_statistics(segments: np.ndarray, values: np.ndarray) -> Dict[str, np.ndarray]:
    labels = np.arange(1, int(segments.max()) + 1, dtype=np.int32)
    flat_labels = segments.ravel()
    flat_values = values.ravel().astype(np.float64)

    counts = np.bincount(flat_labels, minlength=len(labels) + 1)[1:].astype(np.float64)
    sums = np.bincount(
        flat_labels, weights=flat_values, minlength=len(labels) + 1
    )[1:]
    means = np.divide(
        sums, counts, out=np.full_like(sums, np.nan), where=counts > 0
    )
    mins = np.asarray(
        ndi.minimum(values, labels=segments, index=labels), dtype=np.float64
    )
    maxs = np.asarray(
        ndi.maximum(values, labels=segments, index=labels), dtype=np.float64
    )
    return {
        "labels": labels,
        "count": counts,
        "mean": means,
        "min": mins,
        "max": maxs,
    }

def _safe_mean(values: np.ndarray) -> float:
    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values)]
    return float(np.mean(values)) if len(values) else np.nan

def _compute_slic_segments(cfg: SLICConfig):
    with rasterio.open(RGB_PATH) as src:
        rgb = src.read([1, 2, 3]).transpose(1, 2, 0)
        transform = src.transform
        crs = src.crs
        profile = src.profile.copy()
        dtype_name = src.dtypes[0]
    rgb01 = rgb_to_float01(rgb, dtype_name)
    segments = slic(
        rgb01,
        n_segments=cfg.n_segments,
        compactness=cfg.compactness,
        sigma=cfg.sigma,
        start_label=1,
        channel_axis=-1,
    ).astype(np.int32)
    return rgb01, segments, transform, crs, profile

def build_slic_metric_package(cfg: SLICConfig, force=False) -> None:
    out_dir = metric_dir(cfg)
    cache_npz = out_dir / "metrics.npz"
    config_json = out_dir / "config.json"

    if not force and cache_npz.exists() and config_json.exists():
        try:
            cached_cfg = json.loads(config_json.read_text(encoding="utf-8"))
        except Exception:
            cached_cfg = {}
        if (
            cached_cfg.get("dataset_signature") == ACTIVE_DATASET_SIGNATURE
            and cached_cfg.get("cache_protocol") == SLIC_CACHE_PROTOCOL_VERSION
            and cached_cfg.get("components") == COMPONENTS
            and cached_cfg.get("feature_pipeline_signature") == FEATURE_PIPELINE_SIGNATURE
        ):
            print(f"Reusing cached SLIC features: {cfg.config_id}")
            return
        print(f"Cache metadata changed; rebuilding SLIC features: {cfg.config_id}")

    print(f"Computing SLIC and SCAS features: {cfg.config_id}")
    remove_if_exists(out_dir)
    ensure_dir(out_dir)

    rgb01, segments, transform, crs, _ = _compute_slic_segments(cfg)

    records = []
    for geom, sp_id in shapes(segments, transform=transform):
        if int(sp_id) > 0:
            records.append({"geometry": shape(geom), "sp_id": int(sp_id)})
    sps = gpd.GeoDataFrame(records, crs=crs)
    sps = sps[sps.geometry.notnull() & ~sps.geometry.is_empty].copy()
    sps["geometry"] = sps.geometry.buffer(0)
    sps = sps.sort_values("sp_id").reset_index(drop=True)

    expected_ids = np.arange(1, int(segments.max()) + 1)
    actual_ids = sps["sp_id"].to_numpy(dtype=int)
    if not np.array_equal(actual_ids, expected_ids):
        raise RuntimeError(
            "SLIC labels or polygons are noncontiguous; feature alignment cannot be verified."
        )

    lab = rgb2lab(rgb01)
    L_band = lab[:, :, 0].astype(np.float32)
    stats = _label_statistics(segments, L_band)

    sps["pixel_count"] = stats["count"]
    sps["Lmean"] = stats["mean"]
    sps["Lmax"] = stats["max"]
    sps["Lmin"] = stats["min"]
    sps["sp_area_m2"] = sps.geometry.area.astype(float)

    rep_points = [geom.representative_point() for geom in sps.geometry]
    nbpi = []
    for geom, rep_pt, area in zip(
        sps.geometry, rep_points, sps["sp_area_m2"].to_numpy(dtype=float)
    ):
        if area <= 0 or rep_pt is None:
            nbpi.append(np.nan)
        else:
            nbpi.append(float(rep_pt.distance(geom.boundary)) / np.sqrt(area + EPS))
    sps["NBPI"] = nbpi
    sps["PPI"] = (sps["Lmax"] - sps["Lmean"]) / (sps["Lmean"] + EPS)

    coords = np.array([[p.x, p.y] for p in rep_points], dtype=np.float64)
    tree = cKDTree(coords)
    query_k = min(K_NEIGHBORS + 1, len(sps))
    _, knn_idx = tree.query(coords, k=query_k)
    knn_idx = np.atleast_2d(knn_idx)
    knn_neighbors = []
    for i, idxs in enumerate(knn_idx):
        nbrs = [int(j) for j in np.atleast_1d(idxs) if int(j) != i]
        knn_neighbors.append(np.asarray(nbrs[:K_NEIGHBORS], dtype=int))

    Lmean_arr = sps["Lmean"].to_numpy(dtype=np.float64)
    Lbmean = np.full(len(sps), np.nan, dtype=np.float64)
    for i, nbrs in enumerate(knn_neighbors):
        nbr_vals = Lmean_arr[nbrs]
        nbr_vals = nbr_vals[np.isfinite(nbr_vals)]
        Lbmean[i] = Lmean_arr[i] if len(nbr_vals) == 0 else np.mean(nbr_vals)
    sps["Lbmean"] = Lbmean

    sps["IBAE"] = (sps["Lmean"] - sps["Lbmean"]) / (sps["Lmean"] + EPS)
    sps["CCA"] = (sps["Lmean"] - sps["Lbmean"]) / (
        sps["Lmean"] - sps["Lmin"] + EPS
    )

    BVI = np.full(len(sps), np.nan, dtype=np.float64)
    Lbmean_arr = sps["Lbmean"].to_numpy(dtype=np.float64)
    for i, nbrs in enumerate(knn_neighbors):
        diffs = np.abs(Lbmean_arr[i] - Lbmean_arr[nbrs])
        BVI[i] = 0.0 if len(diffs) == 0 else _safe_mean(diffs)
    sps["BVI"] = BVI

    sps["Lmean_n"] = robust_minmax(sps["Lmean"])
    sps["Lbmean_n"] = robust_minmax(sps["Lbmean"])
    sps["NBPI_n"] = robust_minmax(sps["NBPI"])
    sps["CCA_s"] = zero_center_signed_norm(sps["CCA"])
    sps["IBAE_s"] = zero_center_signed_norm(sps["IBAE"])
    sps["PPI_n"] = robust_minmax(sps["PPI"])
    sps["BVI_n"] = robust_minmax(sps["BVI"])
    sps["PPI_suit"] = 1.0 - sps["PPI_n"]
    sps["BVI_suit"] = 1.0 - sps["BVI_n"]

    cache_cols = [
        "sp_id", "pixel_count", "Lmean", "Lmax", "Lmin", "Lbmean",
        "IBAE", "CCA", "NBPI", "PPI", "BVI", "sp_area_m2", *COMPONENTS,
    ]
    arrays = {c: sps[c].to_numpy() for c in cache_cols}
    arrays["x"] = coords[:, 0]
    arrays["y"] = coords[:, 1]
    np.savez(cache_npz, **arrays)

    metric_cols = [
        "Lmean", "Lbmean", "Lmax", "Lmin", "IBAE", "CCA",
        "NBPI", "PPI", "BVI", "sp_area_m2", *COMPONENTS,
    ]
    sps[metric_cols].describe(
        percentiles=[ROBUST_Q_LOW / 100.0, 0.25, 0.5, 0.75, ROBUST_Q_HIGH / 100.0]
    ).T.to_csv(out_dir / "metric_summary.csv")

    target_mean_area = float(abs(transform.a * transform.e) * np.mean(stats["count"]))
    write_json(config_json, {
        **asdict(cfg),
        "config_id": cfg.config_id,
        "dataset_signature": ACTIVE_DATASET_SIGNATURE,
        "cache_protocol": SLIC_CACHE_PROTOCOL_VERSION,
        "components": COMPONENTS,
        "feature_pipeline_signature": FEATURE_PIPELINE_SIGNATURE,
        "feature_pipeline_protocol": FEATURE_PIPELINE_PROTOCOL_VERSION,
        "k_neighbors": K_NEIGHBORS,
        "robust_q_low": ROBUST_Q_LOW,
        "robust_q_high": ROBUST_Q_HIGH,
        "rgb_preprocessing_protocol": RGB_PREPROCESSING_PROTOCOL,
        "scas_formula_protocol": SCAS_FORMULA_PROTOCOL,
        "scikit_image_version": ENVIRONMENT_VERSIONS["scikit-image"],
        "actual_sp_count": len(sps),
        "actual_mean_sp_area_m2": float(sps["sp_area_m2"].mean()),
        "actual_equivalent_diameter_m": equivalent_diameter_from_sp_area(
            float(sps["sp_area_m2"].mean())
        ),
        "mean_area_from_pixels_m2": target_mean_area,
        "search_heavy_artifacts_written": False,
    })
    print(
        f"SLIC {cfg.config_id}: {len(sps)} SP | "
        f"mean equivalent diameter = "
        f"{equivalent_diameter_from_sp_area(float(sps['sp_area_m2'].mean())):.3f} m"
    )

def load_metric_package(cfg: SLICConfig):
    out_dir = metric_dir(cfg)
    cache_npz = out_dir / "metrics.npz"
    config_json = out_dir / "config.json"
    if not cache_npz.exists() or not config_json.exists():
        build_slic_metric_package(cfg)

    obj = json.loads(config_json.read_text(encoding="utf-8"))
    if (
        obj.get("dataset_signature") != ACTIVE_DATASET_SIGNATURE
        or obj.get("cache_protocol") != SLIC_CACHE_PROTOCOL_VERSION
        or obj.get("feature_pipeline_signature") != FEATURE_PIPELINE_SIGNATURE
    ):
        build_slic_metric_package(cfg, force=True)

    data = np.load(cache_npz, allow_pickle=False)
    x = np.asarray(data["x"], dtype=np.float64)
    y = np.asarray(data["y"], dtype=np.float64)
    cols = [k for k in data.files if k not in {"x", "y"}]
    frame = pd.DataFrame({c: data[c] for c in cols})
    with rasterio.open(RGB_PATH) as src:
        crs = src.crs
    points = gpd.GeoDataFrame(
        frame,
        geometry=gpd.points_from_xy(x, y),
        crs=crs,
    )
    matrix = np.nan_to_num(
        points[COMPONENTS].to_numpy(dtype=np.float64),
        nan=0.0,
        posinf=1.0,
        neginf=0.0,
    )
    coords = np.column_stack([x, y]).astype(np.float64)
    return points, matrix, coords

_RUNTIME_CACHE: Dict[str, dict] = {}

try:
    from numba import njit, prange
    _NUMBA_AVAILABLE = True
except Exception:
    njit = None
    prange = range
    _NUMBA_AVAILABLE = False

def _neighbor_lists_to_csr(
    neighbor_lists: Sequence[np.ndarray],
) -> Tuple[np.ndarray, np.ndarray]:
    lengths = np.fromiter(
        (len(x) for x in neighbor_lists),
        dtype=np.int64,
        count=len(neighbor_lists),
    )
    indptr = np.empty(len(neighbor_lists) + 1, dtype=np.int64)
    indptr[0] = 0
    np.cumsum(lengths, out=indptr[1:])

    indices = np.empty(int(indptr[-1]), dtype=np.int64)
    offset = 0
    for nbrs in neighbor_lists:
        arr = np.asarray(nbrs, dtype=np.int64)
        n = len(arr)
        indices[offset:offset + n] = arr
        offset += n
    return indptr, indices

def _extract_lmf_seed_indices_reference(
    values: np.ndarray,
    neighbor_lists: Sequence[np.ndarray],
) -> np.ndarray:
    selected = np.zeros(len(values), dtype=bool)

    for i, nbrs in enumerate(neighbor_lists):
        if len(nbrs) == 0:
            continue

        max_val = np.nanmax(values[nbrs])
        if values[i] >= max_val - TOL:
            equal_max = nbrs[
                np.abs(values[nbrs] - max_val) <= TOL
            ]
            if i == np.min(equal_max):
                selected[i] = True

    return np.where(selected)[0]

if _NUMBA_AVAILABLE:
    @njit
    def _extract_lmf_seed_indices_numba(
        values: np.ndarray,
        indptr: np.ndarray,
        indices: np.ndarray,
        tol: float,
    ) -> np.ndarray:
        n = values.shape[0]
        selected = np.zeros(n, dtype=np.uint8)

        for i in range(n):
            start = indptr[i]
            stop = indptr[i + 1]
            if start == stop:
                continue

            found = False
            max_val = 0.0
            for p in range(start, stop):
                value = values[indices[p]]
                if np.isnan(value):
                    continue
                if (not found) or value > max_val:
                    max_val = value
                    found = True

            if not found:
                continue

            center_value = values[i]
            if np.isnan(center_value) or center_value < max_val - tol:
                continue

            min_equal_index = np.iinfo(np.int64).max
            for p in range(start, stop):
                j = indices[p]
                value = values[j]
                if np.isnan(value):
                    continue
                if abs(value - max_val) <= tol and j < min_equal_index:
                    min_equal_index = j

            if i == min_equal_index:
                selected[i] = 1

        count = 0
        for i in range(n):
            if selected[i] != 0:
                count += 1

        out = np.empty(count, dtype=np.int64)
        k = 0
        for i in range(n):
            if selected[i] != 0:
                out[k] = i
                k += 1
        return out

    @njit(parallel=True)
    def _extract_lmf_seed_matrix_numba(
        values_matrix: np.ndarray,
        indptr: np.ndarray,
        indices: np.ndarray,
        tol: float,
    ) -> np.ndarray:
        n, b = values_matrix.shape
        selected = np.zeros((n, b), dtype=np.uint8)

        for k in prange(b):
            for i in range(n):
                start = indptr[i]
                stop = indptr[i + 1]
                if start == stop:
                    continue

                found = False
                max_val = 0.0
                for p in range(start, stop):
                    value = values_matrix[indices[p], k]
                    if np.isnan(value):
                        continue
                    if (not found) or value > max_val:
                        max_val = value
                        found = True

                if not found:
                    continue

                center_value = values_matrix[i, k]
                if np.isnan(center_value) or center_value < max_val - tol:
                    continue

                min_equal_index = np.iinfo(np.int64).max
                for p in range(start, stop):
                    j = indices[p]
                    value = values_matrix[j, k]
                    if np.isnan(value):
                        continue
                    if abs(value - max_val) <= tol and j < min_equal_index:
                        min_equal_index = j

                if i == min_equal_index:
                    selected[i, k] = 1

        return selected

def _lmf_numba_self_test() -> bool:
    if not _NUMBA_AVAILABLE:
        return False

    neighbor_lists = [
        np.asarray([0, 1], dtype=np.int64),
        np.asarray([0, 1, 2], dtype=np.int64),
        np.asarray([1, 2, 3], dtype=np.int64),
        np.asarray([2, 3], dtype=np.int64),
    ]
    indptr, indices = _neighbor_lists_to_csr(neighbor_lists)
    tests = [
        np.asarray([0.2, 0.8, 0.5, 0.1], dtype=np.float64),
        np.asarray([0.8, 0.8, 0.5, 0.1], dtype=np.float64),
        np.asarray([0.8, 0.8 + 0.5 * TOL, 0.5, 0.1], dtype=np.float64),
        np.asarray([np.nan, 0.8, 0.5, 0.1], dtype=np.float64),
    ]

    try:
        for values in tests:
            ref = _extract_lmf_seed_indices_reference(values, neighbor_lists)
            acc = _extract_lmf_seed_indices_numba(
                values, indptr, indices, float(TOL)
            )
            if not np.array_equal(ref, acc):
                return False

        vm = np.column_stack(tests)
        batch = _extract_lmf_seed_matrix_numba(
            vm, indptr, indices, float(TOL)
        )
        for k, values in enumerate(tests):
            ref = _extract_lmf_seed_indices_reference(values, neighbor_lists)
            acc = np.flatnonzero(batch[:, k])
            if not np.array_equal(ref, acc):
                return False
        return True
    except Exception:
        return False

_NUMBA_LMF_ENABLED = _lmf_numba_self_test()
print(
    "LMF exact acceleration:",
    "Numba ON" if _NUMBA_LMF_ENABLED else "reference fallback"
)

def precompute_lmf_neighbors(
    coords: np.ndarray,
    radii: Sequence[float],
):
    if np.isscalar(radii):
        radii = [float(radii)]
    tree = cKDTree(coords)
    out = {}
    for r in radii:
        raw = tree.query_ball_point(coords, r=float(r))
        neighbor_lists = [
            np.asarray(x, dtype=np.int64) for x in raw
        ]
        if _NUMBA_LMF_ENABLED:
            indptr, indices = _neighbor_lists_to_csr(neighbor_lists)
            out[float(r)] = ("csr", indptr, indices)
        else:
            out[float(r)] = ("lists", neighbor_lists)
    return out

def extract_lmf_seed_indices(
    values: np.ndarray,
    neighbor_data,
) -> np.ndarray:
    if (
        isinstance(neighbor_data, tuple)
        and len(neighbor_data) >= 3
        and neighbor_data[0] == "csr"
    ):
        return _extract_lmf_seed_indices_numba(
            np.asarray(values, dtype=np.float64),
            neighbor_data[1],
            neighbor_data[2],
            float(TOL),
        )

    if (
        isinstance(neighbor_data, tuple)
        and len(neighbor_data) == 2
        and neighbor_data[0] == "lists"
    ):
        neighbor_lists = neighbor_data[1]
    else:
        neighbor_lists = neighbor_data

    return _extract_lmf_seed_indices_reference(values, neighbor_lists)

def extract_lmf_seed_matrix(
    values_matrix: np.ndarray,
    neighbor_data,
) -> np.ndarray:
    values_matrix = np.asarray(values_matrix, dtype=np.float64)
    if values_matrix.ndim != 2:
        raise ValueError("values_matrix must be two-dimensional.")

    if (
        _NUMBA_LMF_ENABLED
        and isinstance(neighbor_data, tuple)
        and len(neighbor_data) >= 3
        and neighbor_data[0] == "csr"
    ):
        return _extract_lmf_seed_matrix_numba(
            values_matrix,
            neighbor_data[1],
            neighbor_data[2],
            float(TOL),
        )

    out = np.zeros(values_matrix.shape, dtype=np.uint8)
    for k in range(values_matrix.shape[1]):
        idx = extract_lmf_seed_indices(values_matrix[:, k], neighbor_data)
        out[idx, k] = 1
    return out

def get_runtime(
    cfg: SLICConfig,
    radii_m: Sequence[float],
):
    key = f"{ACTIVE_DATASET_SIGNATURE}:{SLIC_CACHE_PROTOCOL_VERSION}:{FEATURE_PIPELINE_SIGNATURE}:{cfg.config_id}"
    if key not in _RUNTIME_CACHE:
        points, matrix, coords = load_metric_package(cfg)
        _RUNTIME_CACHE[key] = {
            "points": points,
            "matrix": matrix,
            "coords": coords,
            "neighbors": {},
        }

    runtime = _RUNTIME_CACHE[key]
    if np.isscalar(radii_m):
        radii_m = [float(radii_m)]
    requested_radii = [float(radius_m) for radius_m in radii_m]
    missing_radii = list(dict.fromkeys(
        r for r in requested_radii
        if r not in runtime["neighbors"]
    ))
    if missing_radii:
        runtime["neighbors"].update(
            precompute_lmf_neighbors(runtime["coords"], missing_radii)
        )
    return runtime

_POINT_CROWN_MEMBERSHIP_CACHE: Dict[tuple, CrownMembershipIndex] = {}
_POINT_TILE_CACHE: Dict[tuple, np.ndarray] = {}

def precompute_point_to_crown_memberships(
    points: gpd.GeoDataFrame,
    itc: gpd.GeoDataFrame,
) -> CrownMembershipIndex:
    primary = np.full(len(points), -1, dtype=int)
    ambiguous: Dict[int, Tuple[int, ...]] = {}
    if len(points) == 0 or len(itc) == 0:
        return CrownMembershipIndex(primary=primary, ambiguous_candidates=ambiguous)

    crowns = itc[["_itc_key", "geometry"]].copy()
    p = points[["geometry"]].copy().reset_index(drop=True)
    p["_point_idx"] = np.arange(len(p), dtype=int)

    def _consume(joined: gpd.GeoDataFrame, only_unassigned: bool) -> None:
        matched = joined.dropna(subset=["_itc_key"]).copy()
        if matched.empty:
            return
        matched["_itc_key"] = matched["_itc_key"].astype(int)
        grouped = matched.groupby("_point_idx", sort=False)["_itc_key"].apply(
            lambda x: tuple(sorted(set(map(int, x.tolist()))))
        )
        for point_idx_raw, candidates in grouped.items():
            point_idx = int(point_idx_raw)
            if only_unassigned and primary[point_idx] != -1:
                continue
            if len(candidates) == 1:
                primary[point_idx] = int(candidates[0])
            elif len(candidates) > 1:
                primary[point_idx] = -2
                ambiguous[point_idx] = tuple(candidates)

    within = gpd.sjoin(p, crowns, how="left", predicate="within")
    _consume(within, only_unassigned=False)

    unmatched_idx = np.where(primary == -1)[0]
    if len(unmatched_idx) > 0:
        inter = gpd.sjoin(
            p.iloc[unmatched_idx], crowns, how="left", predicate="intersects"
        )
        _consume(inter, only_unassigned=True)

    return CrownMembershipIndex(primary=primary, ambiguous_candidates=ambiguous)

def point_tile_ids(
    points: gpd.GeoDataFrame,
    partition: TilePartition,
) -> np.ndarray:
    if len(points) == 0:
        return np.empty(0, dtype=int)
    return _point_xy_to_tile_ids(
        points.geometry.x.to_numpy(dtype=float),
        points.geometry.y.to_numpy(dtype=float),
        partition.raster_extent_geometry,
    ).astype(int)

def get_cached_point_crown_memberships(
    cfg: SLICConfig,
    itc: gpd.GeoDataFrame,
) -> CrownMembershipIndex:
    key = (
        ACTIVE_DATASET_SIGNATURE,
        SLIC_CACHE_PROTOCOL_VERSION,
        FEATURE_PIPELINE_SIGNATURE,
        cfg.config_id,
        "all_crown_memberships",
    )
    if key not in _POINT_CROWN_MEMBERSHIP_CACHE:
        runtime = get_runtime(cfg, [])
        _POINT_CROWN_MEMBERSHIP_CACHE[key] = precompute_point_to_crown_memberships(
            runtime["points"], itc
        )
    return _POINT_CROWN_MEMBERSHIP_CACHE[key]

def get_cached_point_tile_ids(
    cfg: SLICConfig,
    partition: TilePartition,
) -> np.ndarray:
    key = (
        ACTIVE_DATASET_SIGNATURE,
        SCORING_PROTOCOL_VERSION,
        partition.signature,
        cfg.config_id,
        "tile_ids",
    )
    if key not in _POINT_TILE_CACHE:
        runtime = get_runtime(cfg, [])
        _POINT_TILE_CACHE[key] = point_tile_ids(
            runtime["points"], partition
        )
    return _POINT_TILE_CACHE[key]

def _maximum_new_crown_matches(
    candidate_lists: List[Tuple[int, ...]],
    available_targets: Set[int],
) -> int:
    if not candidate_lists or not available_targets:
        return 0
    filtered = [tuple(c for c in cand if c in available_targets) for cand in candidate_lists]
    filtered = [cand for cand in filtered if cand]
    if not filtered:
        return 0
    filtered.sort(key=lambda x: (len(x), x))
    crown_to_seed: Dict[int, int] = {}

    def _augment(seed_i: int, seen: Set[int]) -> bool:
        for crown_id in filtered[seed_i]:
            if crown_id in seen:
                continue
            seen.add(crown_id)
            if crown_id not in crown_to_seed or _augment(crown_to_seed[crown_id], seen):
                crown_to_seed[crown_id] = seed_i
                return True
        return False

    matched = 0
    for seed_i in range(len(filtered)):
        if _augment(seed_i, set()):
            matched += 1
    return int(matched)

def _pooled_selection_summary(
    pooled_score: Dict[str, float],
    tile_metrics: Sequence[Dict[str, float]],
) -> Dict[str, float]:
    if not tile_metrics:
        raise ValueError("Calibration tile metrics empty.")
    tile_f1 = np.asarray([float(m["F1"]) for m in tile_metrics], dtype=float)
    return {
        "selection_F1_pooled": float(pooled_score["F1"]),
        "selection_Recall_pooled": float(pooled_score["Recall"]),
        "selection_Precision_pooled": float(pooled_score["Precision"]),
        "selection_TP_total": int(pooled_score["TP"]),
        "selection_FN_total": int(pooled_score["FN"]),
        "selection_FP_total": int(pooled_score["FP"]),
        "selection_FP_outside_total": int(pooled_score["FP_outside"]),
        "selection_DUP_total": int(pooled_score["DUP"]),
        "tile_F1_macro_mean": float(np.mean(tile_f1)),
        "tile_F1_macro_std": float(np.std(tile_f1, ddof=0)),
        "n_calibration_tiles": int(len(tile_metrics)),
    }

def evaluate_seed_indices_partitioned(
    seed_indices: np.ndarray,
    membership: CrownMembershipIndex,
    point_tile_ids_arr: np.ndarray,
    target_ids: Set[int],
    background_tile_ids: Set[int],
    split_name: str,
) -> Dict[str, float]:
    seed_indices = np.asarray(seed_indices, dtype=int)
    primary = membership.primary[seed_indices] if len(seed_indices) else np.empty(0, dtype=int)
    seed_tiles = point_tile_ids_arr[seed_indices] if len(seed_indices) else np.empty(0, dtype=int)
    target_set = set(map(int, target_ids))
    if not target_set:
        raise ValueError(f"{split_name}: target crown set empty.")
    target_arr = np.array(sorted(target_set), dtype=int)

    unique_target = primary >= 0
    unique_target &= np.isin(primary, target_arr)
    unique_ids = primary[unique_target]
    unique_counts = {}
    if len(unique_ids):
        ids, counts = np.unique(unique_ids, return_counts=True)
        unique_counts = {int(i): int(c) for i, c in zip(ids, counts)}
    matched_targets = set(unique_counts)
    unique_target_seed_count = int(len(unique_ids))

    ambiguous_target_lists: List[Tuple[int, ...]] = []
    ambiguous_target_seed_count = 0
    ignored_ambiguous_mixed = 0
    ambiguous_seed_positions = np.where(primary == -2)[0]
    for local_pos in ambiguous_seed_positions:
        global_point_idx = int(seed_indices[local_pos])
        candidates = tuple(map(int, membership.ambiguous_candidates.get(global_point_idx, ())))
        if not candidates:
            continue
        target_candidates = tuple(c for c in candidates if c in target_set)
        if not target_candidates:
            continue
        if len(target_candidates) != len(candidates):
            ignored_ambiguous_mixed += 1
            continue
        ambiguous_target_seed_count += 1
        ambiguous_target_lists.append(target_candidates)

    available_targets = target_set - matched_targets
    newly_matched = _maximum_new_crown_matches(ambiguous_target_lists, available_targets)
    tp = int(len(matched_targets) + newly_matched)
    fn = int(len(target_set) - tp)
    dup = int((unique_target_seed_count + ambiguous_target_seed_count) - tp)

    outside_mask = primary == -1
    bg_tiles = np.array(sorted(map(int, background_tile_ids)), dtype=int)
    fp_outside = int(np.sum(outside_mask & np.isin(seed_tiles, bg_tiles)))
    fp = int(fp_outside + dup)
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    f1 = (
        2.0 * precision * recall / (precision + recall)
        if (precision + recall) > 0 else 0.0
    )

    unique_other = int(np.sum((primary >= 0) & ~np.isin(primary, target_arr)))
    ambiguous_other = int(np.sum(primary == -2)) - ambiguous_target_seed_count - ignored_ambiguous_mixed
    ignored_inside_other_crowns = unique_other + max(0, ambiguous_other)
    ignored_outside_other_tiles = int(np.sum(outside_mask & ~np.isin(seed_tiles, bg_tiles)))

    return {
        "split": split_name,
        "n_seeds_total_scene": int(len(seed_indices)),
        "Evaluated_predictions_in_split": int(tp + fp),
        "n_crowns": int(len(target_set)),
        "TP": tp,
        "FN": fn,
        "FP": fp,
        "FP_outside": fp_outside,
        "DUP": dup,
        "Recall": recall,
        "Precision": precision,
        "F1": f1,
        "Omission_percent": 100.0 * (1.0 - recall),
        "Commission_percent": 100.0 * (1.0 - precision),
        "Ignored_inside_other_crowns": int(ignored_inside_other_crowns),
        "Ignored_ambiguous_mixed_membership": int(ignored_ambiguous_mixed),
        "Ignored_outside_other_tiles": ignored_outside_other_tiles,
    }

def evaluate_indices_for_split(
    cfg: SLICConfig,
    seed_indices: np.ndarray,
    itc: gpd.GeoDataFrame,
    partition: TilePartition,
    target_ids: Set[int],
    background_tile_ids: Set[int],
    split_name: str,
) -> Dict[str, float]:
    membership = get_cached_point_crown_memberships(cfg, itc)
    tile_ids = get_cached_point_tile_ids(cfg, partition)
    return evaluate_seed_indices_partitioned(
        seed_indices,
        membership,
        tile_ids,
        target_ids,
        background_tile_ids,
        split_name,
    )

def _round_radius(radius_m: float) -> float:
    step = float(LMF_RADIUS_ROUND_M)
    return float(round(radius_m / step) * step)

def factors_to_radius_table(
    factors: Sequence[float],
    median_radius_m: float,
    stage: str,
) -> pd.DataFrame:
    rows = []
    seen = set()
    for factor in factors:
        factor = float(factor)
        radius = _round_radius(factor * median_radius_m)
        radius = max(radius, LMF_RADIUS_ROUND_M)
        key = round(radius, 8)
        if key in seen:
            continue
        seen.add(key)
        rows.append({
            "stage": stage,
            "factor": factor,
            "median_crown_radius_m": median_radius_m,
            "lmf_radius_m": radius,
            "lmf_diameter_m": 2.0 * radius,
        })
    return pd.DataFrame(rows).sort_values("lmf_radius_m").reset_index(drop=True)

def make_coarse_radius_table(sample: TileSample) -> pd.DataFrame:
    return factors_to_radius_table(
        LMF_COARSE_FACTORS,
        sample.median_crown_radius_m,
        "coarse",
    )

def make_fine_radius_table(
    best_factor: float,
    sample: TileSample,
) -> pd.DataFrame:
    start = max(LMF_FACTOR_MIN, best_factor - LMF_FINE_HALF_WIDTH)
    stop = min(LMF_FACTOR_MAX, best_factor + LMF_FINE_HALF_WIDTH)
    factors = np.arange(
        start,
        stop + LMF_FINE_FACTOR_STEP / 2.0,
        LMF_FINE_FACTOR_STEP,
    )
    return factors_to_radius_table(
        factors,
        sample.median_crown_radius_m,
        "fine",
    )

def build_stage1_configs(raster_area: float) -> List[SLICConfig]:
    return unique_configs([
        SLICConfig(
            n_segments_from_equivalent_diameter(raster_area, diameter),
            SLIC_STAGE1_COMPACTNESS,
            SLIC_STAGE1_SIGMA,
            source=f"stage1_target_{diameter:.2f}m",
        )
        for diameter in SLIC_TARGET_SP_DIAMETERS_M
    ])


def build_stage2_configs(top_stage1: Sequence[SLICConfig]) -> List[SLICConfig]:
    configs = []
    for base in top_stage1:
        for compactness in SLIC_COMPACTNESS_VALUES:
            for sigma in SLIC_SIGMA_VALUES:
                configs.append(
                    SLICConfig(
                        n_segments=base.n_segments,
                        compactness=float(compactness),
                        sigma=float(sigma),
                        source=f"stage2_from_{base.config_id}",
                    )
                )
    return unique_configs(configs)

def _coarse_radius_table_signature(radius_table: pd.DataFrame) -> str:
    required = ["factor", "lmf_radius_m", "lmf_diameter_m"]
    missing = [c for c in required if c not in radius_table.columns]
    if missing:
        raise RuntimeError(f"Coarse radius table is missing columns: {missing}")
    payload = radius_table[required].astype(float).round(10).to_dict(orient="records")
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()

def _coarse_provenance(sample: TileSample, radius_table: pd.DataFrame) -> dict:
    _, bank_hash = build_shared_weight_bank()
    return {
        "dataset_signature": ACTIVE_DATASET_SIGNATURE,
        "split_signature": sample.split_signature,
        "feature_pipeline_signature": FEATURE_PIPELINE_SIGNATURE,
        "weight_bank_hash": bank_hash,
        "coarse_radius_table_signature": _coarse_radius_table_signature(radius_table),
    }

def _validate_reused_coarse_results(
    coarse_df: pd.DataFrame,
    candidates: Sequence[SLICConfig],
    sample: TileSample,
    radius_table: pd.DataFrame,
    method_label: str,
) -> pd.DataFrame:
    required = {
        "config_id", "radius_factor", "radius_m",
        "dataset_signature", "split_signature",
        "feature_pipeline_signature", "weight_bank_hash",
        "coarse_radius_table_signature",
    }
    missing_columns = sorted(required - set(coarse_df.columns))
    if missing_columns:
        raise RuntimeError(
            f"{method_label}: reused Block 14 file lacks provenance columns: "
            + ", ".join(missing_columns)
        )

    expected = _coarse_provenance(sample, radius_table)
    for key, expected_value in expected.items():
        observed = set(coarse_df[key].dropna().astype(str))
        if observed != {str(expected_value)}:
            raise RuntimeError(
                f"{method_label}: stale/incompatible Block 14 results for {key}; "
                f"expected {expected_value}, observed {sorted(observed)}"
            )

    candidate_ids = {cfg.config_id for cfg in candidates}
    filtered = coarse_df.loc[
        coarse_df["config_id"].astype(str).isin(candidate_ids)
    ].copy()
    missing_ids = candidate_ids - set(filtered["config_id"].astype(str))
    if missing_ids:
        raise RuntimeError(
            f"{method_label}: Block 14 coarse rows are missing configs: "
            + ", ".join(sorted(missing_ids))
        )

    expected_pairs = radius_table[["factor", "lmf_radius_m"]].astype(float).to_numpy()
    expected_pairs = expected_pairs[np.lexsort((expected_pairs[:, 1], expected_pairs[:, 0]))]
    for config_id in sorted(candidate_ids):
        group = filtered.loc[filtered["config_id"].astype(str) == config_id]
        observed_pairs = group[["radius_factor", "radius_m"]].astype(float).to_numpy()
        observed_pairs = observed_pairs[np.lexsort((observed_pairs[:, 1], observed_pairs[:, 0]))]
        if observed_pairs.shape != expected_pairs.shape or not np.allclose(
            observed_pairs, expected_pairs, rtol=0.0, atol=1e-9
        ):
            raise RuntimeError(
                f"{method_label}: {config_id} does not contain the complete "
                f"{len(expected_pairs)}-radius Block 14 coarse grid."
            )
    return filtered

def _screen_scasopt_slic_configs_blocked_calibration(
    configs: Sequence[SLICConfig],
    sample: TileSample,
    calibration_groups: Sequence[CalibrationTileGroup],
    itc: gpd.GeoDataFrame,
    partition: TilePartition,
    out_dir: Path,
    stage: str,
) -> pd.DataFrame:
    ensure_dir(out_dir)
    radius_table = make_coarse_radius_table(sample)
    provenance = _coarse_provenance(sample, radius_table)
    rows = []
    all_rows = []
    tile_rows = []

    for cfg in configs:
        build_slic_metric_package(cfg)
        summaries, fdf = evaluate_cfg_radii_blocked_calibration(
            mode=SELECTION_MODE,
            stage=f"slic_prescreen_{stage}",
            cfg=cfg,
            radius_table=radius_table,
            calibration_groups=calibration_groups,
            itc=itc,
            partition=partition,
            n_iter=N_WEIGHT_CANDIDATES_COARSE,
            sample_split_signature=sample.split_signature,
        )
        summaries = [dict(s, **provenance) for s in summaries]
        all_rows.extend(summaries)
        if not fdf.empty:
            fdf = fdf.copy()
            for key, value in provenance.items():
                fdf[key] = value
            tile_rows.append(fdf)
        ranked = pd.DataFrame(summaries).sort_values(
            ["selection_F1_pooled", "tile_F1_macro_std", "selection_Recall_pooled", "selection_Precision_pooled"],
            ascending=[False, True, False, False],
        )
        row = ranked.iloc[0].to_dict()
        row["screen_stage"] = stage
        row.update(provenance)
        rows.append(row)
        print(
            f"SCASopt-LMF {stage} | {cfg.config_id} | "
            f"best pooled calibration F1={row['selection_F1_pooled']:.4f}"
        )

    sort_cols = [
        "selection_F1_pooled", "tile_F1_macro_std",
        "selection_Recall_pooled", "selection_Precision_pooled",
    ]
    df = pd.DataFrame(rows).sort_values(
        sort_cols, ascending=[False, True, False, False],
    )
    full_df = pd.DataFrame(all_rows).sort_values(
        sort_cols, ascending=[False, True, False, False],
    )
    df.to_csv(out_dir / f"{stage}_ranked_summary.csv", index=False)
    full_df.to_csv(out_dir / f"{stage}_full_coarse_summary.csv", index=False)
    if tile_rows:
        pd.concat(tile_rows, ignore_index=True).to_csv(
            out_dir / f"{stage}_calibration_tile_diagnostics.csv", index=False,
        )
    return df

def _configs_from_ranked_ids(
    ranked: pd.DataFrame,
    configs: Sequence[SLICConfig],
    n: int,
) -> List[SLICConfig]:
    lookup = {cfg.config_id: cfg for cfg in configs}
    ids = ranked["config_id"].astype(str).head(int(n)).tolist()
    return [lookup[x] for x in ids]

def build_candidate_pools(
    sample: TileSample,
    calibration_groups: Sequence[CalibrationTileGroup],
    itc: gpd.GeoDataFrame,
    partition: TilePartition,
    raster_area: float,
) -> Dict[str, List[SLICConfig]]:
    root = EXPERIMENT_ROOT / "slic_prescreen"
    stage1 = build_stage1_configs(raster_area)
    ensure_dir(root)
    pd.DataFrame([{
        **asdict(cfg),
        "config_id": cfg.config_id,
        "target_equivalent_diameter_m": equivalent_diameter_from_sp_area(
            raster_area / cfg.n_segments
        ),
    } for cfg in stage1]).to_csv(root / "stage1_slic_design.csv", index=False)

    scas_dir = root / "scasopt"
    stage1_ranked = _screen_scasopt_slic_configs_blocked_calibration(
        stage1, sample, calibration_groups, itc, partition, scas_dir, "stage1"
    )
    selected_stage1 = _configs_from_ranked_ids(
        stage1_ranked, stage1, SLIC_TOP_N_STAGE1_SIZES
    )
    stage2 = build_stage2_configs(selected_stage1)
    stage2_ranked = _screen_scasopt_slic_configs_blocked_calibration(
        stage2, sample, calibration_groups, itc, partition, scas_dir, "stage2"
    )
    selected = _configs_from_ranked_ids(
        stage2_ranked, stage2, MAX_SLIC_CANDIDATES_PER_MODE
    )
    write_json(root / "candidate_pools.json", {
        "method": "SCASopt-LMF",
        "physical_scales_m": SLIC_TARGET_SP_DIAMETERS_M,
        "compactness": SLIC_COMPACTNESS_VALUES,
        "sigma": SLIC_SIGMA_VALUES,
        "selected_slic_configs": [asdict(cfg) for cfg in selected],
    })
    return {"SCASopt-LMF": selected}

_WEIGHT_BANK_CACHE = None
_WEIGHT_BANK_HASH = None

def build_shared_weight_bank() -> Tuple[np.ndarray, str]:
    global _WEIGHT_BANK_CACHE, _WEIGHT_BANK_HASH

    if _WEIGHT_BANK_CACHE is not None:
        return _WEIGHT_BANK_CACHE, _WEIGHT_BANK_HASH

    total = int(WEIGHT_BANK_TOTAL)
    if total < 1:
        raise ValueError("WEIGHT_BANK_TOTAL must be at least 1.")

    bank = np.empty((total, len(COMPONENTS)), dtype=np.float64)
    bank[0] = EQUAL_WEIGHTS

    if total > 1:
        rng = np.random.default_rng(WEIGHT_BANK_RANDOM_SEED)
        bank[1:] = rng.dirichlet(
            np.ones(len(COMPONENTS), dtype=np.float64),
            size=total - 1,
        )

    if np.any(bank < 0):
        raise RuntimeError("The weight bank contains negative values.")
    if not np.allclose(bank.sum(axis=1), 1.0, atol=1e-12):
        raise RuntimeError("Weight vectors must sum to one.")
    if not np.allclose(bank[0], EQUAL_WEIGHTS, atol=0.0):
        raise RuntimeError("The first weight-bank vector must use equal weights.")

    bank_hash = hashlib.sha256(bank.tobytes()).hexdigest()
    _WEIGHT_BANK_CACHE = bank
    _WEIGHT_BANK_HASH = bank_hash
    return bank, bank_hash

def _selection_candidate_key(
    pooled_f1: float,
    macro_f1_std: float,
    pooled_recall: float,
    pooled_precision: float,
    weight_index: int,
):
    return (
        float(pooled_f1),
        -float(macro_f1_std),
        float(pooled_recall),
        float(pooled_precision),
        -int(weight_index),
    )

def _scas_selection_signature(
    cfg: SLICConfig,
    radius_m: float,
    calibration_groups: Sequence[CalibrationTileGroup],
    split_signature: str,
    weight_bank_hash: str,
) -> str:
    payload = {
        "protocol": WEIGHT_SELECTION_PROTOCOL_VERSION,
        "scoring_protocol": SCORING_PROTOCOL_VERSION,
        "slic_cache_protocol": SLIC_CACHE_PROTOCOL_VERSION,
        "feature_pipeline_signature": FEATURE_PIPELINE_SIGNATURE,
        "dataset_signature": ACTIVE_DATASET_SIGNATURE,
        "config": {
            "n_segments": int(cfg.n_segments),
            "compactness": float(cfg.compactness),
            "sigma": float(cfg.sigma),
        },
        "radius_m": round(float(radius_m), 6),
        "split_signature": split_signature,
        "calibration_groups": [
            {
                "group_id": int(g.group_id),
                "crown_ids": sorted(map(int, g.crown_ids)),
                "tile_ids": sorted(map(int, g.tile_ids)),
            }
            for g in calibration_groups
        ],
        "weight_bank_hash": weight_bank_hash,
        "weight_bank_total": int(WEIGHT_BANK_TOTAL),
        "objective": "pooled_F1",
        "tol": float(TOL),
        "components": COMPONENTS,
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True).encode("utf-8")
    ).hexdigest()

def _scas_selection_cache_path(
    cfg: SLICConfig,
    radius_m: float,
    signature: str,
) -> Path:
    radius_tag = str(round(float(radius_m), 3)).replace(".", "p")
    return (
        EXPERIMENT_ROOT
        / "search_cache"
        / WEIGHT_SELECTION_PROTOCOL_VERSION
        / cfg.config_id
        / f"r{radius_tag}_{signature[:20]}.json"
    )

def _load_scas_selection_cache(path: Path, signature: str):
    if not (REUSE_SEARCH_CACHE and path.exists()):
        return None
    try:
        obj = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None
    if obj.get("cache_signature") != signature:
        return None
    summary = obj["summary"]
    tile_df = pd.DataFrame(obj["tile_rows"])
    return summary, tile_df

def _save_scas_selection_cache(
    path: Path,
    signature: str,
    summary: dict,
    tile_df: pd.DataFrame,
    convergence: list,
):
    ensure_dir(path.parent)
    write_json(path, {
        "cache_signature": signature,
        "protocol": WEIGHT_SELECTION_PROTOCOL_VERSION,
        "summary": summary,
        "tile_rows": tile_df.to_dict(orient="records"),
        "convergence": convergence,
    })

def _calibration_tile_contexts(
    cfg: SLICConfig,
    calibration_groups: Sequence[CalibrationTileGroup],
    itc: gpd.GeoDataFrame,
    partition: TilePartition,
):
    membership = get_cached_point_crown_memberships(cfg, itc)
    tile_ids_arr = get_cached_point_tile_ids(cfg, partition)
    return [
        {
            "group": group,
            "membership": membership,
            "tile_ids_arr": tile_ids_arr,
        }
        for group in calibration_groups
    ]

def _summarize_weight_candidate(
    seed_idx: np.ndarray,
    contexts,
):
    if not contexts:
        raise ValueError("Calibration tile contexts empty.")
    membership = contexts[0]["membership"]
    tile_ids_arr = contexts[0]["tile_ids_arr"]
    pooled_targets: Set[int] = set()
    pooled_tiles: Set[int] = set()
    tile_metrics = []
    for ctx in contexts:
        group = ctx["group"]
        pooled_targets |= set(group.crown_ids)
        pooled_tiles |= set(group.tile_ids)
        score = evaluate_seed_indices_partitioned(
            seed_idx, membership, tile_ids_arr,
            group.crown_ids, group.tile_ids, "calibration_tile",
        )
        tile_metrics.append(score)

    pooled_score = evaluate_seed_indices_partitioned(
        seed_idx, membership, tile_ids_arr,
        pooled_targets, pooled_tiles, "calibration_pooled",
    )
    return {
        **_pooled_selection_summary(pooled_score, tile_metrics),
        "tile_metrics": tile_metrics,
        "pooled_score": pooled_score,
    }

def evaluate_cfg_radii_blocked_calibration(
    mode: str,
    stage: str,
    cfg: SLICConfig,
    radius_table: pd.DataFrame,
    calibration_groups: Sequence[CalibrationTileGroup],
    itc: gpd.GeoDataFrame,
    partition: TilePartition,
    n_iter: int,
    sample_split_signature: str,
) -> Tuple[List[dict], pd.DataFrame]:
    if int(n_iter) != int(WEIGHT_BANK_TOTAL):
        raise ValueError(
            f"This protocol requires exactly {WEIGHT_BANK_TOTAL} weight candidates; received n_iter={n_iter}."
        )

    bank, bank_hash = build_shared_weight_bank()
    radius_rows = []
    seen_r = set()
    for _, rr in radius_table.iterrows():
        r = float(rr["lmf_radius_m"])
        if round(r, 8) in seen_r:
            continue
        seen_r.add(round(r, 8))
        radius_rows.append({
            "radius_factor": float(rr["factor"]),
            "radius_m": r,
            "diameter_m": 2.0 * r,
        })

    radii = [x["radius_m"] for x in radius_rows]
    runtime = get_runtime(cfg, radii)
    matrix = np.asarray(runtime["matrix"], dtype=np.float64)
    contexts = _calibration_tile_contexts(cfg, calibration_groups, itc, partition)

    cached = {}
    missing = []
    for rr in radius_rows:
        sig = _scas_selection_signature(
            cfg, rr["radius_m"], calibration_groups,
            sample_split_signature, bank_hash,
        )
        path = _scas_selection_cache_path(cfg, rr["radius_m"], sig)
        obj = _load_scas_selection_cache(path, sig)
        if obj is None:
            missing.append((rr, sig, path))
        else:
            cached[rr["radius_m"]] = obj

    trackers = {}
    for rr, sig, path in missing:
        trackers[rr["radius_m"]] = {
            "rr": rr,
            "signature": sig,
            "path": path,
            "best_key": None,
            "best_index": None,
            "best_weights": None,
            "best_stats": None,
            "convergence": [],
        }

    checkpoints = set(
        int(x) for x in WEIGHT_CONVERGENCE_CHECKPOINTS
        if 1 <= int(x) <= len(bank)
    )
    checkpoints.add(len(bank))

    if missing:
        batch_size = max(1, int(WEIGHT_BATCH_SIZE))
        for start in range(0, len(bank), batch_size):
            stop = min(len(bank), start + batch_size)
            chunk = bank[start:stop]
            values_chunk = np.empty((matrix.shape[0], len(chunk)), dtype=np.float64)
            for local_idx, w in enumerate(chunk):
                values_chunk[:, local_idx] = np.clip(matrix @ w, 0.0, 1.0)

            for rr, _, _ in missing:
                radius_m = rr["radius_m"]
                selected_matrix = extract_lmf_seed_matrix(
                    values_chunk, runtime["neighbors"][radius_m]
                )
                tr = trackers[radius_m]
                for local_idx in range(len(chunk)):
                    weight_index = start + local_idx
                    seed_idx = np.flatnonzero(selected_matrix[:, local_idx])
                    stats = _summarize_weight_candidate(seed_idx, contexts)
                    key = _selection_candidate_key(
                        stats["selection_F1_pooled"],
                        stats["tile_F1_macro_std"],
                        stats["selection_Recall_pooled"],
                        stats["selection_Precision_pooled"],
                        weight_index,
                    )
                    if tr["best_key"] is None or key > tr["best_key"]:
                        tr["best_key"] = key
                        tr["best_index"] = int(weight_index)
                        tr["best_weights"] = bank[weight_index].copy()
                        tr["best_stats"] = stats

                    count = weight_index + 1
                    if count in checkpoints:
                        tr["convergence"].append({
                            "n_candidates": int(count),
                            "best_selection_F1_pooled": float(tr["best_key"][0]),
                            "best_weight_index": int(tr["best_index"]),
                        })

            if stop == len(bank) or stop % 100 == 0:
                print(f"    {cfg.config_id}: weight bank {stop}/{len(bank)} evaluated")

    summaries = []
    tile_frames = []
    for rr in radius_rows:
        radius_m = rr["radius_m"]
        if radius_m in cached:
            summary, tile_df = cached[radius_m]
            summaries.append(summary)
            tile_frames.append(tile_df)
            continue

        tr = trackers[radius_m]
        best_stats = tr["best_stats"]
        best_weights = np.asarray(tr["best_weights"], dtype=float)
        best_index = int(tr["best_index"])

        summary = {
            "mode": mode,
            "stage": stage,
            "config_id": cfg.config_id,
            **asdict(cfg),
            "radius_factor": rr["radius_factor"],
            "radius_m": radius_m,
            "diameter_m": rr["diameter_m"],
            "selection_F1_pooled": best_stats["selection_F1_pooled"],
            "selection_Recall_pooled": best_stats["selection_Recall_pooled"],
            "selection_Precision_pooled": best_stats["selection_Precision_pooled"],
            "selection_TP_total": int(best_stats["selection_TP_total"]),
            "selection_FN_total": int(best_stats["selection_FN_total"]),
            "selection_FP_total": int(best_stats["selection_FP_total"]),
            "selection_FP_outside_total": int(best_stats["selection_FP_outside_total"]),
            "selection_DUP_total": int(best_stats["selection_DUP_total"]),
            "tile_F1_macro_mean": best_stats["tile_F1_macro_mean"],
            "tile_F1_macro_std": best_stats["tile_F1_macro_std"],
            "n_calibration_tiles": int(len(calibration_groups)),
            "selected_weight_index": best_index,
            "weight_bank_total": int(len(bank)),
            "weight_bank_hash": bank_hash,
            "weight_protocol": WEIGHT_SELECTION_PROTOCOL_VERSION,
        }
        for c, w in zip(COMPONENTS, best_weights):
            summary[f"w_{c}"] = float(w)

        tile_rows = []
        for group, metrics in zip(calibration_groups, best_stats["tile_metrics"]):
            row = {
                "mode": mode,
                "stage": stage,
                "config_id": cfg.config_id,
                **asdict(cfg),
                "radius_factor": rr["radius_factor"],
                "radius_m": radius_m,
                "diameter_m": rr["diameter_m"],
                "group_id": int(group.group_id),
                "tile_ids": ",".join(map(str, sorted(group.tile_ids))),
                "selected_weight_index": best_index,
                **{f"tile_{k}": v for k, v in metrics.items() if k != "split"},
            }
            for c, w in zip(COMPONENTS, best_weights):
                row[f"w_{c}"] = float(w)
            tile_rows.append(row)

        tile_df = pd.DataFrame(tile_rows)
        _save_scas_selection_cache(
            tr["path"], tr["signature"], summary, tile_df, tr["convergence"]
        )
        summaries.append(summary)
        tile_frames.append(tile_df)

    return summaries, pd.concat(tile_frames, ignore_index=True)

def _selection_weights(selection: dict) -> np.ndarray:
    missing = [f"w_{c}" for c in COMPONENTS if f"w_{c}" not in selection]
    if missing:
        raise KeyError(
            "Missing SCAS weights in the selected configuration: " + ", ".join(missing)
        )
    w = np.asarray([selection[f"w_{c}"] for c in COMPONENTS], dtype=float)
    if np.any(w < 0) or not np.isclose(w.sum(), 1.0, atol=1e-10):
        raise RuntimeError(f"Invalid selected weight vector: sum={w.sum()}")
    return w

def run_adaptive_selection(
    mode: str,
    candidates: Sequence[SLICConfig],
    sample: TileSample,
    calibration_groups: Sequence[CalibrationTileGroup],
    itc: gpd.GeoDataFrame,
    partition: TilePartition,
) -> dict:
    mode_dir = EXPERIMENT_ROOT / "scasopt_lmf" / "selection"
    ensure_dir(mode_dir)

    coarse_table = make_coarse_radius_table(sample)
    coarse_table.to_csv(mode_dir / "adaptive_lmf_coarse_radii.csv", index=False)

    prescreen_dir = EXPERIMENT_ROOT / "slic_prescreen" / "scasopt"
    coarse_source = prescreen_dir / "stage2_full_coarse_summary.csv"
    coarse_tile_source = prescreen_dir / "stage2_calibration_tile_diagnostics.csv"
    if not coarse_source.exists():
        raise FileNotFoundError(
            "Block 14 SCASopt stage-2 coarse results are required before block 15: "
            f"{coarse_source}"
        )

    candidate_ids = {cfg.config_id for cfg in candidates}
    coarse_table = make_coarse_radius_table(sample)
    coarse_df = pd.read_csv(coarse_source)
    coarse_df = _validate_reused_coarse_results(
        coarse_df, candidates, sample, coarse_table, "SCASopt-LMF"
    )
    coarse_df = coarse_df.sort_values(
        ["selection_F1_pooled", "tile_F1_macro_std", "selection_Recall_pooled", "selection_Precision_pooled"],
        ascending=[False, True, False, False],
    )
    coarse_df.to_csv(mode_dir / "coarse_selection_summary.csv", index=False)
    if coarse_tile_source.exists():
        coarse_tile_df = pd.read_csv(coarse_tile_source)
        coarse_tile_df = coarse_tile_df.loc[
            coarse_tile_df["config_id"].astype(str).isin(candidate_ids)
        ].copy()
        coarse_tile_df.to_csv(
            mode_dir / "coarse_calibration_tile_diagnostics.csv", index=False
        )
    write_json(mode_dir / "coarse_reuse_manifest.json", {
        "source": str(coarse_source),
        "source_stage": "block14_scasopt_stage2",
        "coarse_recomputed": False,
        "methodology_changed": False,
        "candidate_config_ids": sorted(candidate_ids),
        **_coarse_provenance(sample, coarse_table),
    })

    print(f"Reused cached coarse LMF results: {mode}")
    for _, summary in coarse_df.iterrows():
        print(
            f"{summary['config_id']} | factor={summary['radius_factor']:.2f} | "
            f"r={summary['radius_m']:.2f} m | pooled calibration F1={summary['selection_F1_pooled']:.4f} | "
            f"w_idx={int(summary['selected_weight_index'])}"
        )

    best_cfg_rows = (
        coarse_df.sort_values(
            ["selection_F1_pooled", "tile_F1_macro_std", "selection_Recall_pooled", "selection_Precision_pooled"],
            ascending=[False, True, False, False],
        )
        .groupby("config_id", as_index=False)
        .first()
        .sort_values(
            ["selection_F1_pooled", "tile_F1_macro_std", "selection_Recall_pooled", "selection_Precision_pooled"],
            ascending=[False, True, False, False],
        )
        .head(TOP_N_SLIC_FOR_FINE)
    )

    cfg_lookup = {cfg.config_id: cfg for cfg in candidates}
    fine_summaries = []
    fine_tile_rows = []
    fine_radius_tables = []
    print(f"SCASopt fine LMF selection using pooled calibration F1: {mode}")

    for _, best_cfg_row in best_cfg_rows.iterrows():
        cfg = cfg_lookup[best_cfg_row["config_id"]]
        fine_table = make_fine_radius_table(float(best_cfg_row["radius_factor"]), sample)
        fine_table["config_id"] = cfg.config_id
        fine_radius_tables.append(fine_table)
        summaries, fdf = evaluate_cfg_radii_blocked_calibration(
            mode=mode,
            stage="fine",
            cfg=cfg,
            radius_table=fine_table,
            calibration_groups=calibration_groups,
            itc=itc,
            partition=partition,
            n_iter=N_WEIGHT_CANDIDATES_FINE,
            sample_split_signature=sample.split_signature,
        )
        fine_summaries.extend(summaries)
        fine_tile_rows.append(fdf)
        for summary in summaries:
            print(
                f"{cfg.config_id} | factor={summary['radius_factor']:.2f} | "
                f"r={summary['radius_m']:.2f} m | pooled calibration F1={summary['selection_F1_pooled']:.4f} | "
                f"w_idx={summary['selected_weight_index']}"
            )

    fine_df = pd.DataFrame(fine_summaries).sort_values(
        ["selection_F1_pooled", "tile_F1_macro_std", "selection_Recall_pooled", "selection_Precision_pooled"],
        ascending=[False, True, False, False],
    )
    fine_df.to_csv(mode_dir / "fine_selection_summary.csv", index=False)
    pd.concat(fine_tile_rows, ignore_index=True).to_csv(
        mode_dir / "fine_calibration_tile_diagnostics.csv", index=False
    )
    pd.concat(fine_radius_tables, ignore_index=True).to_csv(
        mode_dir / "adaptive_lmf_fine_radii.csv", index=False
    )

    winner = fine_df.iloc[0].to_dict()
    selected_weights = _selection_weights(winner)
    if not np.isclose(selected_weights.sum(), 1.0, atol=1e-10):
        raise RuntimeError("Final blocked-calibration-selected weights sum != 1")
    write_json(mode_dir / "selected_slic_lmf_weights.json", winner)
    return winner

def load_adaptive_selection() -> dict:
    path = (
        EXPERIMENT_ROOT
        / "scasopt_lmf"
        / "selection"
        / "selected_slic_lmf_weights.json"
    )
    if not path.exists():
        raise FileNotFoundError(f"Adaptive selection result not found: {path}")
    return json.loads(path.read_text(encoding="utf-8"))

def run_protocol_self_tests():
    bank, bank_hash = build_shared_weight_bank()
    assert bank.shape == (WEIGHT_BANK_TOTAL, len(COMPONENTS))
    assert np.allclose(bank[0], EQUAL_WEIGHTS)
    assert np.allclose(bank.sum(axis=1), 1.0, atol=1e-12)
    assert len(bank_hash) == 64

    k0 = _selection_candidate_key(0.8, 0.02, 0.8, 0.8, 0)
    k1 = _selection_candidate_key(0.8, 0.02, 0.8, 0.8, 1)
    assert k0 > k1

    membership = CrownMembershipIndex(
        primary=np.asarray([0, 1, -1, 1], dtype=int),
        ambiguous_candidates={},
    )
    tile_ids = np.asarray([2, 2, 2, 2], dtype=int)
    idx = np.arange(4, dtype=int)
    test = evaluate_seed_indices_partitioned(
        idx, membership, tile_ids, {1}, {2}, "self_test_final_test"
    )
    assert test["TP"] == 1 and test["DUP"] == 1
    assert test["FP_outside"] == 1 and test["FP"] == 2
    cal = evaluate_seed_indices_partitioned(
        idx, membership, tile_ids, {0}, {1}, "self_test_calibration"
    )
    assert cal["TP"] == 1 and cal["FP"] == 0

    overlap_membership = CrownMembershipIndex(
        primary=np.asarray([-2, -2, -2], dtype=int),
        ambiguous_candidates={0: (10, 11), 1: (10, 11), 2: (10, 11)},
    )
    overlap_score = evaluate_seed_indices_partitioned(
        np.arange(3), overlap_membership, np.asarray([1, 1, 1]),
        {10, 11}, {1}, "self_test_overlap"
    )
    assert overlap_score["TP"] == 2
    assert overlap_score["FN"] == 0
    assert overlap_score["DUP"] == 1

    m1 = {"TP": 9, "FN": 1, "FP": 1, "FP_outside": 1, "DUP": 0, "Recall": 0.9, "Precision": 0.9, "F1": 0.9}
    m2 = {"TP": 1, "FN": 9, "FP": 9, "FP_outside": 9, "DUP": 0, "Recall": 0.1, "Precision": 0.1, "F1": 0.1}
    pooled_score = {"TP": 10, "FN": 10, "FP": 10, "FP_outside": 10, "DUP": 0, "Recall": 0.5, "Precision": 0.5, "F1": 0.5}
    pooled_summary = _pooled_selection_summary(pooled_score, [m1, m2])
    assert np.isclose(pooled_summary["selection_F1_pooled"], 0.5)

    print("Protocol self-tests passed")

def _cfg_from_selection(
    selection: dict,
    candidates: Sequence[SLICConfig],
) -> SLICConfig:
    lookup = {cfg.config_id: cfg for cfg in candidates}
    config_id = selection["config_id"]
    if config_id not in lookup:
        raise KeyError(f"Selected SLIC configuration is not in the candidate list: {config_id}")
    return lookup[config_id]

def _evaluate_three_tile_splits(
    cfg: SLICConfig,
    seed_indices: np.ndarray,
    sample: TileSample,
    partition: TilePartition,
    itc: gpd.GeoDataFrame,
    stage: str,
) -> List[dict]:
    specs = [
        ("calibration", sample.calibration_ids, partition.calibration_tile_ids),
        ("internal_validation", sample.internal_validation_ids, partition.internal_validation_tile_ids),
        ("final_test", sample.final_test_ids, partition.final_test_tile_ids),
    ]
    rows = []
    for split_name, target_ids, bg_tiles in specs:
        summary = evaluate_indices_for_split(
            cfg, seed_indices, itc, partition,
            target_ids, bg_tiles, split_name,
        )
        rows.append({"stage": stage, **summary})
    return rows

def _save_seed_layer(
    path: Path,
    layer: str,
    points: gpd.GeoDataFrame,
    values: np.ndarray,
    seed_indices: np.ndarray,
    mode: str,
    radius_factor: float,
    radius_m: float,
    cfg: SLICConfig,
    itc: gpd.GeoDataFrame,
    partition: TilePartition,
    decision: Optional[str] = None,
):
    seed_indices = np.asarray(seed_indices, dtype=int)
    if len(seed_indices) == 0:
        remove_if_exists(path)
        pd.DataFrame({
            "message": ["No treetop detections were generated at this stage."],
            "sample_mode": [mode],
            "decision": [decision],
        }).to_csv(path.with_suffix(".csv"), index=False)
        return

    seeds = points.iloc[seed_indices].copy()
    seeds["_seed_index"] = seed_indices
    seeds["seed_id"] = np.arange(len(seeds), dtype=int)
    seeds["seed_value"] = values[seed_indices]
    seeds["sample_mode"] = mode
    seeds["radius_factor"] = radius_factor
    seeds["radius_m"] = radius_m
    seeds["diameter_m"] = 2.0 * radius_m
    seeds["slic_id"] = cfg.config_id
    if decision is not None:
        seeds["decision"] = decision

    membership = precompute_point_to_crown_memberships(seeds, itc)
    primary = membership.primary
    id_map = itc.set_index("_itc_key")["itc_id"].to_dict()
    role_map = itc.set_index("_itc_key")["_owner_role"].to_dict()
    owner_tile_map = itc.set_index("_itc_key")["_owner_tile_id"].to_dict()
    seeds["reference_membership_count"] = [
        0 if int(v) == -1 else (len(membership.ambiguous_candidates.get(i, ())) if int(v) == -2 else 1)
        for i, v in enumerate(primary)
    ]
    seeds["ambiguous_reference_membership"] = primary == -2
    seeds["inside_reference_crown"] = primary != -1
    seeds["itc_id"] = [id_map.get(int(v), np.nan) if int(v) >= 0 else np.nan for v in primary]
    seeds["itc_id_candidates"] = [
        ",".join(str(id_map[int(k)]) for k in membership.ambiguous_candidates.get(i, ()))
        if int(v) == -2 else (str(id_map[int(v)]) if int(v) >= 0 else "")
        for i, v in enumerate(primary)
    ]
    seeds["crown_owner_role"] = [
        role_map.get(int(v), None) if int(v) >= 0 else (
            ",".join(sorted(set(str(role_map[int(k)]) for k in membership.ambiguous_candidates.get(i, ()))))
            if int(v) == -2 else None
        ) for i, v in enumerate(primary)
    ]
    seeds["crown_owner_tile_id"] = [owner_tile_map.get(int(v), np.nan) if int(v) >= 0 else np.nan for v in primary]
    seeds["seed_tile_id"] = point_tile_ids(seeds, partition)
    tile_role_map = partition.tile_grid.set_index("tile_id")["role"].to_dict()
    seeds["seed_tile_role"] = seeds["seed_tile_id"].map(tile_role_map)

    remove_if_exists(path)
    seeds.to_file(path, layer=layer, driver="GPKG")

def _export_selected_slic_artifacts(
    cfg: SLICConfig,
    points_out: gpd.GeoDataFrame,
    values: np.ndarray,
    out_dir: Path,
) -> None:
    _, segments, transform, crs, profile = _compute_slic_segments(cfg)
    if int(segments.max()) != len(values):
        raise RuntimeError(
            "The final SLIC superpixel count does not match the cached features."
        )

    id_profile = profile.copy()
    id_profile.update(count=1, dtype="int32", nodata=0, compress="lzw")
    with rasterio.open(out_dir / "sp_id_selected.tif", "w", **id_profile) as dst:
        dst.write(segments.astype("int32"), 1)

    arr = values[segments.astype(np.int64) - 1].astype("float32")
    scas_profile = profile.copy()
    scas_profile.update(count=1, dtype="float32", nodata=NODATA, compress="lzw")
    with rasterio.open(out_dir / "SCASopt.tif", "w", **scas_profile) as dst:
        dst.write(arr, 1)

    records = []
    for geom, sp_id in shapes(segments, transform=transform):
        sid = int(sp_id)
        if sid > 0:
            records.append({
                "sp_id": sid,
                "SCASopt": float(values[sid - 1]),
                "geometry": shape(geom),
            })
    polys = gpd.GeoDataFrame(records, crs=crs)
    poly_path = out_dir / "sp_polygons_SCASopt.gpkg"
    point_path = out_dir / "sp_points_SCASopt.gpkg"
    remove_if_exists(poly_path)
    remove_if_exists(point_path)
    polys.to_file(poly_path, layer="superpixels", driver="GPKG")
    points_out.to_file(point_path, layer="points", driver="GPKG")

def run_final_adaptive_model(
    mode: str,
    candidates: Sequence[SLICConfig],
    sample: TileSample,
    selection: dict,
    partition: TilePartition,
    itc: gpd.GeoDataFrame,
) -> AdaptiveModel:
    if mode != "blocked_calibration_pooled":
        raise ValueError("The final model requires the blocked_calibration_pooled selection mode.")

    out_dir = EXPERIMENT_ROOT / "scasopt_lmf" / "final"
    ensure_dir(out_dir)

    cfg = _cfg_from_selection(selection, candidates)
    radius_factor = float(selection["radius_factor"])
    radius_m = float(selection["radius_m"])
    print("Final SCASopt-LMF: whole-scene inference and spatial tile evaluation")
    print(f"SLIC={cfg.config_id} | factor={radius_factor:.2f} | r={radius_m:.2f} m | diameter={2*radius_m:.2f} m")

    selected_weights = _selection_weights(selection)
    runtime = get_runtime(cfg, [radius_m])
    points = runtime["points"]
    matrix = runtime["matrix"]
    values = np.clip(matrix @ selected_weights, 0, 1)
    final_idx = extract_lmf_seed_indices(
        values, runtime["neighbors"][float(radius_m)]
    )

    calibration_selection_summary = {
        k: selection[k]
        for k in [
            "selection_F1_pooled", "selection_Recall_pooled", "selection_Precision_pooled",
            "selection_TP_total", "selection_FN_total", "selection_FP_total",
            "selection_FP_outside_total", "selection_DUP_total",
            "tile_F1_macro_mean", "tile_F1_macro_std", "n_calibration_tiles",
        ]
        if k in selection
    }

    rows = _evaluate_three_tile_splits(
        cfg, final_idx, sample, partition, itc, "SCASopt-LMF"
    )
    pd.DataFrame(rows).to_csv(out_dir / "accuracy_by_tile_split.csv", index=False)
    calibration_summary = next(x for x in rows if x["split"] == "calibration")
    internal_validation_summary = next(x for x in rows if x["split"] == "internal_validation")
    final_test_summary = next(x for x in rows if x["split"] == "final_test")
    final_test_summary["Method"] = "SCASopt-LMF"

    points_out = points.copy()
    points_out["SCASopt"] = values
    _export_selected_slic_artifacts(cfg, points_out, values, out_dir)

    _save_seed_layer(
        out_dir / "seeds_final.gpkg",
        "seeds",
        points,
        values,
        final_idx,
        mode,
        radius_factor,
        radius_m,
        cfg,
        itc,
        partition,
        decision="SCASopt-LMF",
    )

    pd.DataFrame({
        "component": COMPONENTS,
        "weight": selected_weights,
    }).to_csv(out_dir / "best_SCAS_weights.csv", index=False)

    write_json(out_dir / "best_model.json", {
        "slic_config": asdict(cfg),
        "mode": mode,
        "tile_partition_signature": partition.signature,
        "sample_split_signature": sample.split_signature,
        "calibration_tile_ids": sorted(partition.calibration_tile_ids),
        "internal_validation_tile_ids": sorted(partition.internal_validation_tile_ids),
        "final_test_tile_ids": sorted(partition.final_test_tile_ids),
        "n_calibration_crowns": len(sample.calibration_ids),
        "n_internal_validation_crowns": len(sample.internal_validation_ids),
        "n_final_test_crowns": len(sample.final_test_ids),
        "median_crown_radius_m": sample.median_crown_radius_m,
        "median_crown_diameter_m": 2.0 * sample.median_crown_radius_m,
        "adaptive_radius_factor": radius_factor,
        "lmf_radius_m": radius_m,
        "lmf_diameter_m": 2.0 * radius_m,
        "weights": {c: float(w) for c, w in zip(COMPONENTS, selected_weights)},
        "calibration_selection_summary": calibration_selection_summary,
        "calibration_summary": calibration_summary,
        "internal_validation_summary": internal_validation_summary,
        "final_test_summary": final_test_summary,
        "metric": "standard_F1_extra_predictions_counted_as_FP",
        "scoring_rule": "full-crown ownership + tile-based crown-exterior FP",
        "weight_selection_protocol": WEIGHT_SELECTION_PROTOCOL_VERSION,
        "final_weight_refit": False,
    })

    if not np.allclose(
        selected_weights, _selection_weights(selection), atol=0.0, rtol=0.0
    ):
        raise RuntimeError("Final model weights changed after blocked-calibration selection.")

    return AdaptiveModel(
        slic_config=cfg,
        mode=mode,
        weights=selected_weights,
        radius_factor=radius_factor,
        radius_m=radius_m,
        median_crown_radius_m=sample.median_crown_radius_m,
        calibration_selection_summary=calibration_selection_summary,
        calibration_summary=calibration_summary,
        internal_validation_summary=internal_validation_summary,
        final_test_summary=final_test_summary,
        values=values,
        seed_indices_final=final_idx,
    )

def configure_run(rgb: Path, crowns: Path, output: Path) -> None:
    global RGB_PATH, MANUAL_ITC_PATH, OUT_ROOT, EXPERIMENT_ROOT
    global RESULTS_ROOT, DATASET_TAG, SITE_CODE, SLIC_CACHE_ROOT
    global ACTIVE_DATASET_SIGNATURE, _WEIGHT_BANK_CACHE, _WEIGHT_BANK_HASH
    global _RUNTIME_CACHE
    RGB_PATH = rgb.expanduser().resolve()
    MANUAL_ITC_PATH = crowns.expanduser().resolve()
    RESULTS_ROOT = output.expanduser().resolve()
    OUT_ROOT = RESULTS_ROOT
    EXPERIMENT_ROOT = OUT_ROOT / "experiment"
    DATASET_TAG = f"{RGB_PATH.stem}__{MANUAL_ITC_PATH.stem}"
    SITE_CODE = RGB_PATH.stem
    SLIC_CACHE_ROOT = (OUT_ROOT / "slic_cache_tilecv_pooled_safe"
                       / SLIC_CACHE_PROTOCOL_VERSION / FEATURE_PIPELINE_SIGNATURE[:16])
    ACTIVE_DATASET_SIGNATURE = None
    _WEIGHT_BANK_CACHE = None
    _WEIGHT_BANK_HASH = None
    _RUNTIME_CACHE.clear()

def run(rgb: Path, crowns: Path, output: Path) -> dict:
    configure_run(rgb, crowns, output)
    if not RGB_PATH.exists() or not MANUAL_ITC_PATH.exists():
        raise FileNotFoundError("Both --rgb and --crowns files must exist.")
    with rasterio.open(RGB_PATH) as dataset:
        if dataset.count < 3:
            raise ValueError("RGB raster must provide at least three bands in RGB order.")
        if dataset.crs is None or not dataset.crs.is_projected:
            raise ValueError("Use a projected RGB GeoTIFF with coordinates in metres.")
        if dataset.crs.linear_units.lower() not in {"metre", "meter", "metres", "meters"}:
            raise ValueError("Use a projected CRS measured in metres.")

    ensure_dir(OUT_ROOT)
    ensure_dir(EXPERIMENT_ROOT)
    itc, raster_crs, bounds, area, extent, signature = load_inputs()
    partition, itc = make_tile_partition(itc, extent, raster_crs, signature)
    sample = make_tile_sample(itc, partition)
    calibration_groups = build_calibration_tile_groups(sample, itc, partition)
    assert_tile_split_safe(sample, calibration_groups, partition, itc)
    write_json(EXPERIMENT_ROOT / "environment_versions.json", ENVIRONMENT_VERSIONS)
    write_json(EXPERIMENT_ROOT / "protocol_manifest.json", {
        "method": "SCASopt-LMF",
        "scoring_protocol": SCORING_PROTOCOL_VERSION,
        "feature_pipeline_signature": FEATURE_PIPELINE_SIGNATURE,
        "selection_metric": "pooled_F1_on_calibration_tiles",
        "calibration_tiles": list(CALIBRATION_TILE_IDS),
        "validation_tiles": list(INTERNAL_VALIDATION_TILE_IDS),
        "test_tiles": list(FINAL_TEST_TILE_IDS),
        "n_weight_vectors": WEIGHT_BANK_TOTAL,
        "fixed_random_seed": WEIGHT_BANK_RANDOM_SEED,
        "only_method_executed": "SCASopt-LMF",
    })
    candidates = build_candidate_pools(
        sample, calibration_groups, itc, partition, area
    )["SCASopt-LMF"]
    selection = run_adaptive_selection(
        mode=SELECTION_MODE,
        candidates=candidates,
        sample=sample,
        calibration_groups=calibration_groups,
        itc=itc,
        partition=partition,
    )
    result = run_final_adaptive_model(
        mode=SELECTION_MODE,
        candidates=candidates,
        sample=sample,
        selection=selection,
        partition=partition,
        itc=itc,
    )
    print("\nSCASopt-LMF complete. Final held-out test:")
    print(json.dumps(result.final_test_summary, indent=2, default=float))
    print(f"Output directory: {OUT_ROOT}")
    return result.final_test_summary

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Calibrate and evaluate SCASopt-LMF on a user-supplied RGB study area."
    )
    parser.add_argument("--rgb", type=Path, help="RGB orthophoto GeoTIFF")
    parser.add_argument("--crowns", type=Path,
                        help="Manually digitized reference crown polygons (GPKG/SHP)")
    parser.add_argument("--output", type=Path, default=Path("results"),
                        help="Directory for derived results and search caches")
    parser.add_argument("--self-test", action="store_true",
                        help="Run protocol unit checks without an input dataset")
    args = parser.parse_args()
    if args.self_test:
        run_protocol_self_tests()
        return
    if args.rgb is None or args.crowns is None:
        parser.error("--rgb and --crowns are required unless --self-test is set.")
    run(args.rgb, args.crowns, args.output)

if __name__ == "__main__":
    main()

