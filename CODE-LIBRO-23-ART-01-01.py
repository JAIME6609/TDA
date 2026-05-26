#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Immersive Inventory Management in Virtual Warehouses through Process Digital Twins
and Topological Data Analysis

This script generates a reproducible computational case for a virtual warehouse in
which operational IoT-like events are transformed into augmented point clouds. The
point clouds are analyzed by persistent homology to detect structural fragmentation,
unproductive circulation loops, and volumetric cavities. Results are exported into
three folders that correspond to article subsections 5.1, 5.2, and 5.3.

The code deliberately uses specialized computational-topology libraries rather than
simplifying the problem to elementary graph analytics. It therefore requires Ripser,
Persim, and GUDHI in addition to the scientific Python stack.

Recommended installation command if a dependency is missing:

    python -m pip install numpy pandas scipy scikit-learn matplotlib ripser persim gudhi

Author: Jaime
Date: 2026-05-22
"""

from __future__ import annotations

import importlib
import math
import os
import sys
import textwrap
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

REQUIRED_PACKAGES = [
    "numpy",
    "pandas",
    "scipy",
    "sklearn",
    "matplotlib",
    "ripser",
    "persim",
    "gudhi",
]


def verify_dependencies() -> None:
    """Verify specialized libraries and give explicit installation guidance."""
    missing = []
    for package in REQUIRED_PACKAGES:
        try:
            importlib.import_module(package)
        except ImportError:
            missing.append(package)
    if missing:
        install_command = (
            "python -m pip install numpy pandas scipy scikit-learn matplotlib "
            "ripser persim gudhi"
        )
        message = "\n".join(
            [
                "The following required packages are missing:",
                ", ".join(missing),
                "",
                "Install them with:",
                f"    {install_command}",
                "",
                "The script stops here to avoid replacing the topological libraries "
                "with less appropriate approximations.",
            ]
        )
        raise SystemExit(message)


verify_dependencies()

import gudhi as gd  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from persim import bottleneck, plot_diagrams, wasserstein  # noqa: E402
from ripser import ripser  # noqa: E402
from scipy.special import expit  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

warnings.filterwarnings("ignore", category=UserWarning)


@dataclass(frozen=True)
class ScenarioConfig:
    """Scenario parameters controlling the simulated operational state."""

    name: str
    demand_multiplier: float
    congestion_multiplier: float
    error_multiplier: float
    volume_pressure: float
    alternative_route_factor: float
    description: str


SCENARIOS: Dict[str, ScenarioConfig] = {
    "baseline": ScenarioConfig(
        name="Baseline operation",
        demand_multiplier=1.00,
        congestion_multiplier=1.00,
        error_multiplier=1.00,
        volume_pressure=1.00,
        alternative_route_factor=1.00,
        description="Balanced receiving, picking, packing, and dispatch flows.",
    ),
    "demand_peak": ScenarioConfig(
        name="Demand peak and central aisle overload",
        demand_multiplier=1.55,
        congestion_multiplier=1.85,
        error_multiplier=1.55,
        volume_pressure=1.18,
        alternative_route_factor=1.12,
        description="High-order-density episode that concentrates visits around fast-pick and packing zones.",
    ),
    "intervention": ScenarioConfig(
        name="ABC re-slotting and alternative routing intervention",
        demand_multiplier=1.08,
        congestion_multiplier=0.72,
        error_multiplier=0.74,
        volume_pressure=0.92,
        alternative_route_factor=0.96,
        description="A re-slotting intervention redistributes high-turnover SKUs and opens an alternative route.",
    ),
}


ZONE_CENTERS = {
    "receiving": (10.0, 10.0, 0.0),
    "reserve": (25.0, 50.0, 4.2),
    "fast_pick": (55.0, 45.0, 1.6),
    "packing": (78.0, 35.0, 0.6),
    "dispatch": (92.0, 12.0, 0.0),
    "returns": (17.0, 80.0, 1.0),
}

ZONE_WEIGHTS = {
    "baseline": np.array([0.16, 0.21, 0.25, 0.18, 0.14, 0.06]),
    "demand_peak": np.array([0.10, 0.13, 0.42, 0.27, 0.06, 0.02]),
    "intervention": np.array([0.15, 0.20, 0.27, 0.19, 0.13, 0.06]),
}

ZONE_ORDER = list(ZONE_CENTERS.keys())

OUTPUT_ROOT = Path("/mnt/data/tda_results")
FOLDER_51 = OUTPUT_ROOT / "5.1"
FOLDER_52 = OUTPUT_ROOT / "5.2"
FOLDER_53 = OUTPUT_ROOT / "5.3"


# ---------------------------------------------------------------------------
# Simulation layer: from warehouse process events to augmented point clouds
# ---------------------------------------------------------------------------


def make_output_dirs() -> None:
    """Create the required output structure for section 5."""
    for folder in [OUTPUT_ROOT, FOLDER_51, FOLDER_52, FOLDER_53]:
        folder.mkdir(parents=True, exist_ok=True)


def simulate_scenario(
    scenario_key: str,
    n_events: int = 220,
    random_state: int = 42,
) -> pd.DataFrame:
    """Simulate IoT-like operational events for a warehouse scenario.

    Each event is interpreted as a point in a process digital twin. Spatial
    coordinates represent the warehouse location and z-height. Operational
    attributes represent flow intensity, dwell time, congestion, error risk,
    volume pressure, and exit delay. The goal is not to replace real WMS or
    IoT data but to create a transparent, reproducible benchmark that can be
    swapped with real records when available.
    """
    rng = np.random.default_rng(random_state)
    config = SCENARIOS[scenario_key]
    weights = ZONE_WEIGHTS[scenario_key]
    zones = rng.choice(ZONE_ORDER, size=n_events, p=weights / weights.sum())

    rows = []
    for event_id, zone in enumerate(zones):
        cx, cy, cz = ZONE_CENTERS[zone]

        # Spatial jitter is zone-dependent. Fast-pick and packing zones have
        # tighter movement around aisles, while reserve storage has higher z.
        if zone == "reserve":
            sx, sy, sz = 8.5, 11.0, 1.1
        elif zone == "fast_pick":
            sx, sy, sz = 7.0, 6.0, 0.55
        elif zone == "packing":
            sx, sy, sz = 5.5, 5.0, 0.35
        elif zone == "returns":
            sx, sy, sz = 4.8, 7.2, 0.45
        else:
            sx, sy, sz = 6.5, 6.5, 0.30

        # The demand peak concentrates movement around the central aisle. The
        # intervention creates an alternative corridor by widening the spatial
        # distribution and reducing central compaction.
        x = rng.normal(cx, sx * config.alternative_route_factor)
        y = rng.normal(cy, sy * config.alternative_route_factor)
        z = max(0.0, rng.normal(cz, sz))
        x = np.clip(x, 0.0, 100.0)
        y = np.clip(y, 0.0, 90.0)
        z = np.clip(z, 0.0, 7.0)

        central_aisle_distance = abs(x - 58.0) / 58.0 + abs(y - 39.0) / 39.0
        central_pressure = math.exp(-2.4 * central_aisle_distance)

        zone_base_frequency = {
            "receiving": 13.0,
            "reserve": 10.0,
            "fast_pick": 27.0,
            "packing": 23.0,
            "dispatch": 15.0,
            "returns": 7.0,
        }[zone]
        visit_frequency = rng.gamma(
            shape=3.0,
            scale=(zone_base_frequency * config.demand_multiplier) / 3.0,
        )

        congestion_noise = rng.normal(0.0, 0.06)
        aisle_congestion = np.clip(
            0.18
            + 0.56 * central_pressure * config.congestion_multiplier
            + 0.13 * (zone in ["fast_pick", "packing"])
            + congestion_noise,
            0.02,
            1.00,
        )

        available_height = {
            "receiving": 3.0,
            "reserve": 7.0,
            "fast_pick": 3.2,
            "packing": 2.6,
            "dispatch": 2.8,
            "returns": 2.7,
        }[zone]
        sku_density = np.clip(
            rng.normal(
                loc={
                    "receiving": 0.34,
                    "reserve": 0.62,
                    "fast_pick": 0.82,
                    "packing": 0.41,
                    "dispatch": 0.36,
                    "returns": 0.44,
                }[zone]
                * config.volume_pressure,
                scale=0.08,
            ),
            0.05,
            1.00,
        )
        used_volume = np.clip(
            rng.normal(0.58, 0.13) * config.volume_pressure + 0.18 * sku_density,
            0.08,
            1.00,
        )
        turnover_rate = np.clip(
            rng.normal(
                loc={
                    "receiving": 0.42,
                    "reserve": 0.31,
                    "fast_pick": 0.88,
                    "packing": 0.73,
                    "dispatch": 0.59,
                    "returns": 0.24,
                }[zone],
                scale=0.08,
            ),
            0.05,
            1.00,
        )
        replenishment_events = rng.poisson(
            lam=max(0.2, 1.1 * config.demand_multiplier + 2.4 * turnover_rate)
        )

        route_distance = np.sqrt((x - 92.0) ** 2 + (y - 12.0) ** 2)
        dwell_time = np.clip(
            rng.normal(6.5, 1.3)
            + 8.5 * aisle_congestion
            + 3.0 * sku_density
            + 0.05 * route_distance,
            1.0,
            35.0,
        )
        picking_error_probability = np.clip(
            expit(-3.5 + 2.6 * aisle_congestion + 1.2 * sku_density)
            * config.error_multiplier,
            0.01,
            0.55,
        )
        exit_time = np.clip(
            dwell_time + 0.16 * route_distance + 9.0 * aisle_congestion,
            1.0,
            55.0,
        )
        throughput_proxy = visit_frequency / (1.0 + dwell_time)

        rows.append(
            {
                "scenario_key": scenario_key,
                "scenario": config.name,
                "event_id": f"{scenario_key}_{event_id:04d}",
                "zone": zone,
                "x": x,
                "y": y,
                "z": z,
                "available_height": available_height,
                "used_volume": used_volume,
                "sku_density": sku_density,
                "turnover_rate": turnover_rate,
                "visit_frequency": visit_frequency,
                "dwell_time": dwell_time,
                "replenishment_events": replenishment_events,
                "aisle_congestion": aisle_congestion,
                "picking_error_probability": picking_error_probability,
                "exit_time": exit_time,
                "throughput_proxy": throughput_proxy,
            }
        )
    return pd.DataFrame(rows)


def build_feature_matrix(df: pd.DataFrame) -> Tuple[np.ndarray, pd.DataFrame]:
    """Build the weighted augmented point cloud used by persistent homology."""
    spatial_cols = ["x", "y", "z"]
    operational_cols = [
        "available_height",
        "used_volume",
        "sku_density",
        "turnover_rate",
        "visit_frequency",
        "dwell_time",
        "replenishment_events",
        "aisle_congestion",
        "picking_error_probability",
        "exit_time",
        "throughput_proxy",
    ]

    spatial_scaled = StandardScaler().fit_transform(df[spatial_cols])
    operational_scaled = StandardScaler().fit_transform(df[operational_cols])

    # Spatial coordinates preserve physical adjacency, while operational
    # coordinates encode the workflow perspective. The weights implement the
    # article's composite metric without explicitly constructing an n x n matrix.
    lambda_spatial = 0.42
    lambda_operational = 0.58
    feature_matrix = np.hstack(
        [
            math.sqrt(lambda_spatial) * spatial_scaled,
            math.sqrt(lambda_operational) * operational_scaled,
        ]
    )
    feature_columns = [f"spatial_{c}" for c in spatial_cols] + [
        f"operational_{c}" for c in operational_cols
    ]
    feature_df = pd.DataFrame(feature_matrix, columns=feature_columns)
    feature_df.insert(0, "event_id", df["event_id"].values)
    feature_df.insert(1, "scenario_key", df["scenario_key"].values)
    return feature_matrix, feature_df


# ---------------------------------------------------------------------------
# Persistent homology and topological metrics
# ---------------------------------------------------------------------------


def finite_diagram(diagram: np.ndarray) -> np.ndarray:
    """Remove intervals with infinite death times for finite metric summaries."""
    if diagram.size == 0:
        return np.empty((0, 2))
    return diagram[np.isfinite(diagram[:, 1])]


def persistent_homology(feature_matrix: np.ndarray, maxdim: int = 2) -> List[np.ndarray]:
    """Compute Vietoris-Rips persistent homology using Ripser."""
    result = ripser(feature_matrix, maxdim=maxdim, thresh=3.25)
    return [finite_diagram(dgm) for dgm in result["dgms"]]


def alpha_complex_summary(df: pd.DataFrame) -> Dict[int, Dict[str, float]]:
    """Compute a GUDHI Alpha Complex summary on spatial coordinates only.

    The Alpha Complex is used as a complementary volumetric reading of the
    physical layout. It helps identify whether the simulated geometry contains
    H2 voids that could be interpreted as volumetric cavities or spatially
    inaccessible storage regions.
    """
    spatial = df[["x", "y", "z"]].to_numpy(dtype=float)
    spatial_scaled = StandardScaler().fit_transform(spatial)
    alpha_complex = gd.AlphaComplex(points=spatial_scaled)
    simplex_tree = alpha_complex.create_simplex_tree()
    simplex_tree.compute_persistence()
    summary: Dict[int, Dict[str, float]] = {}
    for dim in [0, 1, 2]:
        intervals = simplex_tree.persistence_intervals_in_dimension(dim)
        intervals = intervals[np.isfinite(intervals[:, 1])] if len(intervals) else np.empty((0, 2))
        persistence = intervals[:, 1] - intervals[:, 0] if len(intervals) else np.array([])
        summary[dim] = {
            "alpha_count": int(len(intervals)),
            "alpha_total_persistence": float(np.sum(persistence)) if len(persistence) else 0.0,
            "alpha_max_persistence": float(np.max(persistence)) if len(persistence) else 0.0,
        }
    return summary


def diagram_summary(diagrams: List[np.ndarray], scenario_key: str) -> pd.DataFrame:
    """Return count, long-lived count, and persistence summaries by dimension."""
    records = []
    for dim, dgm in enumerate(diagrams):
        if dgm.size == 0:
            persistence = np.array([])
        else:
            persistence = dgm[:, 1] - dgm[:, 0]
        long_threshold = np.quantile(persistence, 0.75) if len(persistence) > 0 else 0.0
        records.append(
            {
                "scenario_key": scenario_key,
                "dimension": f"H{dim}",
                "class_count": int(len(persistence)),
                "long_lived_classes": int(np.sum(persistence >= long_threshold)) if len(persistence) else 0,
                "total_persistence": float(np.sum(persistence)) if len(persistence) else 0.0,
                "mean_persistence": float(np.mean(persistence)) if len(persistence) else 0.0,
                "max_persistence": float(np.max(persistence)) if len(persistence) else 0.0,
            }
        )
    return pd.DataFrame(records)


def safe_wasserstein(a: np.ndarray, b: np.ndarray) -> float:
    """Compute Wasserstein distance and handle empty diagrams conservatively."""
    if len(a) == 0 and len(b) == 0:
        return 0.0
    return float(wasserstein(a, b, matching=False))


def safe_bottleneck(a: np.ndarray, b: np.ndarray) -> float:
    """Compute bottleneck distance and handle empty diagrams conservatively."""
    if len(a) == 0 and len(b) == 0:
        return 0.0
    return float(bottleneck(a, b, matching=False))


def distance_records(diagrams_by_scenario: Dict[str, List[np.ndarray]]) -> pd.DataFrame:
    """Compute pairwise bottleneck and Wasserstein distances by homology dimension."""
    records = []
    keys = list(diagrams_by_scenario.keys())
    for i, a_key in enumerate(keys):
        for b_key in keys[i + 1 :]:
            for dim in [0, 1, 2]:
                a = diagrams_by_scenario[a_key][dim]
                b = diagrams_by_scenario[b_key][dim]
                records.append(
                    {
                        "scenario_a": a_key,
                        "scenario_b": b_key,
                        "dimension": f"H{dim}",
                        "bottleneck_distance": safe_bottleneck(a, b),
                        "wasserstein_distance": safe_wasserstein(a, b),
                    }
                )
    return pd.DataFrame(records)


def topological_instability_index(
    summary_df: pd.DataFrame,
    distances_df: pd.DataFrame,
    operational_summary_df: pd.DataFrame,
    baseline_key: str = "baseline",
) -> pd.DataFrame:
    """Compute the Warehouse Topological Instability Index (WTII).

    WTII combines four components:
    1. Relative total persistence deviation from the baseline.
    2. Relative persistent-class count deviation from the baseline.
    3. Weighted topological distance from the baseline, using bottleneck and
       Wasserstein distances across H0, H1, and H2.
    4. Operational stress, so that a deliberate redesign is not penalized as
       severely when it reduces congestion, dwell time, error risk, and volume
       pressure.
    """
    pivot_persistence = summary_df.pivot_table(
        index="scenario_key", columns="dimension", values="total_persistence", aggfunc="sum"
    ).fillna(0.0)
    pivot_counts = summary_df.pivot_table(
        index="scenario_key", columns="dimension", values="class_count", aggfunc="sum"
    ).fillna(0.0)

    baseline_persistence = pivot_persistence.loc[baseline_key]
    baseline_counts = pivot_counts.loc[baseline_key]

    # Dimension weights emphasize H1 because unproductive circulation loops are
    # central to warehouse bottleneck interpretation, while H0 and H2 retain
    # fragmentation and volumetric information.
    weights = {"H0": 0.28, "H1": 0.47, "H2": 0.25}
    stress_cols = [
        "mean_dwell_time_min",
        "mean_aisle_congestion",
        "mean_picking_error_probability",
        "mean_volume_utilization",
        "mean_exit_time_min",
    ]
    stress_frame = operational_summary_df.set_index("scenario_key")[stress_cols].copy()
    baseline_stress_vector = stress_frame.loc[baseline_key]
    stress_ratio = (stress_frame / (baseline_stress_vector + 1e-8)).mean(axis=1)

    records = []
    for scenario_key in pivot_persistence.index:
        persistence_component = 0.0
        count_component = 0.0
        for dim in ["H0", "H1", "H2"]:
            denominator_p = abs(baseline_persistence.get(dim, 0.0)) + 1e-8
            denominator_c = abs(baseline_counts.get(dim, 0.0)) + 1e-8
            persistence_component += weights[dim] * abs(
                pivot_persistence.loc[scenario_key].get(dim, 0.0) - baseline_persistence.get(dim, 0.0)
            ) / denominator_p
            count_component += weights[dim] * abs(
                pivot_counts.loc[scenario_key].get(dim, 0.0) - baseline_counts.get(dim, 0.0)
            ) / denominator_c

        if scenario_key == baseline_key:
            distance_component = 0.0
        else:
            rows = distances_df[
                ((distances_df["scenario_a"] == baseline_key) & (distances_df["scenario_b"] == scenario_key))
                | ((distances_df["scenario_b"] == baseline_key) & (distances_df["scenario_a"] == scenario_key))
            ]
            distance_component = 0.0
            for _, row in rows.iterrows():
                dim = row["dimension"]
                distance_component += weights[dim] * (
                    0.55 * row["bottleneck_distance"] + 0.45 * row["wasserstein_distance"]
                )

        operational_stress_component = float(max(0.0, stress_ratio.loc[scenario_key] - 1.0))
        stress_weight = float(np.clip(stress_ratio.loc[scenario_key], 0.25, 1.85))
        raw_wtii = (
            0.25 * persistence_component
            + 0.14 * count_component
            + 0.18 * distance_component * stress_weight
            + 0.43 * operational_stress_component
        )
        # A bounded score supports visualization in immersive dashboards.
        bounded_wtii = float(100.0 * (1.0 - math.exp(-raw_wtii)))
        records.append(
            {
                "scenario_key": scenario_key,
                "scenario": SCENARIOS[scenario_key].name,
                "persistence_component": persistence_component,
                "class_count_component": count_component,
                "distance_component": distance_component,
                "operational_stress_component": operational_stress_component,
                "warehouse_topological_instability_index": bounded_wtii,
                "decision_level": "Green" if bounded_wtii < 25 else "Amber" if bounded_wtii < 55 else "Red",
            }
        )
    return pd.DataFrame(records).sort_values("warehouse_topological_instability_index")


# ---------------------------------------------------------------------------
# Visualization and tabular exports
# ---------------------------------------------------------------------------


def operational_summary(all_events: pd.DataFrame) -> pd.DataFrame:
    """Aggregate operational KPIs by scenario."""
    summary = (
        all_events.groupby(["scenario_key", "scenario"])
        .agg(
            events=("event_id", "count"),
            mean_visit_frequency=("visit_frequency", "mean"),
            mean_dwell_time_min=("dwell_time", "mean"),
            mean_aisle_congestion=("aisle_congestion", "mean"),
            mean_picking_error_probability=("picking_error_probability", "mean"),
            mean_volume_utilization=("used_volume", "mean"),
            mean_exit_time_min=("exit_time", "mean"),
            throughput_proxy=("throughput_proxy", "mean"),
        )
        .reset_index()
    )
    for col in summary.columns:
        if col not in ["scenario_key", "scenario", "events"]:
            summary[col] = summary[col].round(4)
    return summary


def save_warehouse_layout(events: pd.DataFrame) -> None:
    """Plot the spatial state of the virtual warehouse by scenario."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), constrained_layout=True)
    for ax, scenario_key in zip(axes, SCENARIOS.keys()):
        sub = events[events["scenario_key"] == scenario_key]
        sc = ax.scatter(
            sub["x"],
            sub["y"],
            c=sub["aisle_congestion"],
            s=35 + 60 * sub["picking_error_probability"],
            alpha=0.78,
            cmap="viridis",
            edgecolor="black",
            linewidth=0.2,
        )
        for zone, (cx, cy, _cz) in ZONE_CENTERS.items():
            ax.text(cx, cy, zone.replace("_", " "), fontsize=8, ha="center", va="center")
        ax.set_title(SCENARIOS[scenario_key].name)
        ax.set_xlabel("x coordinate")
        ax.set_ylabel("y coordinate")
        ax.set_xlim(0, 100)
        ax.set_ylim(0, 90)
        ax.grid(True, alpha=0.25)
    cbar = fig.colorbar(sc, ax=axes.ravel().tolist(), shrink=0.84)
    cbar.set_label("Aisle congestion")
    fig.suptitle("Simulated digital-twin warehouse states by scenario", fontsize=12)
    fig.savefig(FOLDER_51 / "figure_1_warehouse_layout_by_scenario.png", dpi=220)
    plt.close(fig)


def save_operational_metrics(summary: pd.DataFrame) -> None:
    """Plot normalized operational indicators by scenario."""
    metrics = [
        "mean_dwell_time_min",
        "mean_aisle_congestion",
        "mean_picking_error_probability",
        "mean_volume_utilization",
        "mean_exit_time_min",
        "throughput_proxy",
    ]
    labels = [
        "Dwell time",
        "Congestion",
        "Picking error",
        "Volume use",
        "Exit time",
        "Throughput",
    ]
    values = summary[metrics].to_numpy(dtype=float)
    normalized = values / np.maximum(values.max(axis=0), 1e-8)
    x = np.arange(len(labels))
    width = 0.24
    fig, ax = plt.subplots(figsize=(11, 5.2), constrained_layout=True)
    for idx, scenario_key in enumerate(summary["scenario_key"]):
        offset = (idx - 1) * width
        ax.bar(x + offset, normalized[idx], width=width, label=SCENARIOS[scenario_key].name)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=20, ha="right")
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("Normalized indicator value")
    ax.set_title("Operational profile of the simulated warehouse scenarios")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.25)
    fig.savefig(FOLDER_51 / "figure_2_operational_metric_profile.png", dpi=220)
    plt.close(fig)


def save_persistence_diagrams(diagrams_by_scenario: Dict[str, List[np.ndarray]]) -> None:
    """Save persistence diagrams for each scenario."""
    for idx, (scenario_key, diagrams) in enumerate(diagrams_by_scenario.items(), start=3):
        fig, ax = plt.subplots(figsize=(6.4, 5.8), constrained_layout=True)
        plot_diagrams(diagrams, show=False, ax=ax, title=SCENARIOS[scenario_key].name)
        ax.set_title(f"Persistence diagram: {SCENARIOS[scenario_key].name}")
        fig.savefig(FOLDER_52 / f"figure_{idx}_persistence_diagram_{scenario_key}.png", dpi=220)
        plt.close(fig)


def save_persistence_summary_figure(summary_df: pd.DataFrame) -> None:
    """Plot total persistence by homology dimension and scenario."""
    pivot = summary_df.pivot_table(
        index="scenario_key", columns="dimension", values="total_persistence", fill_value=0.0
    )
    fig, ax = plt.subplots(figsize=(9.5, 5.0), constrained_layout=True)
    pivot.loc[list(SCENARIOS.keys())].plot(kind="bar", ax=ax)
    ax.set_xlabel("Scenario")
    ax.set_ylabel("Total persistence")
    ax.set_title("Persistent-homology signature by scenario and dimension")
    ax.set_xticklabels([SCENARIOS[k].name for k in pivot.loc[list(SCENARIOS.keys())].index], rotation=20, ha="right")
    ax.grid(axis="y", alpha=0.25)
    fig.savefig(FOLDER_52 / "figure_6_total_persistence_by_dimension.png", dpi=220)
    plt.close(fig)


def save_instability_figure(wtii_df: pd.DataFrame) -> None:
    """Plot the Warehouse Topological Instability Index."""
    ordered = wtii_df.set_index("scenario_key").loc[list(SCENARIOS.keys())].reset_index()
    fig, ax = plt.subplots(figsize=(8.8, 4.8), constrained_layout=True)
    ax.bar(
        ordered["scenario"],
        ordered["warehouse_topological_instability_index"],
        width=0.62,
    )
    ax.axhline(25, linestyle="--", linewidth=1)
    ax.axhline(55, linestyle="--", linewidth=1)
    ax.set_ylabel("WTII score (0-100)")
    ax.set_title("Warehouse Topological Instability Index by scenario")
    ax.set_xticklabels(ordered["scenario"], rotation=18, ha="right")
    ax.grid(axis="y", alpha=0.25)
    fig.savefig(FOLDER_53 / "figure_7_topological_instability_index.png", dpi=220)
    plt.close(fig)


def save_decision_layer_figure(events: pd.DataFrame, wtii_df: pd.DataFrame) -> None:
    """Visualize a simplified immersive decision layer over the warehouse map."""
    fig, ax = plt.subplots(figsize=(8.2, 6.2), constrained_layout=True)
    # Use the demand peak as the observed state and overlay the intervention path.
    peak = events[events["scenario_key"] == "demand_peak"]
    intervention = events[events["scenario_key"] == "intervention"]
    ax.scatter(
        peak["x"],
        peak["y"],
        c=peak["aisle_congestion"],
        s=35 + 90 * peak["picking_error_probability"],
        alpha=0.72,
        cmap="plasma",
        edgecolor="black",
        linewidth=0.2,
        label="Demand peak risk layer",
    )
    ax.scatter(
        intervention["x"],
        intervention["y"],
        s=14,
        alpha=0.28,
        label="Intervention state cloud",
    )
    critical = peak.nlargest(18, "aisle_congestion")
    ax.scatter(
        critical["x"],
        critical["y"],
        s=220,
        facecolors="none",
        edgecolors="black",
        linewidths=1.3,
        label="Topological alert zones",
    )
    for zone, (cx, cy, _cz) in ZONE_CENTERS.items():
        ax.text(cx, cy, zone.replace("_", " "), fontsize=8, ha="center", va="center")
    peak_score = wtii_df.loc[wtii_df["scenario_key"] == "demand_peak", "warehouse_topological_instability_index"].iloc[0]
    int_score = wtii_df.loc[wtii_df["scenario_key"] == "intervention", "warehouse_topological_instability_index"].iloc[0]
    ax.set_title(
        f"Immersive alert layer: demand peak WTII={peak_score:.1f}, intervention WTII={int_score:.1f}"
    )
    ax.set_xlabel("x coordinate")
    ax.set_ylabel("y coordinate")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 90)
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8, loc="upper right")
    fig.savefig(FOLDER_53 / "figure_8_immersive_decision_layer.png", dpi=220)
    plt.close(fig)


def run_case() -> None:
    """Execute the full computational case and export all outputs."""
    make_output_dirs()
    rng_seed = 20260522

    event_frames = []
    features_by_scenario = {}
    diagrams_by_scenario: Dict[str, List[np.ndarray]] = {}
    summary_frames = []
    alpha_frames = []

    for offset, scenario_key in enumerate(SCENARIOS.keys()):
        events = simulate_scenario(
            scenario_key=scenario_key,
            n_events=220,
            random_state=rng_seed + 101 * offset,
        )
        feature_matrix, feature_df = build_feature_matrix(events)
        # Persistent homology is computed on a deterministic stratified sample to
        # keep the case reproducible and computationally tractable.
        sample_size = min(165, len(feature_matrix))
        rng = np.random.default_rng(rng_seed + offset)
        sample_idx = rng.choice(len(feature_matrix), size=sample_size, replace=False)
        sampled_features = feature_matrix[sample_idx]
        sampled_events = events.iloc[sample_idx].copy()

        diagrams = persistent_homology(sampled_features, maxdim=2)
        diagrams_by_scenario[scenario_key] = diagrams
        summary_frames.append(diagram_summary(diagrams, scenario_key=scenario_key))

        alpha_summary = alpha_complex_summary(sampled_events)
        for dim, values in alpha_summary.items():
            values = dict(values)
            values["scenario_key"] = scenario_key
            values["dimension"] = f"H{dim}"
            alpha_frames.append(values)

        event_frames.append(events)
        features_by_scenario[scenario_key] = feature_df

    all_events = pd.concat(event_frames, ignore_index=True)
    all_features = pd.concat(features_by_scenario.values(), ignore_index=True)
    summary_df = pd.concat(summary_frames, ignore_index=True)
    alpha_df = pd.DataFrame(alpha_frames)
    distances_df = distance_records(diagrams_by_scenario)
    op_summary = operational_summary(all_events)
    wtii_df = topological_instability_index(summary_df, distances_df, op_summary)

    # Export raw and aggregate data.
    all_events.to_csv(FOLDER_51 / "warehouse_iot_events.csv", index=False)
    all_features.to_csv(FOLDER_51 / "augmented_feature_matrix.csv", index=False)
    op_summary.to_csv(FOLDER_51 / "table_1_operational_scenario_summary.csv", index=False)

    combined_summary = summary_df.merge(alpha_df, on=["scenario_key", "dimension"], how="left")
    combined_summary.to_csv(FOLDER_52 / "table_2_persistent_homology_summary.csv", index=False)

    distances_df.to_csv(FOLDER_53 / "table_3_pairwise_topological_distances.csv", index=False)
    wtii_df.to_csv(FOLDER_53 / "table_4_warehouse_topological_instability_index.csv", index=False)

    # Generate figures for each article-results subsection.
    save_warehouse_layout(all_events)
    save_operational_metrics(op_summary)
    save_persistence_diagrams(diagrams_by_scenario)
    save_persistence_summary_figure(summary_df)
    save_instability_figure(wtii_df)
    save_decision_layer_figure(all_events, wtii_df)

    manifest = OUTPUT_ROOT / "result_manifest.txt"
    manifest.write_text(
        "\n".join(
            [
                "Immersive Inventory Management TDA computational case",
                "Generated result folders:",
                "  5.1 - Operational scenario simulation and descriptive signatures",
                "  5.2 - Persistent homology diagrams and topological summaries",
                "  5.3 - Topological instability index and immersive decision layer",
                "",
                "Key files:",
                "  5.1/table_1_operational_scenario_summary.csv",
                "  5.2/table_2_persistent_homology_summary.csv",
                "  5.3/table_3_pairwise_topological_distances.csv",
                "  5.3/table_4_warehouse_topological_instability_index.csv",
                "",
                "The code uses Ripser for Vietoris-Rips persistent homology, Persim for diagram distances,",
                "and GUDHI for complementary Alpha Complex volumetric summaries.",
            ]
        ),
        encoding="utf-8",
    )

    print("Results generated successfully.")
    print(f"Output root: {OUTPUT_ROOT}")
    print("\nOperational summary:")
    print(op_summary.to_string(index=False))
    print("\nWarehouse Topological Instability Index:")
    print(wtii_df.to_string(index=False))


if __name__ == "__main__":
    run_case()
