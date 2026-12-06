"""Central project paths and immutable model/data configuration."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ProjectConfig:
    root: Path
    database: Path
    artifacts: Path


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ProjectConfig(
    root=ROOT,
    database=ROOT / "sources/car-performance-comparison/public/data/car-performance-data.db",
    artifacts=ROOT / "artifacts",
)
DATABASE = CONFIG.database
ARTIFACTS = CONFIG.artifacts

TARGET = "zero_to_sixty_s"
NUMERIC_FEATURES = [
    "power_hp",
    "torque_nm",
    "weight_kg",
    "power_hp_per_1000kg",
    "torque_nm_per_1000kg",
]
CATEGORICAL_FEATURES = ["drivetrain"]
EXPANDED_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
SEED = 42

# These source-unit bounds are intentionally unchanged from the original pipeline.
BOUNDS = {
    "power_hp": (50.0, 2500.0),
    "torque_lb_ft": (0.000001, 3000.0),
    "curb_weight_lb": (1000.0, 10000.0),
    "zero_to_sixty_s": (1.0, 30.0),
}
VALID_DRIVETRAINS = {"FWD", "RWD", "AWD", "4WD"}
LB_TO_KG = 0.45359237
LBFT_TO_NM = 1.3558179483
