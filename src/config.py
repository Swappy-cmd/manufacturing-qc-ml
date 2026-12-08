"""Project-wide configuration: paths, seeds, label mapping, defaults."""
from __future__ import annotations

from pathlib import Path

RANDOM_STATE = 42
TEST_SIZE = 0.20
CV_FOLDS = 5
N_ITER_SEARCH = 15          # RandomizedSearchCV iterations per model (laptop-friendly)
N_JOBS = 4                  # keep modest: thin-and-light laptop CPU

ROOT = Path(__file__).resolve().parent.parent
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"
FIG_DIR = ROOT / "reports" / "figures"
TABLE_DIR = ROOT / "reports" / "tables"

PLASTIC_CSV = DATA_RAW / "plastic_lens.csv"
SECOM_DATA = DATA_RAW / "secom.data"
SECOM_LABELS = DATA_RAW / "secom_labels.data"
SECOM_CLEAN_CSV = DATA_RAW / "SECOM_clean.csv"

for _d in (DATA_PROCESSED, MODELS_DIR, RESULTS_DIR, FIG_DIR, TABLE_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# Original column names (from data.csv) -> short, code-friendly names.
PLASTIC_COLUMNS = {
    "Melt temperature": "melt_temp",
    "Mold temperature": "mold_temp",
    "time_to_fill": "fill_time",
    "ZDx - Plasticizing time": "plasticizing_time",
    "ZUx - Cycle time": "cycle_time",
    "SKx - Closing force": "closing_force",
    "SKs - Clamping force peak value": "clamping_force_peak",
    "Ms - Torque peak value current cycle": "torque_peak",
    "Mm - Torque mean value current cycle": "torque_mean",
    "APSs - Specific back pressure peak value": "back_pressure_peak",
    "APVs - Specific injection pressure peak value": "injection_pressure_peak",
    "CPn - Screw position at the end of hold pressure": "screw_position_end_hold",
    "SVo - Shot volume": "shot_volume",
    "quality": "quality",
}

FEATURE_UNITS = {
    "melt_temp": "°C", "mold_temp": "°C", "fill_time": "s", "plasticizing_time": "s",
    "cycle_time": "s", "closing_force": "N", "clamping_force_peak": "N",
    "torque_peak": "N·m", "torque_mean": "N·m", "back_pressure_peak": "bar",
    "injection_pressure_peak": "bar", "screw_position_end_hold": "cm", "shot_volume": "cm³",
}

# Label definitions from the dataset authors (airtlab readme, UNI EN 13201-2:2016 uniformity U0).
# Original labels 1..4 are re-indexed to 0..3 (required by XGBoost); order is preserved.
QUALITY_LABELS = {1: "Waste", 2: "Acceptable", 3: "Target", 4: "Inefficient"}
CLASS_NAMES = ["Waste", "Acceptable", "Target", "Inefficient"]   # index 0..3
WASTE_IDX, TARGET_IDX = 0, 2

# Parameters treated as operator-adjustable in the recommendation engine.
# ASSUMPTION (documented): the dataset does not say which variables are machine set-points.
# Temperatures, times, closing force and shot volume are typical set-points on an injection
# moulding machine; peak torque/pressure/clamping-peak and screw position are treated as
# measured responses and are held at their current values. Editable in the GUI.
DEFAULT_CONTROLLABLE = [
    "melt_temp", "mold_temp", "fill_time", "plasticizing_time",
    "cycle_time", "closing_force", "shot_volume",
]
