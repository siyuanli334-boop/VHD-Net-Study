
from pathlib import Path

import torch

ROOT = Path(r"")
FOLD_CACHE_DIR = ROOT / ""
OUTPUT_DIR = ROOT / ""
MODEL_PATH = Path(__file__).resolve().parent.parent / "VHD-Net" / "VHD-Net.py"

FOLD = 0
TRAIN_SPLIT = "train"
VAL_SPLIT = "val"
TEST_SPLIT = "test"

VALUE_COLUMNS = [
    "aortic_stenosis_value",
    "aortic_regurgitation_value",
    "mitral_regurgitation_value",
    "tricuspid_regurgitation_value",
    "pulmonary_regurgitation_value",
]
FLAG_COLUMNS = [
    "aortic_stenosis_moderate_or_greater_flag",
    "aortic_regurgitation_moderate_or_greater_flag",
    "mitral_regurgitation_moderate_or_greater_flag",
    "tricuspid_regurgitation_moderate_or_greater_flag",
    "pulmonary_regurgitation_moderate_or_greater_flag",
]
SHORT_NAMES = ["AS", "AR", "MR", "TR", "PR"]
CUT_NAMES = ["mild+", "moderate+", "severe"]
GRADE_MAP = {"none": 0, "presumed none": 0, "mild": 1, "moderate": 2, "severe": 3}

NUM_VALVES = 5
NUM_CUTS = 3
SELECT_CUT = 1
INPUT_LEN = 2500
NUM_TABULAR_FEATURES = 7

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
BATCH_SIZE = 16
EPOCHS = 100
LEARNING_RATE = 3e-4
WEIGHT_DECAY = 1e-4
PATIENCE = 10
NUM_WORKERS = 2
PIN_MEMORY = True
GRAD_CLIP = 1.0
POS_WEIGHT_CAP = 100.0

SCHEDULER_PCT_START = 0.3
SCHEDULER_DIV_FACTOR = 10.0
SCHEDULER_FINAL_DIV = 100.0

VHD_AGGREGATION = "noisy_or"
THRESHOLD_GRID = 201
SENS_TARGET = 0.80
SPEC_TARGET = 0.80
MAX_SAMPLES = None
