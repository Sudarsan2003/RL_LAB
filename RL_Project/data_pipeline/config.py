"""Shared paths and constants for the KIMORE data pipeline."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ZIP_DIR = ROOT / "KiMoRe"
RAW_DIR = ROOT / "data" / "raw" / "KIMORE"
PROCESSED_DIR = ROOT / "data" / "processed"
SKELETON_DIR = PROCESSED_DIR / "skeleton"
MANIFEST_DIR = PROCESSED_DIR / "manifests"

EXERCISES = ["Es1", "Es2", "Es3", "Es4", "Es5"]
CATEGORIES = {
    "CG/Expert": "Expert",
    "CG/NotExpert": "NotExpert",
    "GPP/BackPain": "BackPain",
    "GPP/Parkinson": "Parkinson",
    "GPP/Stroke": "Stroke",
}

# Column order taken from the index_* table in the dataset's feat_extract_Ex*.m scripts.
JOINTS = [
    "SpineBase", "SpineMid", "Neck", "Head",
    "ShoulderLeft", "ElbowLeft", "WristLeft", "HandLeft",
    "ShoulderRight", "ElbowRight", "WristRight", "HandRight",
    "HipLeft", "KneeLeft", "AnkleLeft", "FootLeft",
    "HipRight", "KneeRight", "AnkleRight", "FootRight",
    "SpineShoulder", "TipLeft", "ThumbLeft", "TipRight", "ThumbRight",
]
N_JOINTS = len(JOINTS)
VALUES_PER_JOINT = 4  # position: x, y, z, tracking state; orientation: quaternion

TICKS_PER_SECOND = 1e7  # timestamps step by ~330000 per frame, i.e. ~33 ms at 100 ns
LONG_GAP_SECONDS = 0.5  # gaps above this are flagged in the manifest
BODY_JUMP_METRES = 0.3  # SpineBase moving further than this between kept frames suggests a different person
OFF_BODY_METRES = 0.5  # floor-plane distance from the main position beyond which a frame is another body
MIN_STABLE_FRAMES = 30  # shorter runs at the start or end of a recording are treated as sensor lock-on
SCORE_MAX = {"TS": 50, "PO": 15, "CF": 35}

SPLIT_SEED = 42
SPLIT_FRACTIONS = {"train": 0.70, "val": 0.15, "test": 0.15}
