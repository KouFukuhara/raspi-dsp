"""Project paths, resolved independently of the calling working directory."""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = PROJECT_ROOT / 'config'
WEB_DIR = PROJECT_ROOT / 'web'
CALIBRATION_DIR = PROJECT_ROOT / 'calibration'
RUNS_DIR = PROJECT_ROOT / 'runs'
