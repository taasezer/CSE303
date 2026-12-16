"""Central configuration and project paths for CSE303 Deep Learning experiments."""

from pathlib import Path

# Project root & directories
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
SRC_DIR: Path = PROJECT_ROOT / "src"
DATA_DIR: Path = PROJECT_ROOT / "data"
RESULTS_DIR: Path = PROJECT_ROOT / "results"
SPLITS_DIR: Path = RESULTS_DIR / "splits"
SPLITS_PATH: Path = SPLITS_DIR / "splits.json"
ENV_INFO_PATH: Path = RESULTS_DIR / "environment.json"
POWER_TRACES_DIR: Path = RESULTS_DIR / "power_traces"
SUMMARY_TABLES_DIR: Path = RESULTS_DIR / "summary_tables"
RAW_RUNS_PATH: Path = RESULTS_DIR / "raw_runs.csv"
PAPER_DIR: Path = PROJECT_ROOT / "paper"
FIGURES_DIR: Path = PAPER_DIR / "figures"

# Experiment protocol constants
SEEDS: list[int] = [42, 123, 456, 789, 2026]
SUBSET_SIZES: list[int] = [5000, 10000, 20000, 35000, 50000]
EPOCHS: int = 10
BATCH_SIZE: int = 128
LR: float = 1e-3
INFERENCE_REPEATS: int = 10
COUNTRY_ISO_CODE: str = "TUR"

# Dataset constants (CIFAR-10)
DATASET_NAME: str = "CIFAR-10"
NUM_CLASSES: int = 10
INPUT_SHAPE: tuple[int, int, int, int] = (1, 3, 32, 32)
CIFAR10_MEAN: tuple[float, float, float] = (0.4914, 0.4822, 0.4465)
CIFAR10_STD: tuple[float, float, float] = (0.2470, 0.2435, 0.2616)
DEFAULT_NUM_WORKERS: int = 0  # Safe default on Windows; tested for stability


def ensure_project_dirs() -> None:
    """Create standard project output directories if they do not exist."""
    for directory in (
        DATA_DIR,
        RESULTS_DIR,
        SPLITS_DIR,
        POWER_TRACES_DIR,
        SUMMARY_TABLES_DIR,
        FIGURES_DIR,
    ):
        directory.mkdir(parents=True, exist_ok=True)
