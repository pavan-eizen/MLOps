"""Download the M5 Forecasting Accuracy competition files with KaggleHub.

Run from ``Forecast_mlops``:

    python -m ingestion.download_m5

Kaggle credentials must already be configured for KaggleHub. The downloaded
files are copied into ``data/m5/raw`` so the rest of the pipeline has a stable,
repo-local input directory. The raw directory is ignored by git because the
competition files are large.
"""

import shutil
from pathlib import Path

import kagglehub


HERE = Path(__file__).resolve().parents[1]
RAW_DIR = HERE / "data" / "m5" / "raw"
EXPECTED_FILES = (
    "calendar.csv",
    "sales_train_validation.csv",
    "sell_prices.csv",
    "sample_submission.csv",
)


def download(destination: Path = RAW_DIR) -> Path:
    downloaded = Path(kagglehub.competition_download("m5-forecasting-accuracy"))
    source = downloaded / "m5-forecasting-accuracy"
    if source.is_dir():
        downloaded = source

    missing = [name for name in EXPECTED_FILES if not (downloaded / name).exists()]
    if missing:
        raise FileNotFoundError(f"KaggleHub download is missing expected files: {missing}")

    destination.mkdir(parents=True, exist_ok=True)
    for name in EXPECTED_FILES:
        shutil.copy2(downloaded / name, destination / name)
    print(f"Path to competition files: {downloaded}")
    print(f"Copied M5 files to: {destination}")
    return destination


if __name__ == "__main__":
    download()
