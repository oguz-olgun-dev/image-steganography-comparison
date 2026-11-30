"""Run experiments in a new directory; compare existing CSVs without overwriting them."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MODULES = [
    "run_lsb_sequential_keyed_dataset", "run_dct_dataset", "run_dwt_dataset",
    "run_jpeg_robustness", "run_noise_robustness",
    "run_chi_square_steganalysis", "run_rs_steganalysis", "run_dwt_preprocessing_audit",
]
FILES = {
    "LSB_DATASET": ["lsb_dataset_metrics.csv", "summary.csv"],
    "DCT_DATASET": ["dct_dataset_metrics.csv", "dct_dataset_summary.csv"],
    "DWT_DATASET": ["dwt_dataset_metrics.csv", "dwt_dataset_summary.csv"],
    "JPEG_ROBUSTNESS": ["jpeg_robustness_metrics.csv", "jpeg_robustness_summary.csv"],
    "NOISE_ROBUSTNESS": ["noise_robustness_metrics.csv", "noise_robustness_summary.csv"],
    "STEGANALYSIS/CHI_SQUARE": [
        "chi_square_calibration.csv", "chi_square_metrics.csv", "chi_square_summary.csv",
        "chi_square_threshold.csv", "dataset_split.csv",
    ],
    "STEGANALYSIS/RS": [
        "rs_calibration.csv", "rs_metrics.csv", "rs_summary.csv", "rs_threshold.csv", "dataset_split.csv",
    ],
}
JPEG_NEW_COLUMNS = {"baseline_raw_ber", "baseline_failed_images",
                    "experiment_failed_images", "completed_experiments"}


def locate_csv(root, directory, name):
    path = root / "results" / directory / name
    if not path.is_file() and directory.startswith("STEGANALYSIS/"):
        path = root / "results" / directory.replace("STEGANALYSIS/", "steganalysis/", 1) / name
    return path


def compare_csv(reference, actual):
    old, new = pd.read_csv(reference), pd.read_csv(actual)
    missing = set(old.columns) - set(new.columns)
    extra = set(new.columns) - set(old.columns)
    allowed = JPEG_NEW_COLUMNS if "jpeg_robustness" in reference.name else set()
    if missing or extra - allowed:
        raise AssertionError(f"Missing columns: {missing}; unexpected new columns: {extra - allowed}")
    pd.testing.assert_frame_equal(old, new.loc[:, old.columns], check_dtype=False,
                                  check_exact=False, rtol=1e-10, atol=1e-12)
    return sorted(extra)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    work = parser.parse_args().output.resolve()
    if work.exists() or work.is_relative_to(ROOT):
        parser.error("Choose a new directory outside the project.")
    source = ROOT / "data" / "original" / "BOSSbase"
    missing = [str(i) for i in range(1, 101) if not (source / f"{i}.pgm").is_file()]
    if missing:
        parser.error("Missing BOSSbase images: " + ", ".join(missing))
    work.mkdir(parents=True)
    for folder in ("src", "experiments", "tests"):
        shutil.copytree(ROOT / folder, work / folder,
                        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    target = work / "data" / "original" / "BOSSbase"
    target.mkdir(parents=True)
    for i in range(1, 101):
        shutil.copy2(source / f"{i}.pgm", target / f"{i}.pgm")
    logs = work / "logs"
    logs.mkdir()
    commands = [("pytest", [sys.executable, "-m", "pytest", "tests/", "-q"])]
    commands += [(m, [sys.executable, "-m", f"experiments.{m}"]) for m in MODULES]
    # Windows redirected stdout may otherwise use a legacy code page.
    child_env = os.environ.copy()
    child_env["PYTHONIOENCODING"] = "utf-8"
    child_env["PYTHONUTF8"] = "1"
    for name, command in commands:
        print(f"Running {name}; log: {logs / (name + '.log')}", flush=True)
        with (logs / (name + ".log")).open("w", encoding="utf-8") as log:
            subprocess.run(command, cwd=work, stdout=log, stderr=subprocess.STDOUT,
                           env=child_env, check=True)
    report = []
    for directory, names in FILES.items():
        for name in names:
            row = {"file": f"{directory}/{name}"}
            try:
                row["added_columns"] = compare_csv(locate_csv(ROOT, directory, name),
                                                    locate_csv(work, directory, name))
                row["status"] = "match"
            except Exception as exc:
                row.update(status="difference", reason=str(exc))
            report.append(row)
    (work / "regression_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    failed = sum(row["status"] != "match" for row in report)
    print(f"CSV comparison: {len(report)-failed}/{len(report)} match. See regression_report.json.")
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
