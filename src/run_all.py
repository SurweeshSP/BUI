"""End-to-end runner for the BUI-Net mini-experiment pipeline."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent

SCRIPTS = [
    "00_probe_schema.py",
    "01_ingest.py",
    "02_tagging.py",
    "03_features.py",
    "05_train_embed.py",
    "06_segment.py",
    "07_predict.py",
    "08_explain.py",
    "09_bandit_replay.py",
    "11_spatial_bias_plot.py",
    "10_make_report.py",
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--start-from", type=str, default=None, help="Script filename to resume from")
    args = parser.parse_args()

    started = args.start_from is None
    for script in SCRIPTS:
        if not started:
            if script == args.start_from:
                started = True
            else:
                continue
        cmd = [sys.executable, str(SRC_DIR / script)]
        if args.config:
            cmd.extend(["--config", args.config])
        print(f"\n=== Running {script} ===")
        res = subprocess.run(cmd, check=False)
        if res.returncode != 0:
            sys.exit(res.returncode)


if __name__ == "__main__":
    main()
