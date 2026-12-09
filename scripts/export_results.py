"""Sync all local/cloud metrics.jsonl runs and audit reports into web/src/data/."""

from __future__ import annotations

import shutil
from pathlib import Path

from thinktank.analysis.plots import export_training_lab_json


def main() -> None:
    results_dir = Path("results")
    web_data_dir = Path("web/src/data")
    web_data_dir.mkdir(parents=True, exist_ok=True)

    runs = {p.parent.name: p for p in sorted(results_dir.glob("*/metrics.jsonl"))}
    out_lab = results_dir / "training_lab.json"
    export_training_lab_json(runs, out_lab)
    shutil.copy2(out_lab, web_data_dir / "training_lab.json")
    print(f"Synced {len(runs)} run(s) to {web_data_dir / 'training_lab.json'}")

    audits = sorted(results_dir.glob("baselines/*_audit.json"))
    if audits:
        shutil.copy2(audits[-1], web_data_dir / "baseline_audit.json")
        print(f"Synced {audits[-1]} to {web_data_dir / 'baseline_audit.json'}")


if __name__ == "__main__":
    main()
