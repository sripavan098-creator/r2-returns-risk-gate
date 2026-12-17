#!/usr/bin/env python3
"""CLI entrypoint for R2 Returns Fraud vs. Genuine Grievance Risk Gate."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from pipeline import run_pipeline  # noqa: E402


def main() -> int:
    full_code_dir = SRC_DIR.parent
    ap = argparse.ArgumentParser(description="Train and run R2 Returns Risk Gate.")
    ap.add_argument("--data-dir", type=Path, required=True, help="Path to R2 data/ directory")
    ap.add_argument("--out", type=Path, default=full_code_dir.parent / "submission")
    ap.add_argument("--val-out", type=Path, default=full_code_dir.parent / "val_eval")
    args = ap.parse_args()

    summary = run_pipeline(
        data_dir=args.data_dir,
        policy_path=full_code_dir / "config" / "risk_policy.json",
        out_dir=args.out,
        val_out_dir=args.val_out,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
