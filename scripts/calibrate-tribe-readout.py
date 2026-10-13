#!/usr/bin/env python3
"""Fit a tiny CPU readout from independent, grouped preference/outcome pairs."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tribe_service.evaluation import fit_readout


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pairs", type=Path, help="JSONL independent preferred/other feature pairs")
    parser.add_argument("signature", type=Path, help="JSON frozen empirical_evidence.compatibility object")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.pairs.read_text().splitlines() if line.strip()]
    signature = json.loads(args.signature.read_text())
    if any(row.get("compatibility") != signature for row in rows):
        parser.error("All pairs must use the exact same frozen runtime/atlas/feature compatibility")
    artifact = fit_readout(rows, signature)
    args.output.write_text(json.dumps(artifact, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"status": artifact["status"], "groups": len(set(row["group_id"] for row in rows)),
                      "evaluation": artifact["evaluation"], "reason": artifact.get("reason")}))


if __name__ == "__main__":
    main()
