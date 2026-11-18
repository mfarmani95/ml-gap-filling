"""Write the agreed chronological split of SWaT 2015 normal v1 (configs/split_2015_v1.json)."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from swat_gapfill.split import assign_periods, load_policy, period_rows

ROOT = Path(__file__).resolve().parents[1]
COLLECTION = ROOT / "Data/processed/swat_collection_v1"
POLICY = ROOT / "configs/split_2015_v1.json"
OUT = ROOT / "Data/processed/swat_split_2015_v1"


def main():
    policy = load_policy(POLICY)
    archive = COLLECTION / "recordings" / f"{policy['recording_file_id']}.npz"
    data = np.load(archive)
    times = pd.to_datetime(data["timestamp_ns"])
    if np.any(np.diff(data["timestamp_ns"]) != 1_000_000_000):
        raise ValueError("Recording is not strictly one-second continuous")
    labels = assign_periods(times, policy["periods"])
    if np.any(labels == ""):
        raise ValueError("Some rows fall outside every period")
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"row": np.arange(len(times)), "timestamp": times, "period": labels}).to_csv(
        OUT / "split_manifest.csv.gz", index=False, compression="gzip"
    )
    summary = {
        "policy": str(POLICY.relative_to(ROOT)),
        "policy_sha256": hashlib.sha256(POLICY.read_bytes()).hexdigest(),
        "recording": str(archive.relative_to(ROOT)),
        "periods": [],
    }
    for period in policy["periods"]:
        start, stop = period_rows(labels, period["name"])
        summary["periods"].append(
            {
                **period,
                "row_start": start,
                "row_stop": stop,
                "rows": stop - start,
                "hours": round((stop - start) / 3600, 3),
            }
        )
    (OUT / "split_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    for period in summary["periods"]:
        print(
            f"{period['name']:>18}: rows {period['row_start']}-{period['row_stop']} "
            f"({period['hours']} h, {period['use']})"
        )


if __name__ == "__main__":
    main()
