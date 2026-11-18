"""Full-row audit of local SWaT recordings, with explicit release separation."""

import csv
import hashlib
import itertools
import json
import re
import xml.etree.ElementTree as ET
from pathlib import Path
from zipfile import ZipFile

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path("Data/raw/manual")
OUT = Path("reports/manual_data/swat_full")
NS = {"s": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
with Path("configs/channel_dictionary.csv").open() as stream:
    CANON = [r["channel"] for r in csv.DictReader(stream)]


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def channel(value):
    text = str(value or "").strip()
    match = re.search(r"(?:HMI_)?(DPIT|FIT|LIT|AIT|PIT|MV|UV|P)\s*(\d{3})(.*)$", text, re.I)
    if not match:
        return None
    tag = match[1].upper() + match[2]
    suffix = match[3].strip(" ._").lower()
    if suffix in ("", "pv", "status"):
        return tag
    return None  # Speeds, alarms and states are not interchangeable with the 51 core tags.


def xml_rows(archive, member, shared):
    # Bound memory by streaming row fragments, ignoring misleading worksheet dimensions.
    pattern = re.compile(rb"<row\b[^>]*>.*?</row>", re.S)
    buffer = b""
    with archive.open(member) as stream:
        while True:
            chunk = stream.read(1024 * 1024)
            buffer += chunk
            end = 0
            for match in pattern.finditer(buffer):
                row = ET.fromstring(re.sub(rb'\s+[\w]+:[\w]+="[^"]*"', b"", match[0]))
                cells = {}
                for c in row:
                    ref = c.get("r", "A1")
                    letters = re.match("[A-Z]+", ref)[0]
                    idx = 0
                    for letter in letters:
                        idx = idx * 26 + ord(letter) - 64
                    v = c.find("v")
                    inline = c.find("is")
                    value = (
                        v.text
                        if v is not None
                        else "".join(inline.itertext())
                        if inline is not None
                        else None
                    )
                    if c.get("t") == "s" and value is not None:
                        value = shared[int(value)]
                    if value is not None:
                        cells[idx - 1] = value
                yield cells
                end = match.end()
            buffer = buffer[end:]
            if not chunk:
                break


def read_xlsx(path):
    with ZipFile(path) as z:
        shared = []
        if "xl/sharedStrings.xml" in z.namelist():
            shared = [
                "".join(x.itertext())
                for x in ET.fromstring(z.read("xl/sharedStrings.xml")).findall("s:si", NS)
            ]
        wb = ET.fromstring(z.read("xl/workbook.xml"))
        prop = wb.find("s:workbookPr", NS)
        epoch = "1904-01-01" if prop is not None and prop.get("date1904") == "1" else "1899-12-30"
        rel = ET.fromstring(z.read("xl/_rels/workbook.xml.rels"))
        targets = {x.get("Id"): x.get("Target") for x in rel}
        results = []
        for sheet in wb.findall("s:sheets/s:sheet", NS):
            target = targets[
                sheet.get("{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id")
            ]
            member = target.lstrip("/") if target.startswith("/") else "xl/" + target
            iterator = xml_rows(z, member, shared)
            initial = list(itertools.islice(iterator, 100))
            if not initial:
                continue
            counts = [sum(channel(v) is not None for v in row.values()) for row in initial]
            header_idx = int(np.argmax(counts))
            if counts[header_idx] < 4:
                results.append(
                    (
                        sheet.get("name"),
                        None,
                        {"reason": "No sensor-history header in first 100 stored rows"},
                    )
                )
                continue
            header = initial[header_idx]
            width = max(i for i in header if i < 1024) + 1
            sparse_auxiliary = {str(i): v for i, v in header.items() if i >= 1024}
            names = [str(header.get(i) or f"unnamed_{i}").strip() for i in range(width)]
            # Retain only columns identified in the header, not Excel formatting out to XFB.
            data = [
                [row.get(i) for i in range(width)]
                for row in itertools.chain(initial[header_idx + 1 :], iterator)
            ]
            frame = pd.DataFrame(data, columns=names)
            results.append(
                (
                    sheet.get("name"),
                    frame,
                    {
                        "header_stored_row_index": header_idx + 1,
                        "excel_epoch": epoch,
                        "sparse_auxiliary_headers_excluded": sparse_auxiliary,
                    },
                )
            )
        return results


def read_csv(path):
    with path.open("rb") as f:
        prefix = f.read(2048)
    encoding = "utf-16" if prefix.startswith((b"\xff\xfe", b"\xfe\xff")) else "utf-8-sig"
    with path.open(encoding=encoding, newline="") as f:
        reader = csv.reader(f)
        first = next(reader)
        wrapped = len(first) == 1 and "," in first[0]
        if wrapped:
            records = (
                next(csv.reader([r[0]])) if len(r) == 1 else r
                for r in itertools.chain([first], reader)
            )
            header = next(records)
            frame = pd.DataFrame(records, columns=header)
        else:
            frame = pd.DataFrame(reader, columns=first)
    return [(None, frame, {"encoding": encoding, "outer_quoted_csv_records": wrapped})]


def parse_time(values, epoch):
    strings = values.astype("string").str.strip()
    serial = pd.to_numeric(strings, errors="coerce")
    parsed = pd.to_datetime(
        strings.where(serial.isna()), format="mixed", dayfirst=True, errors="coerce"
    )
    if isinstance(parsed.dtype, pd.DatetimeTZDtype):
        parsed = parsed.dt.tz_convert("UTC").dt.tz_localize(None)
    if serial.notna().any():
        converted = pd.to_datetime(serial, unit="D", origin=epoch, errors="coerce").dt.round("ms")
        parsed = parsed.where(serial.isna(), converted)
    return parsed


def audit_frame(frame, meta, path, key, sheet):
    frame = frame.replace(r"^\s*$", np.nan, regex=True)
    frame = frame.dropna(how="all").reset_index(drop=True)
    mapped = {c: channel(c) for c in frame.columns if channel(c) is not None}
    if len(set(mapped.values())) != len(mapped):
        raise ValueError(f"Colliding core names: {path}")
    time_col = next(
        (
            c
            for c in frame.columns
            if str(c).strip().lower() in ["timestamp", "t_stamp", "time", "gmt +0", "date"]
        ),
        frame.columns[0],
    )
    # Remove only explicit secondary header rows; retain invalid observations for audit.
    secondary = (
        frame[time_col].astype(str).str.strip().str.lower().isin(["timestamp", "time", "t_stamp"])
    )
    frame = frame.loc[~secondary].reset_index(drop=True)
    ts = parse_time(frame[time_col], meta.get("excel_epoch", "1899-12-30"))
    core_raw = frame[list(mapped)].rename(columns=mapped)
    numeric = core_raw.apply(
        lambda s: pd.to_numeric(
            s.astype("string").str.replace(",", "", regex=False), errors="coerce"
        )
    ).astype(float)
    numeric = numeric.replace([np.inf, -np.inf], np.nan)
    delta = ts.diff().dt.total_seconds()
    result = {
        "file_id": key,
        "path": str(path),
        "sheet": sheet,
        "rows": len(frame),
        "columns": len(frame.columns),
        "core_channels": sum(c in CANON for c in numeric.columns),
        "device_channels": len(numeric.columns),
        "missing_core_tags": sorted(set(CANON) - set(numeric.columns)),
        "extra_columns": [str(c) for c in frame.columns if c not in mapped and c != time_col],
        "raw_headers": list(frame.columns),
        "core_name_map": mapped,
        "time_column": time_col,
        "time_basis": "Explicit offsets converted to UTC and stored timezone-naive; offset-free timestamps retain their original wall-clock basis. Do not assume cross-file timezone equality.",
        "start": str(ts.min()),
        "end": str(ts.max()),
        "invalid_timestamps": int(ts.isna().sum()),
        "pre_2000_timestamps": int((ts < pd.Timestamp("2000-01-01")).sum()),
        "duplicate_timestamps": int(ts.dropna().duplicated().sum()),
        "backward_steps": int((delta < 0).sum()),
        "median_positive_step_seconds": float(delta[delta > 0].median())
        if (delta > 0).any()
        else None,
        "gaps_over_1_5s": int((delta > 1.5).sum()),
        "largest_gap_seconds": float(delta.max()) if delta.notna().any() else None,
        "core_missing_cells": int(numeric.isna().sum().sum()),
        "parse_metadata": meta,
        "secondary_header_rows_removed_for_audit": int(secondary.sum()),
    }
    # Hash parsed values and timestamps, not dtype-specific original strings.
    comparable = numeric.copy()
    comparable.insert(0, "Timestamp", ts)
    result["duplicate_core_records"] = int(
        pd.util.hash_pandas_object(comparable, index=False).duplicated().sum()
    )
    label_columns = [c for c in frame.columns if str(c).strip().lower() == "normal/attack"]
    result["labels"] = {
        str(c): {
            str(k): int(v)
            for k, v in frame[c].astype(str).str.strip().str.lower().value_counts().items()
        }
        for c in label_columns
    }
    stats = []
    for c in numeric:
        v = numeric[c]
        unique = int(v.nunique())
        stats.append(
            {
                "file_id": key,
                "channel": c,
                "observed": int(v.notna().sum()),
                "missing": int(v.isna().sum()),
                "non_numeric_tokens": int((core_raw[c].notna() & v.isna()).sum()),
                "unique": unique,
                "min": v.min(),
                "median": v.median(),
                "max": v.max(),
                "mean": v.mean(),
                "std": v.std(),
                "status": "unavailable"
                if unique == 0
                else "constant"
                if unique == 1
                else "variable",
            }
        )
    result["unavailable_core"] = [r["channel"] for r in stats if r["status"] == "unavailable"]
    result["constant_core"] = [r["channel"] for r in stats if r["status"] == "constant"]
    # Store diagnostic caches only; no approved clean dataset is produced.
    comparable.to_pickle(OUT / "cache" / f"{key}.pkl")
    (OUT / "profiles" / f"{key}.json").write_text(json.dumps(result, indent=2, default=str) + "\n")
    pd.DataFrame(stats).to_csv(OUT / "profiles" / f"{key}_channels.csv", index=False)
    return result


def main():
    for folder in ["profiles", "cache", "plots"]:
        (OUT / folder).mkdir(parents=True, exist_ok=True)
    paths = sorted(
        [
            *(ROOT / "SWAT").glob("*.csv"),
            *(ROOT / "SWAT").glob("*.xlsx"),
            *(ROOT / "extracted" / "SWAT").rglob("*.csv"),
            *(ROOT / "extracted" / "SWAT").rglob("*.xlsx"),
        ]
    )
    records = []
    seen = {}
    aliases = []
    nonhistory = []
    for i, path in enumerate(paths):
        sha = digest(path)
        if sha in seen:
            aliases.append({"path": str(path), "identical_to": seen[sha], "sha256": sha})
            continue
        seen[sha] = str(path)
        reader = read_xlsx if path.suffix == ".xlsx" else read_csv
        print(f"[{i + 1}/{len(paths)}] Reading {path}", flush=True)
        try:
            # Reuse completed per-sheet audits on rerun, tied to source content hash.
            prefix = sha[:16]
            cached = sorted((OUT / "profiles").glob(prefix + "-*.json"))
            if cached:
                records.extend(json.loads(p.read_text()) for p in cached)
                continue
            for sheet, frame, meta in reader(path):
                if frame is None:
                    nonhistory.append({"path": str(path), "sheet": sheet, **meta})
                    continue
                key = prefix + "-" + hashlib.sha256(str(sheet).encode()).hexdigest()[:6]
                result = audit_frame(frame, meta, path, key, sheet)
                result["sha256"] = sha
                (OUT / "profiles" / f"{key}.json").write_text(json.dumps(result, indent=2) + "\n")
                records.append(result)
                print(
                    f"  {result['rows']:,} rows; {result['core_channels']} core; {result['start']} to {result['end']}",
                    flush=True,
                )
        except Exception as error:
            nonhistory.append(
                {"path": str(path), "error": str(error), "type": type(error).__name__}
            )
            print("  ERROR", repr(error), flush=True)
    (OUT / "audit.json").write_text(
        json.dumps(
            {
                "recordings": records,
                "byte_identical_files": aliases,
                "nonhistory_or_errors": nonhistory,
            },
            indent=2,
        )
        + "\n"
    )
    scalar = [
        {
            k: r[k]
            for k in [
                "file_id",
                "path",
                "sheet",
                "rows",
                "columns",
                "core_channels",
                "start",
                "end",
                "invalid_timestamps",
                "duplicate_timestamps",
                "duplicate_core_records",
                "backward_steps",
                "median_positive_step_seconds",
                "core_missing_cells",
            ]
        }
        for r in records
    ]
    pd.DataFrame(scalar).to_csv(OUT / "file_summary.csv", index=False)
    channels = pd.concat(
        [pd.read_csv(OUT / "profiles" / f"{r['file_id']}_channels.csv") for r in records],
        ignore_index=True,
    )
    channels.to_csv(OUT / "channel_quality.csv", index=False)
    matrix = (
        channels.assign(fraction=channels.observed / (channels.observed + channels.missing))
        .pivot(index="channel", columns="file_id", values="fraction")
        .reindex(CANON)
    )
    fig, ax = plt.subplots(figsize=(18, 12))
    im = ax.imshow(matrix, aspect="auto", vmin=0, vmax=1, cmap="viridis")
    ax.set_yticks(range(len(CANON)))
    ax.set_yticklabels(CANON, fontsize=8)
    order = list(matrix.columns)
    labels = {r["file_id"]: Path(r["path"]).name for r in records}
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels([labels[k] for k in order], rotation=90, fontsize=6)
    ax.set_title("Full-record core-channel availability; white = tag absent")
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(OUT / "plots" / "core_availability.png", dpi=150)
    plt.close(fig)
    print(
        "Complete",
        len(records),
        "recordings;",
        len(aliases),
        "identical copies;",
        len(nonhistory),
        "non-history/error records",
        flush=True,
    )


if __name__ == "__main__":
    main()
