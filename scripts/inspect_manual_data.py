"""Inventory and preview manual downloads without cleaning or joining releases."""

import csv
import hashlib
import itertools
import json
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path
from zipfile import ZipFile

ROOT = Path("Data/raw/manual")
OUT = Path("reports/manual_data")
NS = {"s": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}


def sha256(path):
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def workbook_preview(path):
    result = {}
    with ZipFile(path) as archive:
        shared = []
        if "xl/sharedStrings.xml" in archive.namelist():
            tree = ET.fromstring(archive.read("xl/sharedStrings.xml"))
            shared = ["".join(n.itertext()) for n in tree.findall("s:si", NS)]
        wb = ET.fromstring(archive.read("xl/workbook.xml"))
        result["sheet_names"] = [n.get("name") for n in wb.findall("s:sheets/s:sheet", NS)]
        result["preview_scope"] = (
            "First six stored rows of first worksheet; full records not yet audited"
        )
        rows = []
        with archive.open("xl/worksheets/sheet1.xml") as stream:
            for _, node in ET.iterparse(stream, events=["end"]):
                if node.tag.endswith("}dimension"):
                    result["declared_range"] = node.get("ref")
                if not node.tag.endswith("}row"):
                    continue
                cells = {}
                for cell in node:
                    value = cell.find("s:v", NS)
                    inline = cell.find("s:is", NS)
                    text = (
                        value.text
                        if value is not None
                        else "".join(inline.itertext())
                        if inline is not None
                        else ""
                    )
                    if cell.get("t") == "s" and text:
                        text = shared[int(text)]
                    cells[cell.get("r")] = text
                rows.append(cells)
                if len(rows) == 6:
                    break
        result["first_rows"] = rows
    return result


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    archives = []
    for path in sorted(ROOT.glob("*/*.zip")):
        with ZipFile(path) as archive:
            members = [m for m in archive.infolist() if not m.is_dir()]
            archives.append(
                {
                    "path": str(path),
                    "members": len(members),
                    "expanded_bytes": sum(m.file_size for m in members),
                    "files": [
                        {"name": m.filename, "bytes": m.file_size, "crc32": m.CRC} for m in members
                    ],
                }
            )
    files = sorted(
        p
        for p in ROOT.rglob("*")
        if p.is_file()
        and p.suffix.lower() in {".csv", ".xlsx", ".txt", ".docx", ".pdf"}
        and (ROOT / "extracted" in p.parents or p.parent in [ROOT / "SWAT", ROOT / "WADI"])
    )
    previews = []
    hashes = defaultdict(list)
    for path in files:
        record = {"path": str(path), "bytes": path.stat().st_size}
        if path.suffix.lower() == ".csv":
            with path.open("rb") as probe:
                prefix = probe.read(1024)
            encoding = (
                "utf-16"
                if prefix.startswith((b"\xff\xfe", b"\xfe\xff"))
                else "utf-16-le"
                if b"\x00" in prefix
                else "utf-8-sig"
            )
            record["encoding"] = encoding
            with path.open(encoding=encoding, errors="replace", newline="") as stream:
                record["first_rows"] = list(itertools.islice(csv.reader(stream), 8))
            record["preview_scope"] = (
                "First eight CSV records; may include metadata before the header"
            )
        elif path.suffix.lower() == ".xlsx":
            record.update(workbook_preview(path))
            # Detect repeated workbooks from overlapping OneDrive selections.
            record["sha256"] = sha256(path)
            hashes[record["sha256"]].append(str(path))
        elif path.suffix.lower() == ".txt" and path.stat().st_size < 10000:
            record["text"] = path.read_text(errors="replace")
        elif path.suffix.lower() == ".docx":
            with ZipFile(path) as archive:
                root = ET.fromstring(archive.read("word/document.xml"))
                record["text"] = "\n".join(
                    "".join(p.itertext())
                    for p in root.findall(
                        ".//{http://schemas.openxmlformats.org/wordprocessingml/2006/main}p"
                    )
                )
        previews.append(record)
    duplicates = [paths for paths in hashes.values() if len(paths) > 1]
    (OUT / "inventory.json").write_text(
        json.dumps(
            {"archives": archives, "files": previews, "duplicate_workbooks": duplicates}, indent=2
        )
        + "\n"
    )
    with (OUT / "file_inventory.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["path", "bytes", "type"])
        writer.writeheader()
        for path in files:
            writer.writerow({"path": str(path), "bytes": path.stat().st_size, "type": path.suffix})
    print(
        json.dumps(
            {
                "archives": len(archives),
                "inspected_files": len(files),
                "duplicate_workbooks": duplicates,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
