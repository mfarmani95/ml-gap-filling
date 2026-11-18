import csv
import importlib.util
from pathlib import Path
from zipfile import ZipFile

import pandas as pd

SPEC = importlib.util.spec_from_file_location(
    "release_audit", Path(__file__).resolve().parents[1] / "scripts/audit_swat_releases.py"
)
audit = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(audit)


def test_canonical_mapping_keeps_speed_separate_from_pump_status():
    assert audit.channel("SWAT_SUTD:RSLinx Enterprise:P1.HMI_FIT101.Pv") == "FIT101"
    assert audit.channel("P501.Status") == "P501"
    assert audit.channel("FIT 101") == "FIT101"
    assert audit.channel("P501.Speed") is None
    assert audit.channel("P1_STATE") is None
    assert audit.channel("Attack Target") is None


def test_utf16_outer_quoted_csv_preserves_thousands_fields(tmp_path):
    path = tmp_path / "wrapped.csv"
    with path.open("w", encoding="utf-16", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Time,FIT101,LIT101"])
        writer.writerow(['13/6/2017 4:23:00.000 PM,2.5,"1,017.01"'])
    _, frame, meta = audit.read_csv(path)[0]
    assert frame.columns.tolist() == ["Time", "FIT101", "LIT101"]
    assert frame.LIT101.iloc[0] == "1,017.01"
    assert meta["outer_quoted_csv_records"]


def test_excel_epochs_and_dayfirst_text():
    times = audit.parse_time(pd.Series(["44004.375", "22/12/2015 4:30:00 PM", "bad"]), "1899-12-30")
    assert times.iloc[0] == pd.Timestamp("2020-06-22 09:00:00")
    assert times.iloc[1] == pd.Timestamp("2015-12-22 16:30:00")
    assert pd.isna(times.iloc[2])
    assert audit.parse_time(pd.Series(["0"]), "1904-01-01").iloc[0] == pd.Timestamp("1904-01-01")


def test_streamed_xml_preserves_column_positions_and_shared_strings(tmp_path):
    path = tmp_path / "sheet.zip"
    with ZipFile(path, "w") as f:
        f.writestr(
            "sheet.xml",
            '<worksheet><sheetData><row r="1" x14ac:dyDescent="0.25"><c r="A1" t="s"><v>0</v></c><c r="BA1"><v>2.5</v></c></row><row r="2"><c r="B2" t="inlineStr"><is><t>text</t></is></c></row></sheetData></worksheet>',
        )
    with ZipFile(path) as f:
        rows = list(audit.xml_rows(f, "sheet.xml", ["Timestamp"]))
    assert rows == [{0: "Timestamp", 52: "2.5"}, {1: "text"}]


def test_explicit_timezone_is_converted_without_shifting_naive_clocks():
    explicit = audit.parse_time(pd.Series(["2019-07-20T04:30:00Z"]), "1899-12-30")
    naive = audit.parse_time(pd.Series(["20/07/2019 12:30:00"]), "1899-12-30")
    assert explicit.iloc[0] == pd.Timestamp("2019-07-20 04:30:00")
    assert naive.iloc[0] == pd.Timestamp("2019-07-20 12:30:00")


def test_sparse_auxiliary_excel_columns_do_not_duplicate_timestamp_header(tmp_path):
    path = tmp_path / "sparse.xlsx"
    namespace = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
    header = "".join(
        f'<c r="{col}1" t="inlineStr"><is><t>{name}</t></is></c>'
        for col, name in [
            ("A", "t_stamp"),
            ("B", "FIT101"),
            ("C", "LIT101"),
            ("D", "P101"),
            ("E", "P102"),
            ("XFA", "d_stamp"),
            ("XFB", "t_stamp"),
        ]
    )
    data = '<c r="A2" t="inlineStr"><is><t>2020-06-29 10:00:00</t></is></c><c r="B2"><v>2</v></c>'
    with ZipFile(path, "w") as archive:
        archive.writestr(
            "xl/workbook.xml",
            f'<workbook xmlns="{namespace}" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"><sheets><sheet name="Data" sheetId="1" r:id="rId1"/></sheets></workbook>',
        )
        archive.writestr(
            "xl/_rels/workbook.xml.rels",
            '<Relationships><Relationship Id="rId1" Target="worksheets/sheet1.xml"/></Relationships>',
        )
        archive.writestr(
            "xl/worksheets/sheet1.xml",
            f'<worksheet><dimension ref="A1:XFB2"/><sheetData><row r="1">{header}</row><row r="2">{data}</row></sheetData></worksheet>',
        )
    _, frame, meta = audit.read_xlsx(path)[0]
    assert frame.shape == (1, 5)
    assert frame.columns.is_unique
    assert meta["sparse_auxiliary_headers_excluded"] == {"16380": "d_stamp", "16381": "t_stamp"}
