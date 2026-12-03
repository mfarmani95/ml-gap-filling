"""Let load_run rebuild LSTM runs that use --coarse / --skip.

Run from the repo root (after apply_integration.py):  python apply_update.py
Line endings are preserved; the edit must match exactly once. Safe to run twice.
"""

from pathlib import Path

path = Path("src/swat_gapfill/gnn/runs.py")
raw = path.read_bytes().decode()
crlf = "\r\n" in raw
s = raw.replace("\r\n", "\n")
old = "            n_features=5 if run_uses_anchor(config) else 4,\n"
new = (
    old
    + '            coarse=config.get("coarse", 1),\n            skip=config.get("skip", False),\n'
)
if 'coarse=config.get("coarse", 1)' in s:
    print("already applied:", path)
elif s.count(old) != 1:
    raise SystemExit(
        f"{path}: expected one match, found {s.count(old)}. Run apply_integration.py first."
    )
else:
    s = s.replace(old, new)
    path.write_bytes((s.replace("\n", "\r\n") if crlf else s).encode())
    print("patched:", path)
