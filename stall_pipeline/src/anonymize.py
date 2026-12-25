"""
Privacy step for the public (GitHub) data release.
Removes/coarsens personal location and cell identifiers before the dataset is
published, in line with the data-protection requirements.

Usage:
    python -m src.anonymize  <input_folder_or_csv>  <output_folder>
Keeps the modelling-relevant columns; drops precise GPS and cell identifiers.
By default GPS is DROPPED (safest). Set COARSEN=True to keep ~1 km rounded coords.
"""
import sys, zipfile, io, re
from pathlib import Path
import pandas as pd
import config

COARSEN = False          # True -> round lat/lon to 2 dp (~1 km) instead of dropping
DROP_COLS = ["Latitude", "Longitude", "Cell ID", "PCI", "EARFCN", "ARFCN", "NR-ARFCN"]

# Handover events embed cell identifiers as "<RAT> <EARFCN>/<PCI>" (e.g. "4G 1850/115").
# Strip the EARFCN/PCI, keeping the RAT and the handover type, so the free-text
# Events column cannot leak the cell identifiers removed from the dedicated columns.
_EVENT_CELL_RE = re.compile(r"\b(2G|3G|4G|5G)\s+\d+/\d+")


def _scrub_events(s):
    if not isinstance(s, str):
        return s
    return _EVENT_CELL_RE.sub(r"\1", s)


def _clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if "Events" in df.columns:
        df["Events"] = df["Events"].map(_scrub_events)
    if COARSEN:
        for c in ("Latitude", "Longitude"):
            if c in df.columns:
                df[c] = pd.to_numeric(df[c], errors="coerce").round(2)
        drop = [c for c in DROP_COLS if c not in ("Latitude", "Longitude")]
    else:
        drop = DROP_COLS
    return df.drop(columns=[c for c in drop if c in df.columns])


def main(inp, outp):
    inp, outp = Path(inp), Path(outp)
    outp.mkdir(parents=True, exist_ok=True)
    files = [inp] if inp.suffix.lower() == ".csv" else sorted(inp.glob("*.zip"))
    for f in files:
        if f.suffix.lower() == ".csv":
            _clean(pd.read_csv(f)).to_csv(outp / f.name, index=False)
        else:
            with zipfile.ZipFile(f) as zf:
                x = [n for n in zf.namelist() if n.lower().endswith(".xlsx")]
                if not x:
                    continue
                with zf.open(x[0]) as fh:
                    df = pd.read_excel(io.BytesIO(fh.read()),
                                       sheet_name=config.TIMELINE_SHEET, engine="openpyxl")
            _clean(df).to_csv(outp / (f.stem + ".csv"), index=False)
        print("anonymised ->", outp / (f.stem + '.csv'))
    print("Done. Review outputs before publishing.")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print(__doc__); sys.exit(1)
    main(sys.argv[1], sys.argv[2])
