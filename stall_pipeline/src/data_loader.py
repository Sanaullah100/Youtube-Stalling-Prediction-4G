"""
Stage 1 — Load & clean.
Two input modes:
  (a) raw recordings: one zip per recording, each containing a Timeline .xlsx
      (these hold GPS / Cell ID / PCI / timestamps and are NOT distributed); or
  (b) the published anonymised CSV (data/combined_timeline_anonymised.csv),
      which carries an order-preserving `seq` surrogate instead of wall-clock
      timestamps.
`load()` uses the raw recordings when `config.DATA_ROOT` contains zips, and
otherwise falls back to the anonymised CSV at `config.DATA_CSV`, so the pipeline
is runnable from the public release.  Both paths produce an identical cleaned
frame (canonical KPI columns, `buf` label, per-session `t`, and an `Epoch ms`
ordering key — taken from `seq` in the CSV case).
"""
import zipfile, io, warnings
from pathlib import Path
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")

import config


def _read_recording(zpath: Path) -> pd.DataFrame | None:
    with zipfile.ZipFile(zpath) as zf:
        xlsx = [n for n in zf.namelist()
                if n.lower().endswith(".xlsx") and not Path(n).name.startswith("~$")]
        if not xlsx:
            return None
        with zf.open(xlsx[0]) as f:
            buf = io.BytesIO(f.read())
    xl = pd.ExcelFile(buf, engine="openpyxl")
    sheet = next((s for s in xl.sheet_names
                  if s.strip().lower() == config.TIMELINE_SHEET.lower()), None)
    if sheet is None:
        return None
    df = xl.parse(sheet)
    df.columns = [c.strip() for c in df.columns]
    df["__recording"] = zpath.stem
    return df


def _finalise(df: pd.DataFrame, n_src: int, source: str) -> pd.DataFrame:
    """Shared cleaning: ordering key, session filter, label, per-session index, KPIs."""
    # ordering key: wall-clock 'Epoch ms' for raw data, else the 'seq' surrogate
    if "Epoch ms" not in df.columns:
        if "seq" in df.columns:
            df["Epoch ms"] = pd.to_numeric(df["seq"], errors="coerce")
        else:
            raise KeyError("input lacks both 'Epoch ms' and 'seq' ordering columns")

    # session id: present in the anonymised CSV; else recording + cycle
    if "session_id" not in df.columns:
        if "Cycle" in df.columns:
            df["session_id"] = df["__recording"] + "__C" + df["Cycle"].astype("Int64").astype(str)
        else:
            df["session_id"] = df["__recording"]

    df = df.sort_values(["session_id", "Epoch ms"]).reset_index(drop=True)

    state = df["State"].astype(str).str.upper()
    df = df[state.isin(config.PLAY_STATES)].copy().reset_index(drop=True)
    df["buf"] = (df["State"].astype(str).str.upper() == "BUFFERING").astype(int)
    df["t"] = df.groupby("session_id").cumcount()        # per-session second index

    for raw, canon in config.COLUMN_MAP.items():
        if raw in df.columns:
            df[canon] = pd.to_numeric(df[raw], errors="coerce")
    present = [k for k in config.KPIS if k in df.columns]
    missing = [k for k in config.KPIS if k not in df.columns]
    if missing:
        print(f"  note: KPI columns not found and skipped: {missing}")

    print(f"Loaded {source} ({n_src}) | rows {len(df):,} | sessions {df['session_id'].nunique()} "
          f"| buffering {df['buf'].mean()*100:.2f}% | KPIs {present}")
    return df


def load_zip(data_root: Path | None = None) -> pd.DataFrame:
    """Load from raw per-recording zips under `data_root`."""
    root = Path(data_root or config.DATA_ROOT)
    frames, n = [], 0
    for z in sorted(root.glob("*.zip")):
        try:
            df = _read_recording(z)
            if df is not None:
                frames.append(df); n += 1
        except Exception as e:
            print("  skip", z.name, e)
    if not frames:
        raise FileNotFoundError(f"No readable recordings with a '{config.TIMELINE_SHEET}' "
                                f"sheet under {root}")
    return _finalise(pd.concat(frames, ignore_index=True), n, "raw recordings")


def load_csv(csv_path: Path | None = None) -> pd.DataFrame:
    """Load from the published anonymised CSV."""
    path = Path(csv_path or config.DATA_CSV)
    if not path.exists():
        raise FileNotFoundError(f"anonymised CSV not found at {path}")
    return _finalise(pd.read_csv(path), 1, f"anonymised CSV {path.name}")


def load(data_root: Path | None = None) -> pd.DataFrame:
    """Return one cleaned dataframe.

    Prefers raw recordings when `config.DATA_ROOT` holds zip files; otherwise
    falls back to the published anonymised CSV (`config.DATA_CSV`).
    """
    root = Path(data_root or config.DATA_ROOT)
    if root.exists() and any(root.glob("*.zip")):
        return load_zip(root)
    if getattr(config, "DATA_CSV", None) and Path(config.DATA_CSV).exists():
        print(f"No raw zips under {root}; using published anonymised CSV.")
        return load_csv(config.DATA_CSV)
    raise FileNotFoundError(
        f"No raw recordings under {root} and no anonymised CSV at "
        f"{getattr(config, 'DATA_CSV', '(unset)')}. Set DATA_ROOT or DATA_CSV in config.py."
    )


if __name__ == "__main__":
    load()
