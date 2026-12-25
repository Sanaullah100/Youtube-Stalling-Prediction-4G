"""
Stage 1 — Load & clean.
Reads every recording (zip -> Timeline sheet), maps columns to canonical names,
keeps PLAYING/BUFFERING rows, builds the binary stall label and session ids.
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


def load(data_root: Path | None = None) -> pd.DataFrame:
    """Return one cleaned dataframe across all recordings."""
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

    df = pd.concat(frames, ignore_index=True)

    # session id: recording + cycle (unique per play cycle)
    if "Cycle" in df.columns:
        df["session_id"] = df["__recording"] + "__C" + df["Cycle"].astype("Int64").astype(str)
    else:
        df["session_id"] = df["__recording"]

    df = df.sort_values(["session_id", "Epoch ms"]).reset_index(drop=True)

    # keep only active playback; label buffering
    state = df["State"].astype(str).str.upper()
    df = df[state.isin(config.PLAY_STATES)].copy().reset_index(drop=True)
    df["buf"] = (df["State"].astype(str).str.upper() == "BUFFERING").astype(int)
    df["t"] = df.groupby("session_id").cumcount()        # per-session second index

    # map raw KPI columns to canonical numeric features
    for raw, canon in config.COLUMN_MAP.items():
        if raw in df.columns:
            df[canon] = pd.to_numeric(df[raw], errors="coerce")
    present = [k for k in config.KPIS if k in df.columns]
    missing = [k for k in config.KPIS if k not in df.columns]
    if missing:
        print(f"  note: KPI columns not found and skipped: {missing}")

    print(f"Loaded {n} recordings | rows {len(df):,} | sessions {df['session_id'].nunique()} "
          f"| buffering {df['buf'].mean()*100:.2f}% | KPIs {present}")
    return df


if __name__ == "__main__":
    load()
