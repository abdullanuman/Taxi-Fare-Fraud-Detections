# train_gps_iso.py
from pathlib import Path
import re
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
import joblib

RANDOM_STATE = 42
CLEAN_PATH = Path("porto_cleaned.csv")
RAW_PATH   = Path("porto_trajectories_all.csv")   # put this file here if cleaning step is needed

def haversine_km(lat1, lon1, lat2, lon2):
    R = 6371.0088
    lat1 = np.radians(lat1); lon1 = np.radians(lon1)
    lat2 = np.radians(lat2); lon2 = np.radians(lon2)
    dlat = lat2 - lat1; dlon = lon2 - lon1
    a = np.sin(dlat/2.0)**2 + np.cos(lat1)*np.cos(lat2)*(np.sin(dlon/2.0)**2)
    return 2*R*np.arcsin(np.sqrt(a))

def build_clean_from_raw(raw_csv: Path) -> pd.DataFrame:
    print(f"[INFO] Cleaning raw GPS from {raw_csv} ...")
    df = pd.read_csv(raw_csv)
    req = {"timestamp","source_point","target_point"}
    missing = req - set(df.columns)
    if missing:
        raise RuntimeError(f"Raw CSV missing columns: {sorted(missing)}")

    # Parse WKT POINT(lon lat) -> lon/lat
    pat = r"POINT\(\s*(-?\d+(?:\.\d+)?)\s+(-?\d+(?:\.\d+)?)\s*\)"
    src = df["source_point"].astype(str).str.extract(pat)
    tgt = df["target_point"].astype(str).str.extract(pat)
    src.columns = ["source_lon","source_lat"]
    tgt.columns = ["target_lon","target_lat"]
    for c in src.columns.tolist() + tgt.columns.tolist():
        df[c] = pd.to_numeric((src[c] if c in src else tgt[c]), errors="coerce")

    # Time features
    ts = pd.to_datetime(df["timestamp"], errors="coerce")
    if ts.isna().mean() > 0.9:
        ts = pd.to_datetime(pd.to_numeric(df["timestamp"], errors="coerce"), unit="s", errors="coerce")
    df["pickup_hour"] = ts.dt.hour
    df["pickup_dayofweek"] = ts.dt.dayofweek

    # Distance + simple geo filter around Porto
    df["trip_distance_km"] = haversine_km(df["source_lat"], df["source_lon"], df["target_lat"], df["target_lon"])
    LAT_MIN, LAT_MAX = 40.5, 41.5
    LON_MIN, LON_MAX = -9.5, -7.0
    mask_bbox = (
        df["source_lat"].between(LAT_MIN, LAT_MAX) &
        df["target_lat"].between(LAT_MIN, LAT_MAX) &
        df["source_lon"].between(LON_MIN, LON_MAX) &
        df["target_lon"].between(LON_MIN, LON_MAX)
    )
    mask_dist = df["trip_distance_km"].between(0.05, 50)
    df_clean = df.loc[mask_bbox & mask_dist].copy()

    df_clean.to_csv(CLEAN_PATH, index=False)
    print(f"[INFO] Cleaned GPS saved -> {CLEAN_PATH}  (rows: {len(df_clean)})")
    return df_clean

def load_clean() -> pd.DataFrame:
    if CLEAN_PATH.exists():
        print(f"[INFO] Using existing {CLEAN_PATH}")
        return pd.read_csv(CLEAN_PATH)
    elif RAW_PATH.exists():
        return build_clean_from_raw(RAW_PATH)
    else:
        raise FileNotFoundError(
            f"Could not find {CLEAN_PATH} or {RAW_PATH}. "
            "Place one of them in the project folder and run again."
        )

def main():
    df = load_clean()
    feat_cols = ["trip_distance_km","pickup_hour","pickup_dayofweek"]
    X = df[feat_cols].fillna(-1)

    print(f"[INFO] Training IsolationForest on {X.shape[0]} rows ...")
    iso = IsolationForest(n_estimators=300, contamination=0.05, random_state=RANDOM_STATE)
    iso.fit(X)

    Path("models").mkdir(exist_ok=True)
    out_path = Path("models/gps_iso.pkl")
    joblib.dump({"model": iso, "feat_cols": feat_cols}, out_path)
    print(f"[OK] Saved -> {out_path.resolve()}")

if __name__ == "__main__":
    main()
