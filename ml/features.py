import os
import pandas as pd

NUMERIC_COLS = ["day_of_week", "distance", "is_weekend", "is_evening_peak", "is_long_haul"]
CATEGORICAL_COLS = ["carrier", "origin", "dest", "dep_time_blk"]

CARRIER_NAMES = {
    "AA": "American Airlines",
    "DL": "Delta Air Lines",
    "UA": "United Airlines",
    "WN": "Southwest Airlines",
    "B6": "JetBlue Airways",
    "AS": "Alaska Airlines",
    "NK": "Spirit Airlines",
    "F9": "Frontier Airlines",
    "OO": "SkyWest Airlines",
    "YX": "Republic Airways",
}

def load_and_normalize_dataset(csv_path: str = "data/flight_delays.csv", sample_size: int = 25000) -> pd.DataFrame:
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Файл {csv_path} не знайдено. Завантажте датасет у папку data/.")

    df = pd.read_csv(csv_path)
    rename_map = {
        "OP_UNIQUE_CARRIER": "carrier",
        "ORIGIN": "origin",
        "DEST": "dest",
        "DAY_OF_WEEK": "day_of_week",
        "DEP_TIME_BLK": "dep_time_blk",
        "DISTANCE": "distance",
        "DEP_DEL15": "delayed",
    }
    df = df.rename(columns={k: v for k, v in rename_map.items() if k in df.columns})
    df = df.dropna(subset=["delayed"]).copy()
    df["delayed"] = df["delayed"].astype(int)

    if len(df) > sample_size:
        df = df.sample(n=sample_size, random_state=42).reset_index(drop=True)
    return df

def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    data = df.copy()
    data["day_of_week"] = pd.to_numeric(data.get("day_of_week", 3), errors="coerce").fillna(3).astype(int)
    data["distance"] = pd.to_numeric(data.get("distance", 750.0), errors="coerce").fillna(750.0)

    for col in CATEGORICAL_COLS:
        if col in data.columns:
            data[col] = data[col].fillna("Unknown").astype(str)
        else:
            data[col] = "Unknown"

    # Обмежуємо рідкісні аеропорти топ-35, решту позначаємо як Other
    data["is_weekend"] = data["day_of_week"].isin([5, 6, 7]).astype(int)
    evening_blocks = {"1600-1659", "1700-1759", "1800-1859", "1900-1959", "2000-2059", "2100-2159"}
    data["is_evening_peak"] = data["dep_time_blk"].isin(evening_blocks).astype(int)
    data["is_long_haul"] = (data["distance"] >= 1500).astype(int)
    return data