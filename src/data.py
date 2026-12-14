"""Load and clean WFP Pakistan monthly retail food prices."""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CSV = ROOT / "data" / "wfp_food_prices_pak.csv"

def load_prices(path=CSV):
    df = pd.read_csv(path, parse_dates=False)
    df = df[~df["date"].astype(str).str.startswith("#")]  # HDX tag row
    df["date"] = pd.to_datetime(df["date"]).dt.to_period("M").dt.to_timestamp()
    df["price"] = pd.to_numeric(df["price"], errors="coerce")
    df = df[(df.pricetype == "Retail") & (df.price > 0)]
    df = df[~df.commodity.str.startswith(("Fuel", "Wage"))]
    keys = ["commodity", "unit", "market", "date"]
    return df.groupby(keys, as_index=False)["price"].mean()

def series_dict(df, min_months=60):
    """One gap-free monthly series per (commodity, city), ending at the latest month."""
    out, last = {}, df.date.max()
    for (item, city), g in df.groupby(["commodity", "market"]):
        s = g.set_index("date").price.asfreq("MS").ffill(limit=3)
        if s.isna().any():  # keep only the part after the last long gap
            s = s.loc[s[s.isna()].index[-1]:].iloc[1:]
        if len(s) >= min_months and s.index[-1] == last:
            out[(item, city)] = s
    return out
