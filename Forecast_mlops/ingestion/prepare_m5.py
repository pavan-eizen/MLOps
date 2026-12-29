"""Convert M5 daily item/store demand into this project's weekly contract.

The existing model expects:
``store_id, product_id, week, units, price, promo_flag``.

M5 has one row per item/store and one column per day. This adapter sums each
complete block of seven days into a week, averages the corresponding weekly
sell price, and marks event weeks as promotional. The raw M5 files are never
modified.

Run from ``Forecast_mlops`` after downloading the competition files:

    python -m ingestion.prepare_m5
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parents[1]
DEFAULT_RAW = HERE / "data" / "m5" / "raw"
DEFAULT_OUTPUT = HERE / "work" / "sales.csv"


def _week_metadata(calendar: pd.DataFrame, n_days: int) -> pd.DataFrame:
    calendar = calendar.iloc[:n_days].copy()
    calendar["date"] = pd.to_datetime(calendar["date"])
    calendar["week"] = np.arange(n_days) // 7 + 1
    calendar["promo_flag"] = (
        calendar["event_name_1"].notna()
        | calendar["event_name_2"].notna()
        | calendar["snap_CA"].fillna(0).astype(bool)
        | calendar["snap_TX"].fillna(0).astype(bool)
        | calendar["snap_WI"].fillna(0).astype(bool)
    ).astype(int)
    return calendar.groupby("week", as_index=False).agg(
        date=("date", "min"), promo_flag=("promo_flag", "max"), wm_yr_wk=("wm_yr_wk", "first")
    )


def prepare(raw_dir: Path, output: Path | None = None, chunk_size: int = 500) -> tuple[pd.DataFrame, dict]:
    calendar = pd.read_csv(raw_dir / "calendar.csv")
    prices = pd.read_csv(raw_dir / "sell_prices.csv")
    sales_path = raw_dir / "sales_train_validation.csv"

    day_cols = [c for c in calendar["d"] if c in pd.read_csv(sales_path, nrows=0).columns]
    if len(day_cols) < 7:
        raise ValueError("sales_train_validation.csv does not contain enough daily demand columns")
    complete_days = len(day_cols) - len(day_cols) % 7
    day_cols = day_cols[:complete_days]
    weeks = _week_metadata(calendar, complete_days)

    # Use numeric IDs for compatibility, while retaining the original M5 IDs
    # in the sidecar metadata and deterministic ordering.
    stores = pd.read_csv(sales_path, usecols=["store_id"])["store_id"].drop_duplicates().sort_values()
    store_map = {value: i + 1 for i, value in enumerate(stores)}
    items = pd.read_csv(sales_path, usecols=["item_id"])["item_id"].drop_duplicates().sort_values()
    item_map = {value: i + 1 for i, value in enumerate(items)}

    price_week = prices.assign(
        store_id=prices["store_id"].map(store_map), product_id=prices["item_id"].map(item_map)
    ).groupby(["store_id", "product_id", "wm_yr_wk"], as_index=False)["sell_price"].mean()
    price_week = price_week.rename(columns={"sell_price": "price"})

    outputs: list[pd.DataFrame] = []
    usecols = ["store_id", "item_id", *day_cols]
    for chunk in pd.read_csv(sales_path, usecols=usecols, chunksize=chunk_size):
        values = chunk[day_cols].to_numpy(dtype=np.int32, copy=False)
        values = values[:, : complete_days].reshape(len(chunk), -1, 7).sum(axis=2)
        n_weeks = values.shape[1]
        result = pd.DataFrame(
            {
                "store_id": chunk["store_id"].map(store_map).to_numpy().repeat(n_weeks),
                "product_id": chunk["item_id"].map(item_map).to_numpy().repeat(n_weeks),
                "week": np.tile(np.arange(1, n_weeks + 1), len(chunk)),
                "units": values.reshape(-1),
            }
        )
        outputs.append(result)

    result = pd.concat(outputs, ignore_index=True)
    result = result.merge(weeks[["week", "promo_flag", "wm_yr_wk"]], on="week", validate="many_to_one")
    result = result.merge(price_week, on=["store_id", "product_id", "wm_yr_wk"], how="left", validate="many_to_one")
    result["price"] = result.groupby(["store_id", "product_id"])["price"].transform(lambda s: s.ffill().bfill())
    if result["price"].isna().any():
        raise ValueError("M5 sell prices could not be matched to all item/store series")
    result = result[["store_id", "product_id", "week", "units", "price", "promo_flag"]]

    metadata = {
        "source": "M5 Forecasting Accuracy",
        "source_files": ["calendar.csv", "sales_train_validation.csv", "sell_prices.csv"],
        "rows": int(len(result)),
        "stores": int(result.store_id.nunique()),
        "products": int(result.product_id.nunique()),
        "weeks": int(result.week.nunique()),
        "date_start": weeks.date.min().strftime("%Y-%m-%d"),
        "date_end": weeks.date.max().strftime("%Y-%m-%d"),
        "target_semantics": "daily unit sales summed into complete seven-day weeks",
        "price_semantics": "mean M5 sell_price per item/store/week",
        "promo_semantics": "M5 event or SNAP day present in the week",
        "incomplete_trailing_days_dropped": int(len(calendar) - complete_days),
    }
    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        result.to_csv(output, index=False)
        output.with_suffix(".json").write_text(json.dumps(metadata, indent=2) + "\n")
        output.with_name(f"{output.stem}_id_mapping.json").write_text(json.dumps({
            "store_id_to_m5_store_id": {str(i): str(value) for value, i in store_map.items()},
            "product_id_to_m5_item_id": {str(i): str(value) for value, i in item_map.items()},
            "m5_store_id_to_store_id": {str(value): int(i) for value, i in store_map.items()},
            "m5_item_id_to_product_id": {str(value): int(i) for value, i in item_map.items()},
        }, indent=2) + "\n")
    return result, metadata


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    prepared, metadata = prepare(args.raw_dir, args.output)
    print(f"prepared {len(prepared):,} rows -> {args.output}")
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
