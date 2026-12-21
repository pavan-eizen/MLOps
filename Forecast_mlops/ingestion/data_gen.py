"""Step 1.1 - make fake weekly sales.

Table columns:  store_id, product_id, week, units, price, promo_flag
Size: 20 stores x 30 products x 120 weeks = 72,000 rows.

units = Poisson( base_level x seasonal wave x promo lift x price effect )
    seasonal wave : 1 + 0.2 * sin(2*pi*week/52)
    promo lift    : promo weeks sell +40%
    price effect  : (price / base_price) ** -1.2   (higher price -> fewer units)
Fixed seed -> identical data every run.
"""
from pathlib import Path

import numpy as np
import pandas as pd

N_STORES = 20
N_PRODUCTS = 30
N_WEEKS = 120
SEED = 42
WORK = Path(__file__).resolve().parents[1] / "work"


def make_sales(week_start: int = 1, week_end: int = N_WEEKS, noise_seed: int | None = None) -> pd.DataFrame:
    """Default = the original 120 weeks. A later block (e.g. 121-140) keeps the SAME stores/products/base levels
    (first two draws of seed 42) but uses its own noise seed, so it is genuinely new data."""
    rng = np.random.default_rng(SEED)

    # 1) every (store, product, week) combination
    idx = pd.MultiIndex.from_product(
        [range(1, N_STORES + 1), range(1, N_PRODUCTS + 1), range(week_start, week_end + 1)],
        names=["store_id", "product_id", "week"])
    df = idx.to_frame(index=False)

    # 2) base level per store-product, base price per product
    base_level = pd.Series(rng.lognormal(mean=2.8, sigma=0.6, size=N_STORES * N_PRODUCTS),
                           index=pd.MultiIndex.from_product([range(1, N_STORES + 1), range(1, N_PRODUCTS + 1)]))
    base_price = pd.Series(rng.uniform(2.0, 12.0, N_PRODUCTS), index=range(1, N_PRODUCTS + 1))
    if noise_seed is not None:
        rng = np.random.default_rng(noise_seed)      # fresh noise; base levels above stay identical
    level = base_level.loc[list(zip(df.store_id, df.product_id))].to_numpy()
    bprice = base_price.loc[df.product_id].to_numpy()

    # 3) promo weeks (~10%, random) and the weekly price (promo = ~15% off, plus small noise)
    df["promo_flag"] = (rng.random(len(df)) < 0.10).astype(int)
    df["price"] = np.round(bprice * np.where(df.promo_flag == 1, 0.85, 1.0) * rng.normal(1.0, 0.02, len(df)), 2)

    # 4) expected units
    season = 1 + 0.2 * np.sin(2 * np.pi * df.week / 52)
    promo_lift = np.where(df.promo_flag == 1, 1.4, 1.0)
    price_effect = (df.price / bprice) ** -1.2
    expected = level * season * promo_lift * price_effect

    # 5) whole-number units with noise
    df["units"] = rng.poisson(expected)
    return df[["store_id", "product_id", "week", "units", "price", "promo_flag"]]


if __name__ == "__main__":
    df = make_sales()
    WORK.mkdir(exist_ok=True)
    df.to_csv(WORK / "sales.csv", index=False)
    print("shape:", df.shape)
    print("nulls:\n", df.isna().sum())
    print("min units:", df.units.min(), "| mean units:", round(df.units.mean(), 1))
    print(df.head())
