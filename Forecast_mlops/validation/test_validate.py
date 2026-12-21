"""Plant one error at a time in good data and check the validator reacts. Run: python -m validation.test_validate"""
import pandas as pd

from ingestion.data_gen import make_sales
from validation.validate import validate

good = make_sales()
hist = good[good.week <= 100]
base = good[good.week > 100].copy()


def codes(df):
    r = validate(df, hist)
    return r["ok"], {x["check"] for x in r["hard_failures"]}, {x["check"] for x in r["warnings"]}


def case(name, df, want_ok, hard=(), warn=()):
    ok, h, w = codes(df)
    good_ = ok == want_ok and set(hard) <= h and set(warn) <= w
    print(("PASS" if good_ else "FAIL"), name, "->", "ok" if ok else "blocked", sorted(h), sorted(w))
    assert good_, name


case("clean data", base, True)
case("missing column", base.drop(columns=["price"]), False, ["columns_missing"])
x = base.copy(); x.loc[x.index[:5], "units"] = None
case("nulls", x, False, ["nulls"])
case("duplicate rows", pd.concat([base, base.head(10)]), False, ["duplicate_rows"])
x = base.copy(); x.loc[x.index[0], "units"] = -3
case("negative units", x, False, ["negative_units"])
x = base.copy(); x.loc[x.index[0], "price"] = 0
case("zero price", x, False, ["bad_price"])
x = base.copy(); x.loc[x.index[0], "promo_flag"] = 2
case("bad promo flag", x, False, ["bad_promo_flag"])
case("missing week", base[~((base.store_id == 1) & (base.product_id == 1) & (base.week == 105))], False, ["missing_weeks"])
x = base.copy(); x.loc[x.store_id == 1, "store_id"] = 99
case("new store id", x, True, warn=["new_store_ids"])
x = base.copy(); x["price"] = x.price * 1.6
case("price jump", x, True, warn=["price_shift"])
x = base.copy(); x["units"] = (x.units * 0.5).astype(int)
case("units drop", x, True, warn=["units_shift"])
x = base.copy(); x["promo_flag"] = 1
case("promo share", x, True, warn=["promo_share"])
x = base.copy(); x["units"] = (x.units * 0.7).astype(int)
case("units -30% (was missed at the old 30% limit)", x, True, warn=["units_shift"])
x = base.copy(); x["price"] = x.price * 1.25
case("price +25% (was missed at the old 30% limit)", x, True, warn=["price_shift"])
print("all validator tests passed")
