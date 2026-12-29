"""Drift tests (monitoring/drift.py). Pure computation on synthetic data - no registry, nothing written.
Run: python -m monitoring.test_drift"""
from pathlib import Path
import os

import numpy as np
import pandas as pd

from monitoring import drift
from monitoring.stress_test import make_scenario

HERE = Path(__file__).resolve().parents[1]
history = pd.read_csv(os.environ.get("MLOPS_TEST_SALES", HERE / "work" / "sales.csv"))
ref = drift.Reference(history)
ok_count = 0


def check(name, cond, extra=""):
    global ok_count
    print(("PASS " if cond else "FAIL "), name, extra)
    assert cond, name
    ok_count += 1


def flagged(**changes):
    return drift.assess(drift.weekly(ref, make_scenario(**changes)))


# ---- the building blocks ----
same = np.full(10, 0.1)
check("psi: identical distributions -> 0", drift.psi(same, same) < 1e-9)
check("psi: a big shift is above the DRIFT limit", drift.psi(same, np.array([.4, .2, .1, .1, .05, .05, .05, .02, .02, .01])) > drift.PSI_DRIFT)
check("status: thresholds", (drift.status(.05), drift.status(.15), drift.status(.4)) == ("stable", "WATCH", "DRIFT"))
check("reference: last 52 weeks, usual price ratio near 1, seasonal profile covers the year",
      ref.weeks == (69, 120) and abs(ref.values["price_ratio"].mean() - 1) < 0.05 and len(ref.season) == 52 and abs(ref.season.mean() - 1) < 1e-9)

# ---- scenarios: what must and must not be flagged ----
check("control (nothing changed): no flag at all", flagged() == {})
check("one holiday spike week: NOT flagged (persistence)", flagged(spike={125: 2.5}) == {})
a = flagged(price=1.25)
check("price list +25%: price_ratio DRIFT", a.get("price_ratio", {}).get("level") == "DRIFT")
check("demand -30%: rel_units DRIFT", flagged(demand=0.7).get("rel_units", {}).get("level") == "DRIFT")
check("demand +30%: rel_units DRIFT", flagged(demand=1.3).get("rel_units", {}).get("level") == "DRIFT")
pf = flagged(promo_share=0.35).get("promo_flag", {})      # level = the weaker of the last 2 weeks (one week was 0.243), so check the mean too
check("promo surge: promo_flag flagged, average PSI above the DRIFT limit", pf.get("level") in ("WATCH", "DRIFT") and pf.get("psi", 0) > drift.PSI_DRIFT)
check("seasonality shifted: caught thanks to the seasonal adjustment", flagged(season_phase=10.0, season_amp=0.4).get("rel_units", {}).get("level") == "DRIFT")
check("noisy demand: rel_units DRIFT", flagged(noise=2.0).get("rel_units", {}).get("level") == "DRIFT")

# ---- the three TYPES: which one is named for which situation ----
def types(**changes):
    d = make_scenario(**changes)
    found = drift.classify(drift.assess(drift.weekly(ref, d)), drift.compare_concept(ref, d[d.week > 128]))
    return {x["type"] for x in found}

check("types: control -> none", types() == set())
check("types: holiday spike -> none", types(spike={125: 2.5}) == set())
check("types: promo surge -> covariate (and the sales follow: prior), NOT concept", {"covariate"} <= types(promo_share=0.35) and not {"concept", "concept_inconclusive"} & types(promo_share=0.35))
check("types: promo lift 1.4 -> 2.2 -> concept ONLY (inputs and overall level look normal)", types(promo_lift=2.2) == {"concept"})
check("types: shoppers more price-sensitive -> concept ONLY", types(elasticity=2.2) == {"concept"})
check("types: demand -30% -> prior, concept can not be separated", types(demand=0.7) == {"prior", "concept_inconclusive"})
check("types: price list +25% -> covariate, and concept is inconclusive (not blamed)",
      "covariate" in types(price=1.25) and "concept" not in types(price=1.25) and "concept_inconclusive" in types(price=1.25))
d_ = make_scenario(promo_lift=2.2)
c_ = drift.compare_concept(ref, d_[d_.week > 128])
check("concept: the shift shows in the promo rows, not the regular rows", c_["promo"]["status"] == "DRIFT" and c_["regular"]["status"] == "stable",
      f"promo {c_['promo']['psi']:.2f}, regular {c_['regular']['psi']:.2f}")
check("concept: a group with too few rows is skipped", drift.compare_concept(ref, make_scenario().query("week == 132 and store_id == 1")) == {})
found = drift.classify(drift.assess(drift.weekly(ref, make_scenario(promo_lift=2.2))), c_)
check("classify: every finding has a meaning and an action", all(x["meaning"] and x["action"] and x["evidence"] for x in found) and len(found) == 1)

# ---- persistence on hand-made weekly results ----
def wk(week, st, p):
    return {"week": week, "rel_units": {"psi": p, "status": st}}
check("persistence: one bad week is ignored", drift.assess([wk(1, "stable", .0), wk(2, "DRIFT", .5), wk(3, "stable", .0)]) == {})
r = drift.assess([wk(1, "stable", .0), wk(2, "DRIFT", .5), wk(3, "DRIFT", .6)])
check("persistence: two bad weeks in a row -> DRIFT since the second", r["rel_units"]["level"] == "DRIFT" and r["rel_units"]["since_week"] == 3)
r = drift.assess([wk(1, "WATCH", .15), wk(2, "DRIFT", .5)])
check("persistence: WATCH then DRIFT counts as WATCH (the weaker level)", r["rel_units"]["level"] == "WATCH")

# ---- plan check, BEFORE the week ----
plan = make_scenario()[lambda d: d.week == 121][["store_id", "product_id", "promo_flag", "price"]]
ok = drift.check_plan(history, plan, ref)
check("plan: a normal plan is stable", set(ok) == {"price_ratio", "promo_flag", "promo_depth"} and all(v["status"] == "stable" for v in ok.values()),
      str({k: round(v["psi"], 3) for k, v in ok.items()}))
hike = drift.check_plan(history, plan.assign(price=plan.price * 1.25), ref)
check("plan: prices 25% above usual -> price_ratio DRIFT", hike["price_ratio"]["status"] == "DRIFT", f"PSI {hike['price_ratio']['psi']:.2f}")
many_promos = plan.assign(promo_flag=(np.arange(len(plan)) % 3 == 0).astype(int))
check("plan: a third of rows on promo -> promo_flag DRIFT", drift.check_plan(history, many_promos, ref)["promo_flag"]["status"] == "DRIFT")
unk = drift.check_plan(history, pd.concat([plan, plan.head(3).assign(product_id=99)]), ref)
check("plan: unknown products are counted, not a crash", unk["price_ratio"]["unmatched"] == 3)
check("plan: describe gives one line per feature", len(drift.describe_plan_check(ok)) == 3)

# ---- prediction drift ----
recent = history[history.week > 116].groupby("week").units.sum().mean()
check("forecast vs recent: close -> stable", drift.forecast_vs_recent(recent * 1.1, history)["status"] == "stable")
check("forecast vs recent: 50% away -> WATCH", drift.forecast_vs_recent(recent * 1.5, history)["status"] == "WATCH")


# ---- current-state assess, promo depth (blind spot of fixed-bin PSI) ----
deeper = make_scenario(price=1.0)
deeper = deeper.assign(price=np.where(deeper.promo_flag == 1, deeper.price * (0.70 / 0.85), deeper.price))   # 15% off -> 30% off
d_pooled = drift.compare_depth(ref, deeper[deeper.week >= 129])
check("depth: deeper promo discount is caught (pooled 4 weeks)", d_pooled and d_pooled["status"] == "DRIFT", str(d_pooled and round(d_pooled["psi"], 2)))
d_ctrl = drift.compare_depth(ref, make_scenario()[lambda d: d.week >= 129])
check("depth: control stays stable (pooled 4 weeks)", d_ctrl and d_ctrl["status"] == "stable", str(d_ctrl and round(d_ctrl["psi"], 3)))
check("depth: one noisy week only reports a clear DRIFT", drift.compare_depth(ref, make_scenario()[lambda d: d.week == 125], single_week=True)["status"] == "stable")
gradual = flagged(demand=1.0, spike={})   # placeholder: control has no flag
check("assess: control has no flags (current-state semantics)", gradual == {})

print(f"\nall {ok_count} drift checks passed")
