"""Stage 11 - SERVING: a small web service (FastAPI) + page that forecasts next week with the current `champion`.

Start it from the project root:
    python -m serving.app                                  -> http://127.0.0.1:8000   (page)   /docs (API docs)
    uvicorn serving.app:create_app --factory --port 8000   (same thing)

What it does
    - loads models:/weekly_forecast@champion and work/sales.csv at start-up
    - forecasts the ONE week right after the history (the model uses lag_1, so it cannot forecast further ahead)
    - reuses inference.predict.make_forecast, so the checks are the same as the weekly script: clean history,
      52 weeks of history per store-product, no unknown store-products, no duplicate rows
    - POST /api/reload picks up a newly promoted champion and newly appended sales without restarting

What it does NOT do
    - it does not save forecasts. The official weekly forecast is still made by `python -m inference.predict`, which saves
      the record monitor.py scores later. Anything asked through this service is ad hoc (what-if) and leaves no record.
    - no login. It listens on 127.0.0.1 only; put it behind real authentication before exposing it anywhere else.

Settings (environment variables): MLFLOW_TRACKING_URI (default sqlite:///work/mlflow.db), SALES_CSV (default work/sales.csv)
"""
import io
import os
import threading
from datetime import datetime, timezone
from pathlib import Path

import mlflow
import pandas as pd
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response
from mlflow import MlflowClient
from pydantic import BaseModel, Field, model_validator

from features.features import KEYS
from inference import predict as P
from serving import health as H

ROOT = Path(__file__).resolve().parents[1]
STATIC = Path(__file__).resolve().parent / "static"
HISTORY_WEEKS = 60          # lag_52 needs 52 weeks; a few extra for safety. Keeps each request fast.
MAX_ITEMS = 5000


class Item(BaseModel):
    store_id: int
    product_id: int
    promo_flag: int = Field(0, ge=0, le=1)
    price: float = Field(gt=0)


class ForecastRequest(BaseModel):
    items: list[Item] = Field(min_length=1, max_length=MAX_ITEMS)

    @model_validator(mode="after")
    def no_duplicates(self):
        keys = [(i.store_id, i.product_id) for i in self.items]
        if len(keys) != len(set(keys)):
            raise ValueError("duplicate (store_id, product_id) rows in the request")
        return self


class Service:
    """Holds the champion model and the sales history; `load()` refreshes both."""

    def __init__(self, tracking_uri: str, sales_path: Path):
        self.tracking_uri, self.sales_path = tracking_uri, Path(sales_path)
        self.lock = threading.Lock()
        self.load()

    def load(self):
        model, version = P.load_champion(self.tracking_uri)              # SystemExit if there is no champion
        history = pd.read_csv(self.sales_path)
        tags = MlflowClient().get_model_version(P.MODEL_NAME, str(version)).tags
        with self.lock:
            self.model, self.version, self.history = model, str(version), history
            self.tags = dict(tags)
            self.loaded_at = datetime.now(timezone.utc).isoformat(timespec="seconds")

    @property
    def week(self) -> int:
        return int(self.history.week.max()) + 1

    def forecast(self, plan: pd.DataFrame) -> pd.DataFrame:
        with self.lock:
            model, history, week = self.model, self.history, self.week
        unknown = plan[KEYS].merge(history[KEYS].drop_duplicates(), how="left", indicator=True).query("_merge == 'left_only'")
        if len(unknown):                                                  # checked here: an all-unknown plan would leave no history at all
            raise HTTPException(status_code=422, detail=f"{len(unknown)} plan rows are store-products with no history "
                                f"(e.g. store {int(unknown.store_id.iloc[0])}, product {int(unknown.product_id.iloc[0])}) - this model cannot forecast them")
        recent = history[history.week > history.week.max() - HISTORY_WEEKS]
        recent = recent.merge(plan[KEYS].drop_duplicates(), on=KEYS)      # only the series that were asked for
        try:
            return P.make_forecast(model, recent, plan, week)
        except SystemExit as e:                                           # predict.py reports problems this way
            raise HTTPException(status_code=422, detail=str(e))


def create_app(tracking_uri: str | None = None, sales_path: str | Path | None = None) -> FastAPI:
    svc = Service(tracking_uri or os.environ.get("MLFLOW_TRACKING_URI") or f"sqlite:///{ROOT / 'work' / 'mlflow.db'}",
                  sales_path or os.environ.get("SALES_CSV") or ROOT / "work" / "sales.csv")
    app = FastAPI(title="Weekly forecast", description="Forecast next week with the champion model.")
    app.state.service = svc

    def result(items: list[Item]) -> dict:
        plan = pd.DataFrame([i.model_dump() for i in items])
        fc = svc.forecast(plan).merge(plan, on=KEYS)
        rows = [{"store_id": int(r.store_id), "product_id": int(r.product_id), "promo_flag": int(r.promo_flag),
                 "price": float(r.price), "forecast_units": round(float(r.pred), 2)} for r in fc.itertuples()]
        return {"week": svc.week, "model_version": svc.version, "count": len(rows),
                "total_units": round(sum(r["forecast_units"] for r in rows), 2), "forecasts": rows}

    @app.get("/", include_in_schema=False)
    def page():
        return FileResponse(STATIC / "index.html")

    sales_path_ = Path(sales_path or os.environ.get("SALES_CSV") or ROOT / "work" / "sales.csv")
    pred_dir = Path(os.environ.get("PRED_DIR") or sales_path_.parent / "predictions")

    def read_only(fn, *a):
        """Run a health helper and turn its expected failures into clean HTTP errors."""
        try:
            return fn(*a)
        except LookupError as e:
            raise HTTPException(status_code=404, detail=str(e))
        except ValueError as e:
            raise HTTPException(status_code=422, detail=str(e))

    @app.get("/health", include_in_schema=False)
    def health_page():
        return FileResponse(STATIC / "health.html")

    @app.get("/api/monitor/versions")
    def monitor_versions():
        return {"champion": svc.version, "versions": H.clean(H.model_versions(svc.tracking_uri))}

    @app.get("/api/monitor/overview")
    def monitor_overview(version: str | None = None):
        """Status of one model version (default: the champion): HEALTHY / WATCH / RETRAIN, the rules behind it and what to do."""
        return H.overview(svc.tracking_uri, version or svc.version, H.load_sales(sales_path_), pred_dir)

    @app.get("/api/monitor/weeks")
    def monitor_weeks():
        return {"weeks": H.forecast_weeks(H.load_sales(sales_path_), pred_dir)}

    @app.get("/api/monitor/week/{week}")
    def monitor_week(week: int):
        """Score one saved forecast against the actuals now. Read-only: nothing is logged."""
        return read_only(H.check_week, svc.tracking_uri, week, H.load_sales(sales_path_), pred_dir)

    @app.get("/api/example-plan", include_in_schema=False)
    def example_plan():
        """A plan to try the checks with: last week's own price and promotion for every store-product (so it looks normal)."""
        h = svc.history
        last = h[h.week == h.week.max()][[*KEYS, "promo_flag", "price"]].sort_values(KEYS)
        return Response(last.to_csv(index=False), media_type="text/csv", headers={"Content-Disposition": "attachment; filename=example_plan.csv"})

    @app.post("/api/plan-check")
    async def plan_check(file: UploadFile = File(...)):
        """BEFORE forecasting: upload the plan csv, get the forecast total and whether the plan / forecast look unusual."""
        try:
            df = pd.read_csv(io.BytesIO(await file.read()))
        except Exception:
            raise HTTPException(status_code=422, detail="could not read the file as csv")
        missing = [c for c in P.PLAN_COLS if c not in df.columns]
        if missing:
            raise HTTPException(status_code=422, detail=f"plan is missing columns: {missing}")
        try:
            req = ForecastRequest(items=[Item(**r) for r in df[P.PLAN_COLS].to_dict("records")])
        except Exception as e:
            raise HTTPException(status_code=422, detail=f"invalid plan: {e}")
        plan = pd.DataFrame([i.model_dump() for i in req.items])
        fc = svc.forecast(plan)
        total = float(fc.pred.sum())
        out = H.plan_check(svc.history, plan, total)
        out.update(week=svc.week, model_version=svc.version, forecast_total=round(total, 2))
        return out

    @app.get("/api/health")
    def health():
        return {"status": "ok", "model_version": svc.version}

    @app.get("/api/model")
    def model_info():
        t = svc.tags
        return {"name": P.MODEL_NAME, "alias": "champion", "version": svc.version, "loaded_at": svc.loaded_at,
                "forecast_week": svc.week, "history_last_week": svc.week - 1, "history_rows": len(svc.history),
                "golden_wmape": float(t["gate_golden_wmape"]) if "gate_golden_wmape" in t else None,
                "golden_version": t.get("gate_golden_version")}

    @app.get("/api/options")
    def options():
        """Stores, products and a suggested price per product (median non-promo price of the last 13 weeks)."""
        h = svc.history
        recent = h[(h.week > h.week.max() - 13) & (h.promo_flag == 0)]
        price = recent.groupby("product_id").price.median().round(2)
        return {"week": svc.week, "stores": sorted(int(s) for s in h.store_id.unique()),
                "products": [{"product_id": int(p), "base_price": float(price.get(p, h[h.product_id == p].price.median()))}
                             for p in sorted(h.product_id.unique())]}

    @app.get("/api/history")
    def history(store_id: int, product_id: int, weeks: int = 12):
        h = svc.history
        s = h[(h.store_id == store_id) & (h.product_id == product_id)].sort_values("week").tail(max(1, min(weeks, 104)))
        if s.empty:
            raise HTTPException(status_code=404, detail=f"no history for store {store_id}, product {product_id}")
        return {"store_id": store_id, "product_id": product_id,
                "history": [{"week": int(r.week), "units": int(r.units), "promo_flag": int(r.promo_flag)} for r in s.itertuples()]}

    @app.post("/api/forecast")
    def forecast(req: ForecastRequest):
        return result(req.items)

    @app.post("/api/forecast/upload")
    async def forecast_upload(file: UploadFile = File(...)):
        """A plan csv with columns store_id, product_id, promo_flag, price."""
        try:
            df = pd.read_csv(io.BytesIO(await file.read()))
        except Exception:
            raise HTTPException(status_code=422, detail="could not read the file as csv")
        missing = [c for c in P.PLAN_COLS if c not in df.columns]
        if missing:
            raise HTTPException(status_code=422, detail=f"plan is missing columns: {missing}")
        try:
            req = ForecastRequest(items=[Item(**r) for r in df[P.PLAN_COLS].to_dict("records")])
        except Exception as e:
            raise HTTPException(status_code=422, detail=f"invalid plan: {e}")
        return result(req.items)

    @app.post("/api/reload")
    def reload():
        """Pick up a newly promoted champion and newly appended sales."""
        before = svc.version
        svc.load()
        return {"model_version_before": before, "model_version": svc.version, "forecast_week": svc.week}

    return app


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(create_app(), host=os.environ.get("HOST", "127.0.0.1"), port=int(os.environ.get("PORT", "8000")))
