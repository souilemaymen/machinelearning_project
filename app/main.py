import json
import os
from typing import Optional

import joblib
import pandas as pd
from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
import time
import urllib.request
from app.db import connect

PATH = "models/current.joblib"
ADMIN_KEY = os.getenv("ADMIN_KEY", "")
app = FastAPI(title="AutoPrix")
_cache = {"mtime": None, "bundle": None}


def bundle():
    """Recharge le modèle à chaud quand le fichier change."""
    if not os.path.exists(PATH):
        raise HTTPException(503, "Aucun modèle : lancez d'abord l'entraînement.")
    mtime = os.path.getmtime(PATH)
    if mtime != _cache["mtime"]:
        _cache.update(mtime=mtime, bundle=joblib.load(PATH))
    return _cache["bundle"]


def admin(x_api_key: str = Header("")):
    if not ADMIN_KEY or x_api_key != ADMIN_KEY:
        raise HTTPException(401, "Clé administrateur invalide.")


class Car(BaseModel):
    manufacturer: str
    model: str
    year: int = Field(ge=1990, le=2027)
    odometer: int = Field(ge=100, le=400000)
    condition: str = "inconnu"
    cylinders: str = "inconnu"
    fuel: str = "inconnu"
    title_status: str = "inconnu"
    transmission: str = "inconnu"
    drive: str = "inconnu"
    type: str = "inconnu"
    state: str = "inconnu"


class Sale(BaseModel):
    prediction_id: int
    real_price: float = Field(ge=1000, le=100000)


@app.get("/")
def home():
    return FileResponse("app/index.html")


@app.get("/health")
def health():
    return {"status": "ok", "version": bundle()["version"]}


@app.get("/catalog")
def catalog():
    return bundle()["catalog"]


@app.post("/predict")
def predict(car: Car):
    b = bundle()
    row = {k: v.strip().lower() if isinstance(v, str) else v for k, v in car.model_dump().items()}
    price = round(float(b["model"].predict(pd.DataFrame([row])[b["features"]])[0]))
    with connect() as con:
        pid = con.execute("INSERT INTO predictions(features, predicted, model_version) VALUES (?,?,?)",
                          (json.dumps(row), price, b["version"])).lastrowid
    return {"id": pid, "price_usd": price, "typical_error_usd": b["mae"]}


@app.post("/feedback", dependencies=[Depends(admin)])
def add_feedback(sale: Sale):
    with connect() as con:
        done = con.execute("UPDATE predictions SET real_price=? WHERE id=?",
                           (sale.real_price, sale.prediction_id)).rowcount
    if not done:
        raise HTTPException(404, "Estimation introuvable.")
    return {"ok": True}


@app.get("/stats", dependencies=[Depends(admin)])
def stats():
    with connect() as con:
        r = con.execute("SELECT COUNT(*) total, COUNT(real_price) sales, "
                        "AVG(ABS(predicted-real_price)) live_mae FROM predictions").fetchone()
    b = bundle()
    return {**dict(r), "test_mae": b["mae"], "version": b["version"], "training_rows": b["rows"]}
_rates = {"at": 0.0, "data": None}


@app.get("/rates")
def rates():
    if time.time() - _rates["at"] > 12 * 3600:
        try:
            with urllib.request.urlopen("https://open.er-api.com/v6/latest/USD", timeout=5) as r:
                j = json.load(r)
            _rates.update(at=time.time(), data={
                "USD": 1, "TND": j["rates"]["TND"], "EUR": j["rates"]["EUR"],
                "date": j["time_last_update_utc"][:16]})
        except (OSError, KeyError, ValueError):
            pass  # on garde les derniers taux connus
    return _rates["data"] or {"USD": 1}