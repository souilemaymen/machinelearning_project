"""Entraîne un modèle ; ne remplace celui en production que s'il est meilleur."""
import json
import os
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder

from app.db import connect

CAT = ["manufacturer", "model", "condition", "cylinders", "fuel",
       "title_status", "transmission", "drive", "type", "state"]
NUM = ["year", "odometer"]
CSV = os.getenv("CSV_PATH", "data/vehicles.csv")
CURRENT = "models/current.joblib"


def clean(df):
    df = df[df["price"].between(1000, 100000) & df["year"].between(1990, 2027)
            & df["odometer"].between(100, 400000)]
    df = df.dropna(subset=["manufacturer", "model"])
    df = df[df["VIN"].isna() | ~df["VIN"].duplicated()].drop(columns="VIN").drop_duplicates()
    df[CAT] = df[CAT].fillna("inconnu")
    return df.reset_index(drop=True)


def feedback():
    """Prix réels saisis sur la plateforme."""
    with connect() as con:
        rows = con.execute("SELECT features, real_price FROM predictions "
                           "WHERE real_price IS NOT NULL").fetchall()
    return pd.DataFrame([{**json.loads(r["features"]), "price": r["real_price"]} for r in rows])


def main():
    df = clean(pd.read_csv(CSV, usecols=CAT + NUM + ["price", "VIN"]))
    # Jeu de test stable : une annonce reste du même côté à chaque réentraînement.
    is_test = pd.util.hash_pandas_object(df[CAT + NUM + ["price"]], index=False) % 5 == 0
    train, test = df[~is_test], df[is_test]
    extra = feedback()
    if len(extra):
        train = pd.concat([train, extra], ignore_index=True)

    pre = ColumnTransformer(
        [("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), CAT)],
        remainder="passthrough")
    model = TransformedTargetRegressor(
        Pipeline([("pre", pre), ("lgbm", LGBMRegressor(
            n_estimators=1500, learning_rate=0.05, num_leaves=127, verbose=-1))]),
        func=np.log1p, inverse_func=np.expm1)
    model.fit(train[CAT + NUM], train["price"])
    mae = float(mean_absolute_error(test["price"], model.predict(test[CAT + NUM])))

    if os.path.exists(CURRENT):
        old = joblib.load(CURRENT)["model"]
        old_mae = float(mean_absolute_error(test["price"], old.predict(test[CAT + NUM])))
        if mae >= old_mae:
            print(f"Modèle conservé : nouveau MAE {mae:.0f} $, actuel {old_mae:.0f} $")
            return

    version = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    top = df.groupby("manufacturer")["model"].apply(lambda s: s.value_counts().head(60).index.tolist())
    bundle = {"model": model, "version": version, "mae": round(mae), "rows": len(train),
              "features": CAT + NUM, "catalog": top.to_dict()}
    joblib.dump(bundle, f"models/{version}.joblib", compress=3)   # historique, pour revenir en arrière
    joblib.dump(bundle, CURRENT + ".tmp", compress=3)
    os.replace(CURRENT + ".tmp", CURRENT)                         # remplacement atomique
    print(f"Nouveau modèle {version} en production, MAE {mae:.0f} $")


if __name__ == "__main__":
    main()
