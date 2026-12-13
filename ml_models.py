"""Anomaly detection (IsolationForest) + failure classification + RUL regression."""
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest, RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score, mean_absolute_error
from sklearn.preprocessing import StandardScaler

from data_generator import SENSORS, DEGRADE_WINDOW


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values(["equipment_id", "step"]).copy()
    g = df.groupby("equipment_id")
    for s in SENSORS:
        df[f"{s}_mean10"] = g[s].transform(lambda x: x.rolling(10, min_periods=1).mean())
        df[f"{s}_std10"] = g[s].transform(lambda x: x.rolling(10, min_periods=2).std()).fillna(0)
        df[f"{s}_slope"] = g[s].transform(lambda x: x.diff(10)).fillna(0)
    return df


FEATURES = SENSORS + [f"{s}_{k}" for s in SENSORS for k in ("mean10", "std10", "slope")]


class MaintenanceModels:
    def __init__(self):
        self.scaler = StandardScaler()
        self.iso = IsolationForest(n_estimators=200, contamination=0.02, random_state=0)
        self.clf = RandomForestClassifier(n_estimators=200, class_weight="balanced_subsample",
                                          min_samples_leaf=3, n_jobs=-1, random_state=0)
        self.reg = RandomForestRegressor(n_estimators=150, min_samples_leaf=3, n_jobs=-1, random_state=0)
        self.baseline = {}
        self.metrics = {}

    # ---------- training ----------
    def fit(self, df: pd.DataFrame, train_frac: float = 0.7) -> dict:
        feat = add_features(df)
        cutoff = feat.groupby("equipment_id")["step"].transform("max") * train_frac
        train, test = feat[feat["step"] <= cutoff], feat[feat["step"] > cutoff]

        healthy = train[train["rul"] > DEGRADE_WINDOW + 50]
        self.baseline = {
            "mean": healthy[SENSORS].mean().to_dict(),
            "std": healthy[SENSORS].std().replace(0, 1e-6).to_dict(),
        }
        self.scaler.fit(healthy[FEATURES])
        self.iso.fit(self.scaler.transform(healthy[FEATURES]))

        self.clf.fit(train[FEATURES], train["failure_soon"])
        self.reg.fit(train[FEATURES], train["rul"])

        prob = self.clf.predict_proba(test[FEATURES])[:, 1]
        pred = (prob >= 0.5).astype(int)
        y = test["failure_soon"]
        self.metrics = {
            "precision": float(precision_score(y, pred, zero_division=0)),
            "recall": float(recall_score(y, pred, zero_division=0)),
            "f1": float(f1_score(y, pred, zero_division=0)),
            "roc_auc": float(roc_auc_score(y, prob)),
            "rul_mae_steps": float(mean_absolute_error(test["rul"], self.reg.predict(test[FEATURES]))),
            "n_train": int(len(train)), "n_test": int(len(test)),
        }
        return self.metrics

    # ---------- inference ----------
    def score(self, df: pd.DataFrame) -> pd.DataFrame:
        """Return feature-enriched frame with anomaly_score, is_anomaly, failure_prob, rul_pred."""
        feat = add_features(df)
        X = feat[FEATURES]
        Xs = self.scaler.transform(X)
        feat["anomaly_score"] = -self.iso.decision_function(Xs)   # higher = more anomalous
        feat["is_anomaly"] = self.iso.predict(Xs) == -1
        feat["failure_prob"] = self.clf.predict_proba(X)[:, 1]
        feat["rul_pred"] = self.reg.predict(X)
        return feat

    def save(self, path="models.joblib"):
        joblib.dump(self, path)

    @staticmethod
    def load(path="models.joblib"):
        return joblib.load(path)
