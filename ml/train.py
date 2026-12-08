import json
import os
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier, VotingClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from features import CATEGORICAL_COLS, NUMERIC_COLS, engineer_features, load_and_normalize_dataset

def main():
    os.makedirs("models", exist_ok=True)
    raw_df = load_and_normalize_dataset("data/flight_delays.csv", sample_size=25000)

    # Групуємо рідкісні аеропорти для стабільності моделі
    top_origins = set(raw_df["origin"].value_counts().head(35).index)
    top_dests = set(raw_df["dest"].value_counts().head(35).index)
    raw_df["origin"] = raw_df["origin"].apply(lambda x: x if x in top_origins else "Other")
    raw_df["dest"] = raw_df["dest"].apply(lambda x: x if x in top_dests else "Other")

    df = engineer_features(raw_df)
    X = df[NUMERIC_COLS + CATEGORICAL_COLS]
    y = df["delayed"]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, stratify=y, random_state=42)

    preprocessor = ColumnTransformer([
        ("num", StandardScaler(), NUMERIC_COLS),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL_COLS),
    ])

    rf = RandomForestClassifier(n_estimators=200, max_depth=10, min_samples_leaf=4, class_weight="balanced", random_state=42, n_jobs=-1)
    hgb = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_depth=6, random_state=42)

    models = {
        "Бейзлайн (Most Frequent)": DummyClassifier(strategy="most_frequent"),
        "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42),
        "Random Forest": rf,
        "Gradient Boosting (HistGB)": hgb,
        "Ансамбль RF + HistGB": VotingClassifier(estimators=[("rf", rf), ("hgb", hgb)], voting="soft"),
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    results = []
    fitted = {}

    for name, clf in models.items():
        pipe = Pipeline([("prep", preprocessor), ("clf", clf)])
        cv_auc = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="roc_auc", n_jobs=-1).mean()
        pipe.fit(X_train, y_train)
        fitted[name] = pipe
        y_pred = pipe.predict(X_test)
        y_prob = pipe.predict_proba(X_test)[:, 1]
        results.append({
            "Модель": name,
            "CV ROC-AUC": round(float(cv_auc), 4),
            "Test ROC-AUC": round(float(roc_auc_score(y_test, y_prob)), 4),
            "F1-Score": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
            "Precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
            "Recall": round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
            "Accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        })

    best_name = max(results, key=lambda r: r["Test ROC-AUC"])["Модель"]
    best_model = fitted[best_name]
    joblib.dump(best_model, "models/flight_delay_model.joblib")

    perm = permutation_importance(best_model, X_test, y_test, n_repeats=5, random_state=42, scoring="roc_auc", n_jobs=-1)
    feat_imp = sorted(
        [{"feature": col, "importance": round(float(val), 4)} for col, val in zip(X.columns, perm.importances_mean)],
        key=lambda x: x["importance"],
        reverse=True,
    )

    summary = {
        "total_flights": int(len(df)),
        "base_delay_rate_pct": round(float(y.mean() * 100), 2),
        "best_model": best_name,
        "best_test_auc": max(r["Test ROC-AUC"] for r in results),
        "model_comparison": results,
        "feature_importance": feat_imp,
        "by_carrier": (df.groupby("carrier")["delayed"].mean() * 100).round(2).sort_values(ascending=False).to_dict(),
        "by_time_blk": (df.groupby("dep_time_blk")["delayed"].mean() * 100).round(2).sort_index().to_dict(),
        "by_day": (df.groupby("day_of_week")["delayed"].mean() * 100).round(2).sort_index().to_dict(),
        "top_origins": sorted(list(top_origins)),
        "top_dests": sorted(list(top_dests)),
        "carriers": sorted(df["carrier"].unique().tolist()),
        "time_blocks": sorted(df["dep_time_blk"].unique().tolist()),
    }

    with open("models/stats_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(f"Готово! Найкраща модель: {best_name} (Test ROC-AUC = {summary['best_test_auc']})")

if __name__ == "__main__":
    main()