"""End-to-end training, evaluation and reporting for the UCI Online Shoppers dataset."""
from pathlib import Path
import json
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV, cross_validate
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, average_precision_score, confusion_matrix,
                             classification_report, ConfusionMatrixDisplay, RocCurveDisplay,
                             PrecisionRecallDisplay)

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "raw"
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"
FIG_DIR = REPORT_DIR / "figures"
for folder in (DATA_DIR, MODEL_DIR, REPORT_DIR, FIG_DIR):
    folder.mkdir(parents=True, exist_ok=True)
DATA_PATH = DATA_DIR / "online_shoppers_intention.csv"

def load_data():
    if not DATA_PATH.exists():
        try:
            from ucimlrepo import fetch_ucirepo
            ds = fetch_ucirepo(id=468)
            X = ds.data.features.copy()
            y = ds.data.targets.copy()
            df = X.copy()
            df["Revenue"] = y.iloc[:, 0].values
            df.to_csv(DATA_PATH, index=False)
        except Exception as exc:
            raise RuntimeError(
                "Dataset not found and automatic UCI download failed. "
                "Download online_shoppers_intention.csv from "
                "https://archive.ics.uci.edu/dataset/468/online and place it in data/raw/."
            ) from exc
    df = pd.read_csv(DATA_PATH)
    if "Revenue" not in df.columns:
        raise ValueError("Expected target column 'Revenue' was not found.")
    return df

def make_pipeline(model):
    df = load_data()
    X = df.drop(columns="Revenue")
    numeric = X.select_dtypes(include=["number"]).columns.tolist()
    categorical = [c for c in X.columns if c not in numeric]
    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])
    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ])
    prep = ColumnTransformer([
        ("num", numeric_pipe, numeric),
        ("cat", categorical_pipe, categorical)
    ])
    return Pipeline([("preprocess", prep), ("model", model)])

def main():
    sns.set_theme(style="whitegrid")
    df = load_data()
    df["Revenue"] = df["Revenue"].astype(str).str.strip().str.lower().map(
        {"true": 1, "false": 0, "1": 1, "0": 0}
    )
    if df["Revenue"].isna().any():
        raise ValueError("Revenue contains values other than True/False.")
    X, y = df.drop(columns="Revenue"), df["Revenue"].astype(int)
    numeric = X.select_dtypes(include=["number"]).columns.tolist()
    categorical = [c for c in X.columns if c not in numeric]

    # Data audit
    audit = {
        "rows": int(len(df)), "columns_including_target": int(df.shape[1]),
        "duplicate_rows": int(df.duplicated().sum()),
        "missing_values_total": int(df.isna().sum().sum()),
        "positive_count": int(y.sum()), "negative_count": int((y == 0).sum()),
        "positive_rate": float(y.mean()),
        "numeric_features": numeric, "categorical_features": categorical,
        "target": "Revenue"
    }
    (REPORT_DIR / "data_audit.json").write_text(json.dumps(audit, indent=2))

    # EDA figures
    plt.figure(figsize=(6,4))
    y.value_counts().sort_index().rename(index={0:"No purchase",1:"Purchase"}).plot(kind="bar")
    plt.title("Purchase outcome distribution"); plt.ylabel("Sessions"); plt.xticks(rotation=0)
    plt.tight_layout(); plt.savefig(FIG_DIR/"target_distribution.png", dpi=160); plt.close()

    plt.figure(figsize=(8,4))
    df.assign(RevenueLabel=y.map({0:"No purchase",1:"Purchase"})).groupby(
        "RevenueLabel", observed=False
    )["ProductRelated"].mean().reindex(["No purchase","Purchase"]).plot(kind="bar")
    plt.title("Average product-related pages by outcome"); plt.ylabel("Average pages")
    plt.xticks(rotation=0); plt.tight_layout()
    plt.savefig(FIG_DIR/"product_pages_by_outcome.png", dpi=160); plt.close()

    if "Month" in df.columns:
        month_rate = df.assign(Revenue=y).groupby("Month", observed=False)["Revenue"].mean()
        month_order = ["Feb","Mar","May","June","Jul","Aug","Sep","Oct","Nov","Dec"]
        month_rate = month_rate.reindex([m for m in month_order if m in month_rate.index])
        plt.figure(figsize=(8,4)); month_rate.plot(kind="bar")
        plt.title("Purchase rate by month"); plt.ylabel("Purchase rate")
        plt.xticks(rotation=35); plt.tight_layout()
        plt.savefig(FIG_DIR/"purchase_rate_by_month.png", dpi=160); plt.close()

    # Split before fitting any preprocessing: stratification preserves rare purchase class.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    numeric_train = X_train.select_dtypes(include=["number"]).columns.tolist()
    categorical_train = [c for c in X_train.columns if c not in numeric_train]
    preprocess = ColumnTransformer([
        ("num", Pipeline([("imputer", SimpleImputer(strategy="median")),
                          ("scaler", StandardScaler())]), numeric_train),
        ("cat", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                          ("onehot", OneHotEncoder(handle_unknown="ignore"))]), categorical_train)
    ])

    # Majority-class baseline and three different classical ML algorithms.
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    candidates = {
        "Logistic Regression": (
            LogisticRegression(max_iter=2000, class_weight="balanced"),
            {"model__C":[0.1, 1.0, 10.0]}
        ),
        "Decision Tree": (
            DecisionTreeClassifier(class_weight="balanced", random_state=42),
            {"model__max_depth":[4, 8, None], "model__min_samples_leaf":[2, 5]}
        ),
        "Random Forest": (
            RandomForestClassifier(class_weight="balanced", random_state=42, n_jobs=-1),
            {"model__n_estimators":[150], "model__max_depth":[None, 12],
             "model__min_samples_leaf":[2, 5], "model__max_features":["sqrt"]}
        )
    }
    rows = []
    fitted = {}
    baseline = DummyClassifier(strategy="most_frequent")
    baseline.fit(X_train, y_train)
    pred = baseline.predict(X_test)
    rows.append({"model":"Majority baseline", "cv_roc_auc":None,
                 "test_accuracy":accuracy_score(y_test,pred),
                 "test_precision":precision_score(y_test,pred,zero_division=0),
                 "test_recall":recall_score(y_test,pred,zero_division=0),
                 "test_f1":f1_score(y_test,pred,zero_division=0),
                 "test_roc_auc":None, "test_average_precision":average_precision_score(y_test, pred)})

    for name, (estimator, grid) in candidates.items():
        pipe = Pipeline([("preprocess", preprocess), ("model", estimator)])
        search = GridSearchCV(pipe, grid, scoring="roc_auc", cv=cv, n_jobs=-1, refit=True)
        search.fit(X_train, y_train)
        best = search.best_estimator_
        proba = best.predict_proba(X_test)[:,1]
        pred = (proba >= 0.5).astype(int)
        cv_scores = cross_validate(best, X_train, y_train, cv=cv,
                                   scoring={"roc_auc":"roc_auc","f1":"f1"},
                                   n_jobs=-1, return_train_score=False)
        rows.append({
            "model":name, "cv_roc_auc":float(np.mean(cv_scores["test_roc_auc"])),
            "cv_f1":float(np.mean(cv_scores["test_f1"])),
            "test_accuracy":float(accuracy_score(y_test,pred)),
            "test_precision":float(precision_score(y_test,pred,zero_division=0)),
            "test_recall":float(recall_score(y_test,pred,zero_division=0)),
            "test_f1":float(f1_score(y_test,pred,zero_division=0)),
            "test_roc_auc":float(roc_auc_score(y_test,proba)),
            "test_average_precision":float(average_precision_score(y_test,proba)),
            "best_params":search.best_params_
        })
        fitted[name] = (best, proba, pred)

    results = pd.DataFrame(rows)
    results.to_csv(REPORT_DIR/"model_comparison.csv", index=False)
    valid = results.dropna(subset=["test_roc_auc"])
    winner = valid.sort_values("test_roc_auc", ascending=False).iloc[0]["model"]
    best_model, best_proba, best_pred = fitted[winner]
    joblib.dump(best_model, MODEL_DIR/"purchase_intent_pipeline.joblib")

    # Evaluation plots and detailed report on untouched test set.
    ConfusionMatrixDisplay.from_predictions(y_test, best_pred, display_labels=["No purchase","Purchase"], cmap="Blues")
    plt.title(f"Confusion matrix — {winner}"); plt.tight_layout()
    plt.savefig(FIG_DIR/"confusion_matrix.png", dpi=160); plt.close()
    fig, ax = plt.subplots(figsize=(6,5))
    for name, (model, proba, _) in fitted.items():
        RocCurveDisplay.from_predictions(y_test, proba, name=name, ax=ax)
    ax.plot([0,1],[0,1],"--",color="grey"); ax.set_title("ROC curves — held-out test set")
    fig.tight_layout(); fig.savefig(FIG_DIR/"roc_curves.png", dpi=160); plt.close(fig)

    metrics = {
        "selected_model":winner, "test_size":int(len(y_test)),
        "test_positive_count":int(y_test.sum()), "test_negative_count":int((y_test==0).sum()),
        "test_accuracy":float(accuracy_score(y_test,best_pred)),
        "test_precision":float(precision_score(y_test,best_pred,zero_division=0)),
        "test_recall":float(recall_score(y_test,best_pred,zero_division=0)),
        "test_f1":float(f1_score(y_test,best_pred,zero_division=0)),
        "test_roc_auc":float(roc_auc_score(y_test,best_proba)),
        "test_average_precision":float(average_precision_score(y_test,best_proba)),
        "confusion_matrix":confusion_matrix(y_test,best_pred).tolist(),
        "classification_report":classification_report(y_test,best_pred,
            target_names=["No purchase","Purchase"], output_dict=True, zero_division=0),
        "limitations":[
            "The dataset represents one e-commerce website and may not generalize to other businesses.",
            "The model predicts a session outcome from session-level features; it is not a causal model.",
            "PageValues may encode information closely associated with completed transactions and can inflate apparent predictive performance in a real-time setting. Validate feature availability before deployment.",
            "A 0.5 threshold is a default decision rule; businesses should tune it using campaign costs and capacity."
        ]
    }
    (REPORT_DIR/"metrics.json").write_text(json.dumps(metrics, indent=2))
    print("Training complete. Selected:", winner)
    print(results.to_string(index=False))
    print(json.dumps(metrics, indent=2))

if __name__ == "__main__":
    main()
