"""Train a leakage-aware advisory model from cleaned training-database features."""
import json
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import dump
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import GridSearchCV, GroupKFold, GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sqlalchemy import create_engine, text

from .config import MODEL_PATH, TRAINING_DATABASE_URL

NUMERIC = ["level", "semester_1_avg", "semester_2_avg", "annual_avg", "registered_modules", "passed_modules",
           "failed_modules", "registered_credits", "earned_credits", "attendance", "core_modules_failed",
           "reassessment_modules", "previous_repeats", "pass_rate", "credit_completion_rate", "semester_change"]
CATEGORICAL = ["programme"]
FEATURES = NUMERIC + CATEGORICAL


def extract_training_data():
    engine = create_engine(TRAINING_DATABASE_URL)
    with engine.connect() as connection:
        return pd.read_sql(text("SELECT * FROM student_year_raw"), connection)


def clean_numeric(series, percent=False):
    values = series.astype("string").str.strip().str.replace(",", ".", regex=False)
    if percent:
        values = values.str.replace("%", "", regex=False)
    values = values.mask(values.str.upper().isin(["", "N/A", "NA", "UNKNOWN", "?", "-", "NULL", "NONE"]))
    return pd.to_numeric(values, errors="coerce")


def prepare(raw):
    frame = raw.copy()
    frame["student_id"] = frame.student_id.astype("string").str.strip().str.upper()
    frame["academic_year"] = frame.academic_year.astype("string").str.strip()
    frame["promotion_decision"] = frame.promotion_decision.astype("string").str.strip().str.upper()
    frame["programme"] = frame.programme.astype("string").str.strip().str.title()
    numeric_source = ["level", "semester_1_avg", "semester_2_avg", "annual_avg", "registered_modules", "passed_modules",
                      "failed_modules", "registered_credits", "earned_credits", "attendance", "core_modules_failed",
                      "reassessment_modules", "previous_repeats"]
    for column in numeric_source:
        frame[column] = clean_numeric(frame[column], percent=(column == "attendance"))
    for column in ["semester_1_avg", "semester_2_avg", "annual_avg"]:
        frame.loc[~frame[column].between(0, 100), column] = np.nan
    frame.loc[~frame.attendance.between(0, 100), "attendance"] = np.nan
    frame["pass_rate"] = frame.passed_modules.div(frame.registered_modules.where(frame.registered_modules > 0))
    frame["credit_completion_rate"] = frame.earned_credits.div(frame.registered_credits.where(frame.registered_credits > 0))
    frame["semester_change"] = frame.semester_2_avg - frame.semester_1_avg
    frame["semester_change"] = frame.semester_change.where(frame.semester_change.between(-100, 100))
    key_counts = frame.groupby(["student_id", "academic_year"], dropna=False).promotion_decision.transform("nunique")
    frame["quarantine_reason"] = ""
    frame.loc[frame.student_id.isna() | frame.student_id.eq(""), "quarantine_reason"] = "missing student identifier"
    frame.loc[key_counts > 1, "quarantine_reason"] = "conflicting target labels for student-year"
    frame.loc[frame.student_id.notna() & frame.duplicated(["student_id", "academic_year"], keep="first") & frame.quarantine_reason.eq(""), "quarantine_reason"] = "duplicate student-year; retained first raw row pending provenance review"
    contradiction = frame.registered_modules.notna() & frame.passed_modules.notna() & frame.failed_modules.notna() & (frame.registered_modules != frame.passed_modules + frame.failed_modules)
    frame.loc[contradiction & frame.quarantine_reason.eq(""), "quarantine_reason"] = "module totals contradict"
    return frame


def train():
    raw = extract_training_data()
    clean = prepare(raw)
    clean_dir = Path(__file__).resolve().parents[1] / "data"
    clean_dir.mkdir(exist_ok=True)
    clean.to_csv(clean_dir / "cleaned_training_records.csv", index=False)
    clean.loc[clean.quarantine_reason.ne("")].to_csv(clean_dir / "quarantine.csv", index=False)
    labels = {"PROMOTED", "REPEAT", "REVIEW"}
    eligible = clean.loc[clean.quarantine_reason.eq("") & clean.promotion_decision.isin(labels)].copy()
    eligible = eligible.dropna(subset=["student_id", "academic_year"])
    if eligible.promotion_decision.nunique() < 2 or len(eligible) < 30:
        raise ValueError("Insufficient clean labeled records for model fitting; inspect data quality and quarantine outputs")
    X, y, groups = eligible[FEATURES], eligible.promotion_decision, eligible.student_id
    splitter = GroupShuffleSplit(n_splits=1, test_size=.25, random_state=42)
    train_idx, test_idx = next(splitter.split(X, y, groups))
    x_train, x_test, y_train, y_test = X.iloc[train_idx], X.iloc[test_idx], y.iloc[train_idx], y.iloc[test_idx]
    groups_train = groups.iloc[train_idx]
    numeric = Pipeline([("imputer", SimpleImputer(strategy="median", add_indicator=True)), ("scale", StandardScaler())])
    categorical = Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False))])
    transform = ColumnTransformer([("numeric", numeric, NUMERIC), ("categorical", categorical, CATEGORICAL)])
    candidates = {
        "logistic_regression": (LogisticRegression(max_iter=2000, class_weight="balanced"), {"model__C": [.1, 1, 10]}),
        "random_forest": (RandomForestClassifier(class_weight="balanced", random_state=42), {"model__max_depth": [4, 8, None], "model__min_samples_leaf": [1, 3]}),
        "extra_trees": (ExtraTreesClassifier(class_weight="balanced", random_state=42), {"model__max_depth": [4, 8, None], "model__min_samples_leaf": [1, 3]}),
        "hist_gradient_boosting": (HistGradientBoostingClassifier(random_state=42), {"model__learning_rate": [.05, .1], "model__max_leaf_nodes": [7, 15]}),
    }
    results, searches = [], {}
    for name, (estimator, params) in candidates.items():
        pipeline = Pipeline([("features", transform), ("model", estimator)])
        folds = min(3, groups_train.nunique())
        if folds < 2:
            raise ValueError("At least two distinct students are required in the training split")
        search = GridSearchCV(pipeline, params, scoring="f1_macro", cv=GroupKFold(n_splits=folds), n_jobs=-1, refit=True)
        search.fit(x_train, y_train, groups=groups_train)
        searches[name] = search
        results.append({"model": name, "cv_macro_f1": float(search.best_score_), "best_params": search.best_params_})
    best_name = max(searches, key=lambda key: searches[key].best_score_)
    best = searches[best_name].best_estimator_
    predicted = best.predict(x_test)
    report = classification_report(y_test, predicted, output_dict=True, zero_division=0)
    metadata = {"version": "1.0.0", "algorithm": best_name, "features": FEATURES, "date": date.today().isoformat(),
                "metrics": {"accuracy": accuracy_score(y_test, predicted), "macro_f1": f1_score(y_test, predicted, average="macro"),
                            "balanced_accuracy": balanced_accuracy_score(y_test, predicted),
                            "confusion_matrix": confusion_matrix(y_test, predicted, labels=best.classes_).tolist(),
                            "classes": best.classes_.tolist(), "class_report": report}, "comparison": results}
    output = MODEL_PATH
    output.parent.mkdir(parents=True, exist_ok=True)
    best.model_version = metadata["version"]
    dump(best, output)
    (output.parent / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    (clean_dir / "quality_report.json").write_text(json.dumps({"raw_rows": len(raw), "eligible_rows": len(eligible),
        "quarantined_rows": int(clean.quarantine_reason.ne("").sum()), "missing_by_column": clean.isna().sum().to_dict(),
        "class_counts": eligible.promotion_decision.value_counts().to_dict()}, indent=2, default=int), encoding="utf-8")
    return metadata


if __name__ == "__main__":
    print(json.dumps(train(), indent=2))
