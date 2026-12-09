from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


NUMERIC_FEATURES = [
    "time_in_hospital",
    "num_lab_procedures",
    "num_procedures",
    "num_medications",
    "number_outpatient",
    "number_emergency",
    "number_inpatient",
    "number_diagnoses",
]
CATEGORICAL_FEATURES = [
    "race", "gender", "age", "max_glu_serum", "A1Cresult", "insulin", "change", "diabetesMed"
]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def load_data(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, na_values="?", low_memory=False)
    required = {"patient_nbr", "readmitted", *FEATURES}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    df = df[df["readmitted"].isin(["<30", ">30", "NO"])].copy()
    df["target_readmit_30d"] = (df["readmitted"] == "<30").astype(int)
    return df


def build_preprocessor() -> ColumnTransformer:
    numeric = Pipeline(
        [("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]
    )
    categorical = Pipeline(
        [
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        [
            ("numeric", numeric, NUMERIC_FEATURES),
            ("categorical", categorical, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )


def candidate_models() -> dict[str, object]:
    return {
        "logistic_regression": LogisticRegression(
            class_weight="balanced", max_iter=1000, solver="liblinear", random_state=42
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=250,
            class_weight="balanced_subsample",
            min_samples_leaf=3,
            n_jobs=-1,
            random_state=42,
        ),
        "hist_gradient_boosting": HistGradientBoostingClassifier(
            max_iter=200,
            learning_rate=0.08,
            max_leaf_nodes=15,
            l2_regularization=1.0,
            random_state=42,
        ),
    }


def score_model(pipe: Pipeline, X: pd.DataFrame, y: pd.Series) -> dict[str, float]:
    probability = pipe.predict_proba(X)[:, 1]
    precision, recall, thresholds = precision_recall_curve(y, probability)
    f1 = 2 * precision[:-1] * recall[:-1] / (precision[:-1] + recall[:-1] + 1e-12)
    best_idx = int(f1.argmax())
    return {
        "roc_auc": float(roc_auc_score(y, probability)),
        "average_precision": float(average_precision_score(y, probability)),
        "threshold_max_f1": float(thresholds[best_idx]),
        "f1_at_threshold_max_f1": float(f1[best_idx]),
        "recall_at_threshold_max_f1": float(recall[best_idx]),
        "precision_at_threshold_max_f1": float(precision[best_idx]),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate a patient-grouped readmission baseline.")
    parser.add_argument("--data", type=Path, required=True, help="Path to diabetic_data.csv")
    parser.add_argument("--out", type=Path, required=True, help="Folder for model outputs")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    df = load_data(args.data)
    X = df[FEATURES]
    y = df["target_readmit_30d"]
    groups = df["patient_nbr"]

    # Reserve test patients first. Use only train/validation scores to choose a model.
    trainval_idx, test_idx = next(
        GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=2026).split(X, y, groups)
    )
    train_rel_idx, validation_rel_idx = next(
        GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=43).split(
            X.iloc[trainval_idx], y.iloc[trainval_idx], groups.iloc[trainval_idx]
        )
    )
    train_idx = trainval_idx[train_rel_idx]
    validation_idx = trainval_idx[validation_rel_idx]

    train_groups = set(groups.iloc[train_idx])
    validation_groups = set(groups.iloc[validation_idx])
    test_groups = set(groups.iloc[test_idx])
    assert train_groups.isdisjoint(validation_groups)
    assert train_groups.isdisjoint(test_groups)
    assert validation_groups.isdisjoint(test_groups)

    validation_scores: list[dict[str, object]] = []
    models = candidate_models()
    for name, estimator in models.items():
        pipe = Pipeline([("preprocess", build_preprocessor()), ("model", estimator)])
        pipe.fit(X.iloc[train_idx], y.iloc[train_idx])
        val_probability = pipe.predict_proba(X.iloc[validation_idx])[:, 1]
        metrics = score_model(pipe, X.iloc[validation_idx], y.iloc[validation_idx])
        validation_scores.append({"model": name, **metrics, "_validation_probability": val_probability})

    comparison = pd.DataFrame([
        {key: value for key, value in record.items() if key != "_validation_probability"}
        for record in validation_scores
    ]).sort_values("average_precision", ascending=False)
    comparison.to_csv(args.out / "validation_model_comparison.csv", index=False)
    selected_name = str(comparison.iloc[0]["model"])
    selected_validation = next(record for record in validation_scores if record["model"] == selected_name)
    decision_threshold = float(selected_validation["threshold_max_f1"])

    # Refit the validation-selected model on all development patients, then evaluate test once.
    development_idx = pd.Index(train_idx).append(pd.Index(validation_idx)).to_numpy()
    final_pipe = Pipeline(
        [("preprocess", build_preprocessor()), ("model", candidate_models()[selected_name])]
    )
    final_pipe.fit(X.iloc[development_idx], y.iloc[development_idx])
    X_test, y_test = X.iloc[test_idx], y.iloc[test_idx]
    probabilities = final_pipe.predict_proba(X_test)[:, 1]
    predictions_at_0_5 = (probabilities >= 0.5).astype(int)
    predictions = (probabilities >= decision_threshold).astype(int)

    metrics = {
        "dataset": str(args.data),
        "n_rows": int(len(df)),
        "n_patients": int(groups.nunique()),
        "n_features": len(FEATURES),
        "train_rows": int(len(train_idx)),
        "validation_rows": int(len(validation_idx)),
        "test_rows": int(len(test_idx)),
        "train_patients": int(len(train_groups)),
        "validation_patients": int(len(validation_groups)),
        "test_patients": int(len(test_groups)),
        "patient_group_overlap": False,
        "positive_rate_all": float(y.mean()),
        "positive_rate_test": float(y_test.mean()),
        "average_precision_no_skill_baseline": float(y_test.mean()),
        "selected_model_by_validation_average_precision": selected_name,
        "roc_auc_test": float(roc_auc_score(y_test, probabilities)),
        "average_precision_test": float(average_precision_score(y_test, probabilities)),
        "threshold_selected_on_validation_max_f1": decision_threshold,
        "recall_test_at_selected_threshold": float(recall_score(y_test, predictions)),
        "precision_test_at_selected_threshold": float(precision_score(y_test, predictions, zero_division=0)),
        "f1_test_at_selected_threshold": float(f1_score(y_test, predictions, zero_division=0)),
        "recall_test_at_0.5": float(recall_score(y_test, predictions_at_0_5)),
        "precision_test_at_0.5": float(precision_score(y_test, predictions_at_0_5, zero_division=0)),
        "f1_test_at_0.5": float(f1_score(y_test, predictions_at_0_5, zero_division=0)),
        "confusion_matrix_test_at_selected_threshold": confusion_matrix(y_test, predictions).tolist(),
        "confusion_matrix_test_at_0.5": confusion_matrix(y_test, predictions_at_0_5).tolist(),
        "features": FEATURES,
        "split": "patient-grouped train/validation/test; 60/20/20 approximate; seeds 2026/43",
        "model_selection": "highest validation average precision; threshold selected by validation F1; test set reserved for final evaluation",
        "target": "readmitted == '<30'",
    }
    (args.out / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    (args.out / "classification_report.txt").write_text(
        classification_report(
            y_test,
            predictions,
            target_names=["not_readmitted_30d", "readmitted_30d"],
            digits=4,
        ),
        encoding="utf-8",
    )
    joblib.dump(final_pipe, args.out / "selected_readmission_pipeline.joblib")
    pd.DataFrame(
        {
            "y_true": y_test.to_numpy(),
            "probability_readmit_30d": probabilities,
            "prediction_at_validation_f1_threshold": predictions,
            "prediction_at_0.5": predictions_at_0_5,
        }
    ).to_csv(args.out / "test_predictions.csv", index=False)

    plt.figure(figsize=(7, 4.5))
    plt.hist(
        probabilities[y_test.to_numpy() == 0], bins=30, density=True,
        alpha=0.65, label="No readmission within 30 days",
    )
    plt.hist(
        probabilities[y_test.to_numpy() == 1], bins=30, density=True,
        alpha=0.65, label="Readmitted within 30 days",
    )
    plt.xlabel("Predicted probability of readmission within 30 days")
    plt.ylabel("Density within each outcome group")
    plt.title(f"Selected model: {selected_name}")
    plt.legend()
    plt.tight_layout()
    plt.savefig(args.out / "test_probability_distribution.png", dpi=160)
    plt.close()

    print("Validation model comparison:")
    print(comparison.to_string(index=False))
    print(f"\nValidation-selected decision threshold (max F1): {decision_threshold:.4f}")
    print("\nFinal test metrics:")
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
