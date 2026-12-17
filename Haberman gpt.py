import argparse
import json
import urllib.request
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, mutual_info_classif
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, balanced_accuracy_score, classification_report, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score, ConfusionMatrixDisplay
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier

HABERMAN_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/haberman/haberman.data"
COLUMN_NAMES = ["age", "year_of_operation", "positive_auxillary_nodes", "survival_status"]

def acquire_haberman(destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    if not destination.exists():
        urllib.request.urlretrieve(HABERMAN_URL, destination)
    frame = pd.read_csv(destination, header=None, names=COLUMN_NAMES)
    frame["survival_status"] = frame["survival_status"].map({1: 1, 2: 0})
    return frame

def prepare_haberman(frame):
    prepared = frame.copy()
    prepared = prepared.replace([np.inf, -np.inf], np.nan)
    prepared = prepared.drop_duplicates().reset_index(drop=True)
    target = prepared.pop("survival_status").astype(int)
    features = prepared.apply(pd.to_numeric, errors="coerce")
    return features, target

def make_search(model_name, seed):
    if model_name == "Random Forest":
        estimator = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("classifier", RandomForestClassifier(random_state=seed, class_weight="balanced"))
        ])
        parameters = {
            "classifier__n_estimators": [150, 250, 400],
            "classifier__max_depth": [None, 3, 5, 8],
            "classifier__min_samples_split": [2, 4, 8],
            "classifier__min_samples_leaf": [1, 2, 4],
            "classifier__max_features": ["sqrt", 0.8]
        }
    else:
        estimator = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("classifier", XGBClassifier(
                objective="binary:logistic", eval_metric="logloss",
                random_state=seed, n_jobs=1, tree_method="hist"
            ))
        ])
        parameters = {
            "classifier__n_estimators": [100, 180, 260],
            "classifier__max_depth": [2, 3, 4],
            "classifier__learning_rate": [0.02, 0.05, 0.1],
            "classifier__subsample": [0.75, 0.9, 1.0],
            "classifier__colsample_bytree": [0.75, 0.9, 1.0],
            "classifier__reg_lambda": [1, 3, 6]
        }
    return RandomizedSearchCV(
        estimator, parameters, n_iter=10, scoring="roc_auc",
        cv=StratifiedKFold(n_splits=4, shuffle=True, random_state=seed),
        random_state=seed, n_jobs=-1, refit=True
    )

def score_configuration(model, x_train, x_test, y_train, y_test, label, split_name, folder):
    model.fit(x_train, y_train)
    probabilities = model.predict_proba(x_test)[:, 1]
    predictions = (probabilities >= 0.5).astype(int)
    result = {
        "model": label,
        "split": split_name,
        "accuracy": accuracy_score(y_test, predictions),
        "balanced_accuracy": balanced_accuracy_score(y_test, predictions),
        "precision": precision_score(y_test, predictions, zero_division=0),
        "recall": recall_score(y_test, predictions, zero_division=0),
        "f1": f1_score(y_test, predictions, zero_division=0),
        "roc_auc": roc_auc_score(y_test, probabilities)
    }
    safe_name = label.lower().replace(" ", "_")
    display = ConfusionMatrixDisplay(confusion_matrix(y_test, predictions))
    display.plot()
    plt.title(f"{label} — {split_name}")
    plt.tight_layout()
    plt.savefig(folder / f"D_{safe_name}_{split_name}_confusion_matrix.png", dpi=160)
    plt.close()
    with open(folder / f"D_{safe_name}_{split_name}_classification_report.json", "w") as handle:
        json.dump(classification_report(y_test, predictions, output_dict=True, zero_division=0), handle, indent=2)
    return result

def run_experiment(input_path, output_path, seed):
    output_path.mkdir(parents=True, exist_ok=True)
    raw = acquire_haberman(input_path)
    x, y = prepare_haberman(raw)
    raw.to_csv(output_path / "D_source_dataset.csv", index=False)
    pd.concat([x, y.rename("survival_status")], axis=1).to_csv(output_path / "D_prepared_dataset.csv", index=False)
    profile = {
        "dataset": "Haberman's Survival",
        "source": HABERMAN_URL,
        "records_downloaded": int(len(raw)),
        "records_after_duplicate_removal": int(len(x)),
        "features": list(x.columns),
        "class_counts": {str(k): int(v) for k, v in y.value_counts().sort_index().items()},
        "missing_values_by_feature": {k: int(v) for k, v in x.isna().sum().items()},
        "preparation": "Infinite values converted to missing; exact duplicate rows removed; numeric features retained."
    }
    with open(output_path / "D_dataset_profile.json", "w") as handle:
        json.dump(profile, handle, indent=2)
    x.describe().to_csv(output_path / "D_descriptive_statistics.csv")
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for axis, column in zip(axes, x.columns):
        axis.hist(x[column].dropna(), bins=15, edgecolor="black")
        axis.set_title(column.replace("_", " ").title())
        axis.set_ylabel("Frequency")
    plt.tight_layout()
    plt.savefig(output_path / "D_feature_distributions.png", dpi=160)
    plt.close()
    plt.figure(figsize=(6, 4))
    y.value_counts().sort_index().plot(kind="bar")
    plt.xticks([0, 1], ["Shorter survival", "Longer survival"], rotation=0)
    plt.ylabel("Records")
    plt.title("Haberman outcome distribution")
    plt.tight_layout()
    plt.savefig(output_path / "D_class_distribution.png", dpi=160)
    plt.close()
    results = []
    best_models = {}
    for split_name, test_size in [("70_30", 0.30), ("80_20", 0.20)]:
        x_train, x_test, y_train, y_test = train_test_split(
            x, y, test_size=test_size, stratify=y, random_state=seed
        )
        for model_name in ["Random Forest", "XGBoost"]:
            search = make_search(model_name, seed)
            search.fit(x_train, y_train)
            best_models[f"{split_name}_{model_name}"] = {
                "best_cv_roc_auc": float(search.best_score_),
                "best_parameters": search.best_params_
            }
            results.append(score_configuration(
                search.best_estimator_, x_train, x_test, y_train, y_test,
                model_name, split_name, output_path
            ))
    result_frame = pd.DataFrame(results)
    result_frame.to_csv(output_path / "D_model_comparison.csv", index=False)
    with open(output_path / "D_tuning_summary.json", "w") as handle:
        json.dump(best_models, handle, indent=2)
    metric_columns = ["roc_auc", "f1", "balanced_accuracy"]
    result_frame.set_index(["model", "split"])[metric_columns].plot(kind="bar", figsize=(10, 5))
    plt.ylabel("Score")
    plt.ylim(0, 1)
    plt.title("Model and split comparison")
    plt.xticks(rotation=25, ha="right")
    plt.tight_layout()
    plt.savefig(output_path / "D_model_comparison.png", dpi=160)
    plt.close()
    print(f"Completed. Results saved to: {output_path.resolve()}")
    print(result_frame.to_string(index=False))

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="haberman.data")
    parser.add_argument("--output", default="Learner_D_Haberman_Study")
    parser.add_argument("--seed", type=int, default=42)
    arguments = parser.parse_args()
    run_experiment(Path(arguments.input), Path(arguments.output), arguments.seed)

if __name__ == "__main__":
    main()
