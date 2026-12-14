# Task 3 - Experiment Tracking and Model Versioning with MLflow
#
# Workflow: load data -> split -> train 4 models (one MLflow run each) -> compare
#           -> pick the winner -> register it -> save it for the app -> sanity check

import json
import os
import tempfile

import joblib
import matplotlib
matplotlib.use("Agg")                                     # draw plots without opening a window
import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
from sklearn.datasets import load_iris                    # built-in Iris dataset
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, classification_report,
                             f1_score, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split      # splits data into train and validation sets
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

PROJECT_VERSION = "v1.0.0"
EXPERIMENT_NAME = "iris-model-zoo"
REGISTERED_MODEL_NAME = "IrisModel"

# ---------- Step 1: Connect to the MLflow tracking server ----------
# The server is started separately (mlflow server ... --port 5000).
# All runs go into one experiment so we can compare them in the MLflow UI.
mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000"))
mlflow.set_experiment(EXPERIMENT_NAME)


# ---------- Step 2: Load the data and make ONE split ----------
iris = load_iris()
X = iris.data
y = iris.target  # integers 0/1/2 - app/predict.py maps them to species names

# 80% train / 20% validation. random_state=42 makes the split the same on every run,
# stratify=y keeps the same share of each species in both parts.
# All models are trained on the train part only and compared on the SAME validation part,
# so every metric logged to MLflow is a VALIDATION metric.
X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)
print(f"Train samples: {len(X_train)}, validation samples: {len(X_val)}")
print("All logged comparison metrics are calculated on the VALIDATION split.")
print()


# ---------- Step 3: Define the models ----------
# Each model's hyperparameters live in ONE dict. The same dict builds the classifier
# and is logged to MLflow, so the logged params are exactly what was used.
# Logistic Regression, SVM and KNN are sensitive to feature scale, so they get a
# StandardScaler inside a Pipeline (the scaling is then saved together with the model).
# Random Forest does not need scaling.
rf_params = {"n_estimators": 100, "max_depth": 5, "random_state": 42}
lr_params = {"C": 1.0, "max_iter": 200}
svm_params = {"C": 1.0, "kernel": "rbf", "gamma": "scale", "probability": True, "random_state": 42}
knn_params = {"n_neighbors": 5, "weights": "uniform"}


def scaled(clf):
    return Pipeline([("scaler", StandardScaler()), ("clf", clf)])


models = [
    ("Random Forest", RandomForestClassifier(**rf_params), rf_params, "none"),
    ("Logistic Regression", scaled(LogisticRegression(**lr_params)), lr_params, "StandardScaler"),
    ("SVM", scaled(SVC(**svm_params)), svm_params, "StandardScaler"),   # probability=True -> ROC-AUC works
    ("KNN", scaled(KNeighborsClassifier(**knn_params)), knn_params, "StandardScaler"),
]


# ---------- Step 4: Train and track each model in its own run ----------
results = []  # one entry per model: name, fitted model, metrics, run_id, model_uri

for name, model, params, scaling in models:
    with mlflow.start_run(run_name=name) as run:
        model.fit(X_train, y_train)
        y_pred = model.predict(X_val)

        metrics = {
            "accuracy": accuracy_score(y_val, y_pred),
            "f1_macro": f1_score(y_val, y_pred, average="macro"),
            "precision_macro": precision_score(y_val, y_pred, average="macro"),
            "recall_macro": recall_score(y_val, y_pred, average="macro"),
        }
        mlflow.set_tags({"version": PROJECT_VERSION, "model_name": name, "eval_split": "validation"})
        if hasattr(model, "predict_proba"):
            metrics["roc_auc_ovr_macro"] = roc_auc_score(
                y_val, model.predict_proba(X_val), multi_class="ovr", average="macro"
            )
        else:
            mlflow.set_tag("roc_auc", "not calculated")  # never log a fake 0
        mlflow.log_params({**params, "scaling": scaling})
        mlflow.log_metrics(metrics)

        # A separate temp folder per run, so runs can never overwrite each other's files.
        with tempfile.TemporaryDirectory() as tmp:
            ConfusionMatrixDisplay.from_predictions(y_val, y_pred, display_labels=iris.target_names)
            plt.title(f"{name} - validation")
            plt.savefig(os.path.join(tmp, "confusion_matrix.png"))
            plt.close()

            with open(os.path.join(tmp, "classification_report.txt"), "w") as f:
                f.write(classification_report(y_val, y_pred, target_names=iris.target_names))

            joblib.dump(model, os.path.join(tmp, "model.joblib"))
            mlflow.log_artifacts(tmp)  # uploads all three files to the run

        # The MLflow model format is what the Model Registry needs. cloudpickle is used because
        # the default (skops) refuses tree models like Random Forest; we trust our own model.
        model_info = mlflow.sklearn.log_model(
            model, name="model", input_example=X_train[:5], serialization_format="cloudpickle"
        )

        results.append({"name": name, "model": model, "metrics": metrics,
                        "run_id": run.info.run_id, "model_uri": model_info.model_uri})


# ---------- Step 5: Compare the models ----------
print(f"{'Model':<22}{'accuracy':>10}{'f1_macro':>10}{'precision':>11}{'recall':>9}{'roc_auc':>9}")
for r in results:
    m = r["metrics"]
    print(f"{r['name']:<22}{m['accuracy']:>10.4f}{m['f1_macro']:>10.4f}"
          f"{m['precision_macro']:>11.4f}{m['recall_macro']:>9.4f}{m.get('roc_auc_ovr_macro', float('nan')):>9.4f}")
print("(validation split)")
print()


# ---------- Step 6: Pick the winner automatically ----------
# Winner = highest f1_macro on the validation split.
# On Iris several models can tie; max() returns the FIRST best one in list order.
winner = max(results, key=lambda r: r["metrics"]["f1_macro"])
best_f1 = winner["metrics"]["f1_macro"]
tied = [r["name"] for r in results if r["metrics"]["f1_macro"] == best_f1]
if len(tied) > 1:
    print(f"Tie on f1_macro={best_f1:.4f}: {', '.join(tied)} -> the first one in list order wins.")
print()


# ---------- Step 7: Register ONLY the winner in the Model Registry ----------
# Every call creates a new version (1, 2, 3, ...) of the registered model "IrisModel".
registered = mlflow.register_model(winner["model_uri"], REGISTERED_MODEL_NAME)
registry_version = int(registered.version)
print(f"Registered {REGISTERED_MODEL_NAME} version {registry_version} (run {winner['run_id']})")
print()


# ---------- Step 8: Save the winner for the app ----------
# The model file and the metadata describe the SAME winning run.
joblib.dump(winner["model"], "app/model.joblib")

metadata = {
    "best_model": winner["name"],
    "metrics": {k: round(v, 4) for k, v in winner["metrics"].items()},
    "mlflow_run_id": winner["run_id"],
    "version": PROJECT_VERSION,
    "registered_model": REGISTERED_MODEL_NAME,
    "registry_version": registry_version,
    "experiment": EXPERIMENT_NAME,
    "eval_split": "validation",
}
with open("app/model_meta.json", "w") as f:
    json.dump(metadata, f, indent=2)
print("Saved app/model.joblib and app/model_meta.json")
print()


# ---------- Step 9: Sanity check - load the saved model and reuse it ----------
loaded = joblib.load("app/model.joblib")
sample_pred = loaded.predict([[5.1, 3.5, 1.4, 0.2]])[0]
assert sample_pred in (0, 1, 2), f"unexpected class {sample_pred}"
assert (loaded.predict(X_val) == winner["model"].predict(X_val)).all(), "reloaded model differs"
print("Sanity check passed. Sample [5.1, 3.5, 1.4, 0.2] ->", iris.target_names[sample_pred])
print()

print("Winner:", winner["name"])
print("F1-macro (validation):", round(best_f1, 4))
