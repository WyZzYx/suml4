# app/predict.py
#
# Responsibility: everything about the MODEL (no user interface here).
#
# Task 2 - Step 1 requirements for this file:
#   1. Locate and load model.joblib.
#   2. Define predict(features).
#   3. Accept four numeric features in the same order used during training.
#   4. Return the model's predicted Iris species.

from pathlib import Path

import joblib
from sklearn.datasets import load_iris


# ===== Requirement 1: Locate and load model.joblib =====

# -- Locate -- (done here, done how:)
# model.joblib sits in the project root, which is the PARENT of this app/ folder.
# We build the path relative to THIS file (__file__), not the current working
# directory, so the model is found no matter which folder the app is launched from.
MODEL_PATH = Path(__file__).resolve().parent.parent / "model.joblib"

# -- Load -- (done here, done how:)
# joblib.load reads the trained classifier back from disk. It keeps the fitted
# state saved in Delivery 1, so we can call predict() without calling fit() again.
# We load it once, when the module is imported.
model = joblib.load(MODEL_PATH)

# Helper for Requirement 4: the model returns a number (0/1/2). We use the Iris
# dataset's own class names to turn that number into a species name, instead of
# assuming what each number means.
CLASS_NAMES = load_iris().target_names  # ['setosa', 'versicolor', 'virginica']


# ===== Requirement 2: Define predict(features) =====
def predict(features):
    """Predict the Iris species for one flower.

    Parameters
    ----------
    features : sequence of 4 numbers
        [sepal_length, sepal_width, petal_length, petal_width] in centimeters.

    Returns
    -------
    str
        The predicted species name, e.g. "setosa".
    """

    # ===== Requirement 3: Accept four numeric features in training order =====
    # `features` is expected as [sepal_length, sepal_width, petal_length, petal_width]
    # - the SAME order the model saw during training. predict() expects a COLLECTION
    # of samples, so we wrap this one flower in an extra pair of brackets:
    #   outer brackets -> a collection containing one flower
    #   inner brackets -> the four measurements of that flower
    one_sample = [features]

    # ===== Requirement 4: Return the model's predicted Iris species =====
    predicted_label = model.predict(one_sample)[0]  # e.g. 0, 1 or 2
    return CLASS_NAMES[predicted_label]             # e.g. "setosa"


# Quick manual check: `python app/predict.py` from the project root.
if __name__ == "__main__":
    example = [5.1, 3.5, 1.4, 0.2]
    print("Features :", example)
    print("Predicted:", predict(example))
