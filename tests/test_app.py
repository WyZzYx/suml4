# tests/test_app.py
#
# Basic check for the prediction function from Delivery 2.
# Our predict() returns a species NAME (it converts the model's 0/1/2 into
# "setosa"/"versicolor"/"virginica"), so the test checks for valid names.
#
# Run from the project root with:
#   python -m pytest

from app.predict import predict

VALID_SPECIES = {"setosa", "versicolor", "virginica"}


def test_prediction_returns_valid_class():
    # Four valid Iris measurements in training order:
    # sepal length, sepal width, petal length, petal width (cm)
    features = [5.1, 3.5, 1.4, 0.2]

    result = predict(features)

    assert result in VALID_SPECIES
