# app/app.py
#
# Responsibility: everything the USER interacts with.
#
# Task 2 - Step 2 requirements for this file:
#   1. Explain what the app predicts.
#   2. Provide numeric inputs for sepal length, sepal width, petal length,
#      and petal width, in centimeters.
#   3. Provide a Predict button.
#   4. Call predict(features) when the button is clicked.
#   5. Display the predicted species clearly.
#
# Run from the project root with:
#   streamlit run app/app.py

import sys

import streamlit as st
from streamlit import runtime

# If this file was started as a plain script ("python app/app.py", or the Run
# button in an IDE), restart it through Streamlit so the web app actually opens.
if __name__ == "__main__" and not runtime.exists():
    from streamlit.web import cli as stcli

    sys.argv = ["streamlit", "run", __file__, *sys.argv[1:]]
    sys.exit(stcli.main())

# When Streamlit runs "app/app.py", the app/ folder is on the import path,
# so we can import our prediction helper directly.
from predict import predict


# ===== Requirement 1: Explain what the app predicts =====
st.title("Iris Species Predictor")
st.write(
    "Enter the four measurements of an iris flower (in centimeters) and "
    "click **Predict** to see which species the trained model predicts: "
    "*setosa*, *versicolor*, or *virginica*."
)


# ===== Requirement 2: Numeric inputs for the four measurements (in cm) =====
# One numeric input per feature. The order of the widgets on the page does not
# matter; what matters is the order we assemble them in for the model (below).
sepal_length = st.number_input("Sepal length (cm)", min_value=0.0, value=5.1, step=0.1)
sepal_width = st.number_input("Sepal width (cm)", min_value=0.0, value=3.5, step=0.1)
petal_length = st.number_input("Petal length (cm)", min_value=0.0, value=1.4, step=0.1)
petal_width = st.number_input("Petal width (cm)", min_value=0.0, value=0.2, step=0.1)


# ===== Requirement 3: Provide a Predict button =====
# The indented block runs only when the button is clicked. Streamlit reruns the
# whole script on each interaction, so the input values are always the current ones.
if st.button("Predict"):

    # ===== Requirement 4: Call predict(features) when the button is clicked =====
    # Assemble the four values in the SAME order used during training:
    # sepal length, sepal width, petal length, petal width.
    features = [sepal_length, sepal_width, petal_length, petal_width]
    species = predict(features)

    # ===== Requirement 5: Display the predicted species clearly =====
    st.success(f"Predicted species: **{species}**")
    st.caption(f"Input features (training order): {features}")
