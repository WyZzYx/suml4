# Task 1 - Train, Evaluate, and Save Your First ML Model
#
# Workflow: load data -> split -> train -> predict -> evaluate -> save -> load and reuse

import joblib                                             # used to save/load the trained model to a file
from sklearn.datasets import load_iris                    # built-in Iris dataset
from sklearn.model_selection import train_test_split      # splits data into train and test sets
from sklearn.linear_model import LogisticRegression       # the classifier we will train
from sklearn.metrics import accuracy_score, confusion_matrix  # evaluation metrics


# ---------- Step 1: Load and explore the dataset ----------
iris = load_iris()

X = iris.data    # features: each row is one flower, each column is one measurement
y = iris.target  # target: the species of each flower (0 = setosa, 1 = versicolor, 2 = virginica)

print("Number of samples :", X.shape[0])
print("Number of features:", X.shape[1])
print("Feature names     :", list(iris.feature_names))
print("Class names       :", [str(name) for name in iris.target_names])
print()


# ---------- Step 2: Split into training (80%) and test (20%) sets ----------
# The model learns only from the training set.
# The test set stays unseen so we can check how the model works on new data.
# random_state=42 makes the split the same every time the script runs.
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42)

print("Training samples:", len(X_train))
print("Test samples    :", len(X_test))
print()


# ---------- Step 3: Choose and train a classifier ----------
# We use Logistic Regression. Before fit() the model knows nothing.
# fit() looks at X_train and y_train and learns the patterns (its internal parameters).
model = LogisticRegression(max_iter=200)
model.fit(X_train, y_train)
print("Model trained:", model)
print()


# ---------- Step 4: Make predictions ----------
# predict() takes new features and returns the predicted class for each row.
y_pred = model.predict(X_test)

print("Actual   :", y_test[:10])   # the correct answers
print("Predicted:", y_pred[:10])   # what the model guessed
print()


# ---------- Step 5: Evaluate the model ----------
# Accuracy = correct predictions / total predictions
accuracy = accuracy_score(y_test, y_pred)
print("Test Accuracy:", accuracy)

# Confusion matrix: rows = actual class, columns = predicted class.
# Numbers on the diagonal are correct predictions, everything else is a mistake.
cm = confusion_matrix(y_test, y_pred)
print("Confusion Matrix:")
print(cm)
print("Correct predictions  :", cm.trace())             # sum of the diagonal
print("Incorrect predictions:", cm.sum() - cm.trace())  # everything off the diagonal
print()


# ---------- Step 6: Save the trained model ----------
# joblib.dump writes the trained model (with its learned parameters) to a file,
# so we do not need to train it again later.
joblib.dump(model, "app/model.joblib")
print("Model saved to app/model.joblib")
print()


# ---------- Step 7: Load and reuse the model ----------
# joblib.load reads the model back. No fit() is needed because it is already trained.
loaded_model = joblib.load("app/model.joblib")

y_pred_loaded = loaded_model.predict(X_test)
loaded_accuracy = accuracy_score(y_test, y_pred_loaded)

print("Original model accuracy:", accuracy)
print("Loaded model accuracy  :", loaded_accuracy)
print("Same results?          :", accuracy == loaded_accuracy)
