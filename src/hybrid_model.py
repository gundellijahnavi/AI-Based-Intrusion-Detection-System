import pandas as pd
import joblib

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

# Load the test dataset
X_test = pd.read_csv("data/X_test.csv")
y_test = pd.read_csv("data/y_test.csv").squeeze()

# Load the trained models
rf_model = joblib.load("models/improved_random_forest_model.pkl")
if_model = joblib.load("models/isolation_forest_model.pkl")

# Random Forest predictions
rf_predictions = rf_model.predict(X_test)

# Isolation Forest predictions
if_predictions = if_model.predict(X_test)

# Convert Isolation Forest output:
# -1 means anomaly (attack)
#  1 means normal traffic
if_predictions = (if_predictions == -1).astype(int)

# Combine both models using OR logic
hybrid_predictions = (
    (rf_predictions == 1) | (if_predictions == 1)
).astype(int)

# Evaluate the hybrid model
print("\nHYBRID MODEL RESULTS")

print("Accuracy:", accuracy_score(y_test, hybrid_predictions))
print("Precision:", precision_score(y_test, hybrid_predictions))
print("Recall:", recall_score(y_test, hybrid_predictions))
print("F1-score:", f1_score(y_test, hybrid_predictions))

print("\nCONFUSION MATRIX:")
print(confusion_matrix(y_test, hybrid_predictions))

print("\nCLASSIFICATION REPORT:")
print(classification_report(y_test, hybrid_predictions))