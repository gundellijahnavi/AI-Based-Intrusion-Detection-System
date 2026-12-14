
import pandas as pd
import joblib

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

# Load test dataset
X_test = pd.read_csv("data/X_test.csv")
y_test = pd.read_csv("data/y_test.csv").squeeze()

# Load trained models
rf_model = joblib.load("models/improved_random_forest_model.pkl")
if_model = joblib.load("models/isolation_forest_model.pkl")

# Random Forest predictions
rf_predictions = rf_model.predict(X_test)

# Isolation Forest predictions
if_predictions = if_model.predict(X_test)

# Convert Isolation Forest output:
# -1 = Attack, 1 = Normal
if_predictions = (if_predictions == -1).astype(int)

# Hybrid predictions using OR logic
hybrid_predictions = (
    (rf_predictions == 1) | (if_predictions == 1)
).astype(int)

# Store predictions for comparison
models = {
    "Improved Random Forest": rf_predictions,
    "Isolation Forest": if_predictions,
    "Hybrid Model": hybrid_predictions
}

# Create results list
results = []

# Evaluate each model
for model_name, predictions in models.items():

    matrix = confusion_matrix(y_test, predictions, labels=[0, 1])

    tn, fp, fn, tp = matrix.ravel()

    accuracy = accuracy_score(y_test, predictions)
    precision = precision_score(y_test, predictions, zero_division=0)
    recall = recall_score(y_test, predictions, zero_division=0)
    f1 = f1_score(y_test, predictions, zero_division=0)

    false_positive_rate = fp / (fp + tn) if (fp + tn) > 0 else 0

    results.append({
        "Model": model_name,
        "Accuracy (%)": round(accuracy * 100, 2),
        "Precision (%)": round(precision * 100, 2),
        "Attack Recall (%)": round(recall * 100, 2),
        "F1 Score (%)": round(f1 * 100, 2),
        "False Positive Rate (%)": round(false_positive_rate * 100, 2),
        "False Positives": fp,
        "Missed Attacks": fn
    })

# Display comparison
results_df = pd.DataFrame(results)

print("\nMODEL PERFORMANCE COMPARISON")
print("=" * 90)
print(results_df.to_string(index=False))

# Save comparison results
results_df.to_csv(
    "reports/model_performance_comparison.csv",
    index=False
)

print("\nComparison saved successfully!")
