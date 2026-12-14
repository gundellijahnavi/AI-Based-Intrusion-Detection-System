
import pandas as pd
import joblib

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

# 1. Load the improved Random Forest model
model = joblib.load("models/improved_random_forest_model.pkl")

# 2. Load testing data
X_test = pd.read_csv("data/X_test.csv")
y_test = pd.read_csv("data/y_test.csv").squeeze()

# 3. Get attack probabilities
attack_probabilities = model.predict_proba(X_test)[:, 1]

# 4. Test different decision thresholds
thresholds = [0.50, 0.40, 0.30]

print("THRESHOLD COMPARISON")
print("-" * 65)

for threshold in thresholds:

    # Classify records using the selected threshold
    y_pred = (attack_probabilities >= threshold).astype(int)

    # Calculate evaluation metrics
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, zero_division=0)
    recall = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)

    print(f"\nTHRESHOLD: {threshold}")
    print(f"Accuracy:  {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1-score:  {f1:.4f}")

    print("Confusion Matrix:")
    print(confusion_matrix(y_test, y_pred))

print("\nTHRESHOLD EXPERIMENT COMPLETED!")
