
import pandas as pd

from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

# Load prepared training data
X = pd.read_csv("data/X_train.csv")
y = pd.read_csv("data/y_train.csv").squeeze()

# Split data into training and validation sets
X_train, X_val, y_train, y_val = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("Training records:", len(X_train))
print("Validation records:", len(X_val))

# Train Random Forest
rf_model = RandomForestClassifier(
    n_estimators=200,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)

rf_model.fit(X_train, y_train)

# Train Isolation Forest using only normal training records
normal_train = X_train[y_train == 0]

if_model = IsolationForest(
    n_estimators=100,
    contamination="auto",
    random_state=42,
    n_jobs=-1
)

if_model.fit(normal_train)

# Generate validation predictions
rf_predictions = rf_model.predict(X_val)

if_predictions = if_model.predict(X_val)

# Convert Isolation Forest output:
# -1 = anomaly, 1 = normal
if_predictions = (if_predictions == -1).astype(int)

# OR strategy: either model detects an attack
or_predictions = (
    (rf_predictions == 1) | (if_predictions == 1)
).astype(int)

# AND strategy: both models must detect an attack
and_predictions = (
    (rf_predictions == 1) & (if_predictions == 1)
).astype(int)

# Compare all strategies
strategies = {
    "Random Forest": rf_predictions,
    "Isolation Forest": if_predictions,
    "OR Strategy": or_predictions,
    "AND Strategy": and_predictions
}

print("\nVALIDATION PERFORMANCE COMPARISON")
print("=" * 75)

for name, predictions in strategies.items():

    matrix = confusion_matrix(
        y_val,
        predictions,
        labels=[0, 1]
    )

    tn, fp, fn, tp = matrix.ravel()

    accuracy = accuracy_score(y_val, predictions)
    precision = precision_score(
        y_val, predictions, zero_division=0
    )
    recall = recall_score(
        y_val, predictions, zero_division=0
    )
    f1 = f1_score(
        y_val, predictions, zero_division=0
    )

    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0

    print(f"\n{name}")
    print("Accuracy:", round(accuracy * 100, 2), "%")
    print("Precision:", round(precision * 100, 2), "%")
    print("Attack Recall:", round(recall * 100, 2), "%")
    print("F1-score:", round(f1 * 100, 2), "%")
    print("False Positive Rate:", round(fpr * 100, 2), "%")
    print("False Positives:", fp)
    print("Missed Attacks:", fn)
    print("Confusion Matrix:")
    print(matrix)
