
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

# 1. Load the prepared training dataset
X = pd.read_csv("data/X_train.csv")
y = pd.read_csv("data/y_train.csv").squeeze()

# 2. Split training data into training and validation sets
X_train, X_val, y_train, y_val = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("Training and validation data prepared!")
print("Training records:", len(X_train))
print("Validation records:", len(X_val))

# 3. Train a Random Forest model
model = RandomForestClassifier(
    n_estimators=200,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)

print("\nTraining model...")
model.fit(X_train, y_train)

# 4. Get attack probabilities for validation data
attack_probabilities = model.predict_proba(X_val)[:, 1]

# 5. Compare different thresholds
thresholds = [0.50, 0.40, 0.30]

print("\nVALIDATION THRESHOLD COMPARISON")
print("-" * 65)

for threshold in thresholds:

    y_pred = (attack_probabilities >= threshold).astype(int)

    accuracy = accuracy_score(y_val, y_pred)
    precision = precision_score(y_val, y_pred, zero_division=0)
    recall = recall_score(y_val, y_pred, zero_division=0)
    f1 = f1_score(y_val, y_pred, zero_division=0)

    print(f"\nTHRESHOLD: {threshold}")
    print(f"Accuracy:  {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1-score:  {f1:.4f}")

    print("Confusion Matrix:")
    print(confusion_matrix(y_val, y_pred))

print("\nVALIDATION EXPERIMENT COMPLETED!")
