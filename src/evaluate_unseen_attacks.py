
import pandas as pd
import joblib

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

# Load the improved model
model = joblib.load("models/improved_random_forest_model.pkl")

# Load test features and original attack labels
X_test = pd.read_csv("data/X_test.csv")
test_data = pd.read_csv("data/test_processed.csv")

y_test = test_data["target"]
attack_names = test_data["label"]

# Load training attack categories
train_data = pd.read_csv("data/train_processed.csv")

known_attacks = set(
    train_data.loc[
        train_data["label"] != "normal", "label"
    ].unique()
)

# Identify known and unseen test records
known_mask = (
    (attack_names == "normal")
    | attack_names.isin(known_attacks)
)

unseen_mask = (
    (attack_names != "normal")
    & (~attack_names.isin(known_attacks))
)

# Predict using the improved model
predictions = model.predict(X_test)

# Evaluate known attack records
known_y = y_test[known_mask]
known_pred = predictions[known_mask]

# Evaluate unseen attack records
unseen_y = y_test[unseen_mask]
unseen_pred = predictions[unseen_mask]

print("KNOWN AND UNSEEN ATTACK EVALUATION")
print("-" * 55)

print("\nKNOWN ATTACKS + NORMAL TRAFFIC")
print("Records:", len(known_y))
print("Accuracy:", accuracy_score(known_y, known_pred))
print("Precision:", precision_score(known_y, known_pred, zero_division=0))
print("Recall:", recall_score(known_y, known_pred, zero_division=0))
print("F1-score:", f1_score(known_y, known_pred, zero_division=0))
print("Confusion Matrix:")
print(confusion_matrix(known_y, known_pred))

print("\nUNSEEN ATTACKS ONLY")
print("Records:", len(unseen_y))
print("Attack Detection Rate:", recall_score(unseen_y, unseen_pred, zero_division=0))
print("Confusion Matrix:")
print(confusion_matrix(unseen_y, unseen_pred))

print("\nUNSEEN ATTACK EVALUATION COMPLETED!")
