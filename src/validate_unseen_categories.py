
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

# Load prepared training data and original attack labels
X = pd.read_csv("data/X_train.csv")
y = pd.read_csv("data/y_train.csv").squeeze()
train_data = pd.read_csv("data/train_processed.csv")

# Choose attack categories to hide during training
held_out_attacks = [
    "back",
    "ipsweep",
    "nmap",
    "satan",
    "warezclient"
]

# Check that all selected categories exist
available_attacks = set(train_data["attack_type"].unique())
missing = set(held_out_attacks) - available_attacks

if missing:
    raise ValueError(f"These attack categories were not found: {missing}")

# Find normal and attack record indexes
normal_indices = train_data.index[
    train_data["attack_type"] == "normal"
].to_numpy()

held_out_mask = train_data["attack_type"].isin(held_out_attacks)

held_out_indices = train_data.index[held_out_mask].to_numpy()

known_attack_indices = train_data.index[
    (train_data["attack_type"] != "normal") &
    (~held_out_mask)
].to_numpy()

# Keep some normal records aside for evaluation
normal_train_indices, normal_val_indices = train_test_split(
    normal_indices,
    test_size=0.20,
    random_state=42
)

# Build training and evaluation indexes
train_indices = list(normal_train_indices) + list(known_attack_indices)

evaluation_indices = list(normal_val_indices) + list(held_out_indices)

# Prepare training data
X_train = X.iloc[train_indices]
y_train = y.iloc[train_indices]

# Prepare evaluation data
X_eval = X.iloc[evaluation_indices]
y_eval = y.iloc[evaluation_indices].reset_index(drop=True)

# Identify which evaluation records are unseen attacks
eval_labels = train_data.loc[
    evaluation_indices, "attack_type"
].reset_index(drop=True)

unseen_mask = eval_labels.isin(held_out_attacks)

print("\nUNSEEN-CATEGORY VALIDATION")
print("--------------------------")
print("Held-out attack categories:", held_out_attacks)
print("Training records:", len(X_train))
print("Evaluation records:", len(X_eval))
print("Held-out attack records:", unseen_mask.sum())
print("Normal evaluation records:", len(normal_val_indices))

# Train Random Forest without held-out attack categories
rf_model = RandomForestClassifier(
    n_estimators=200,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)

rf_model.fit(X_train, y_train)

# Train Isolation Forest only on normal training records
normal_training_data = X.loc[normal_train_indices]

if_model = IsolationForest(
    n_estimators=100,
    contamination="auto",
    random_state=42,
    n_jobs=-1
)

if_model.fit(normal_training_data)

# Generate predictions
rf_predictions = rf_model.predict(X_eval)

if_predictions = if_model.predict(X_eval)

# Convert Isolation Forest:
# -1 = anomaly, 1 = normal
if_predictions = (if_predictions == -1).astype(int)

# Combine predictions using OR logic
hybrid_predictions = (
    (rf_predictions == 1) | (if_predictions == 1)
).astype(int)

# Compare the three approaches
strategies = {
    "Random Forest": rf_predictions,
    "Isolation Forest": if_predictions,
    "Hybrid OR": hybrid_predictions
}

print("\nOVERALL EVALUATION")
print("==================")

for name, predictions in strategies.items():

    matrix = confusion_matrix(
        y_eval,
        predictions,
        labels=[0, 1]
    )

    tn, fp, fn, tp = matrix.ravel()

    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0

    print(f"\n{name}")
    print("Accuracy:", round(accuracy_score(y_eval, predictions) * 100, 2), "%")
    print("Precision:", round(precision_score(y_eval, predictions, zero_division=0) * 100, 2), "%")
    print("Attack Recall:", round(recall_score(y_eval, predictions, zero_division=0) * 100, 2), "%")
    print("F1-score:", round(f1_score(y_eval, predictions, zero_division=0) * 100, 2), "%")
    print("False Positive Rate:", round(fpr * 100, 2), "%")
    print("False Positives:", fp)
    print("Missed Attacks:", fn)
    print("Confusion Matrix:")
    print(matrix)

    # Detection rate on held-out attack categories only
    unseen_actual = y_eval[unseen_mask].to_numpy()
    unseen_predictions = predictions[unseen_mask.to_numpy()]

    unseen_detection_rate = recall_score(
        unseen_actual,
        unseen_predictions,
        zero_division=0
    )

    print(
        "Held-out attack detection rate:",
        round(unseen_detection_rate * 100, 2),
        "%"
    )

# Save models and experiment predictions are not required;
# this script is an evaluation experiment.
print("\nUnseen-category validation completed!")
