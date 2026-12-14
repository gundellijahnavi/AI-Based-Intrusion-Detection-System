import pandas as pd
import joblib

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

# Load test data
X_test = pd.read_csv("data/X_test.csv")
y_test = pd.read_csv("data/y_test.csv").squeeze()

# Load original test information
test_data = pd.read_csv("data/test_processed.csv")

# Load trained models
rf_model = joblib.load("models/improved_random_forest_model.pkl")
if_model = joblib.load("models/isolation_forest_model.pkl")

# Get predictions from both models
rf_predictions = rf_model.predict(X_test)

if_predictions = if_model.predict(X_test)

# Convert Isolation Forest predictions
if_predictions = (if_predictions == -1).astype(int)

# Combine predictions using OR logic
hybrid_predictions = (
    (rf_predictions == 1) | (if_predictions == 1)
).astype(int)

# Identify attack types not present in training
train_data = pd.read_csv("data/train_processed.csv")

known_attacks = set(
    train_data.loc[
        train_data["attack_type"] != "normal",
        "attack_type"
    ].unique()
)

unseen_attacks = set(
    test_data.loc[
        test_data["attack_type"] != "normal",
        "attack_type"
    ].unique()
) - known_attacks

# Select unseen attack records
unseen_mask = test_data["attack_type"].isin(unseen_attacks)

unseen_actual = y_test[unseen_mask.to_numpy()].reset_index(drop=True)

unseen_predictions = hybrid_predictions[unseen_mask.to_numpy()]

# Evaluate unseen attacks
print("\nHYBRID MODEL - UNSEEN ATTACK RESULTS")
print("--------------------------------------")

print("Total unseen attack records:", len(unseen_actual))

detected = (unseen_predictions == 1).sum()
missed = (unseen_predictions == 0).sum()

print("Detected attacks:", detected)
print("Missed attacks:", missed)

detection_rate = recall_score(unseen_actual, unseen_predictions)

print("Detection rate:", round(detection_rate * 100, 2), "%")

print("\nCONFUSION MATRIX:")
print(confusion_matrix(unseen_actual, unseen_predictions))

# Individual unseen attack results
unseen_labels = test_data.loc[
    unseen_mask, "attack_type"
].reset_index(drop=True)

results = []

for attack in sorted(unseen_attacks):
    attack_mask = unseen_labels == attack

    total = attack_mask.sum()
    attack_predictions = unseen_predictions[attack_mask.to_numpy()]

    detected_count = (attack_predictions == 1).sum()
    missed_count = (attack_predictions == 0).sum()

    rate = (detected_count / total) * 100

    results.append({
        "Attack Type": attack,
        "Total Records": total,
        "Detected": detected_count,
        "Missed": missed_count,
        "Detection Rate (%)": round(rate, 2)
    })

results_df = pd.DataFrame(results)

print("\nINDIVIDUAL UNSEEN ATTACK RESULTS:")
print(results_df.to_string(index=False))

# Save results
results_df.to_csv(
    "reports/hybrid_unseen_attack_results.csv",
    index=False
)

print("\nResults saved successfully!")