
import pandas as pd
import joblib
from sklearn.metrics import confusion_matrix, classification_report

# Step 1: Load the test dataset and trained Isolation Forest model
X_test = pd.read_csv("data/X_test.csv")
y_test = pd.read_csv("data/y_test.csv").values.ravel()

model = joblib.load("models/isolation_forest_model.pkl")

# Step 2: Load the original test dataset to identify attack types
test_data = pd.read_csv("data/test_processed.csv")

# Step 3: Identify attack types that were not present during training
train_data = pd.read_csv("data/train_processed.csv")

training_attacks = set(
    train_data.loc[train_data["target"] == 1, "attack_type"].unique()
)

testing_attacks = set(
    test_data.loc[test_data["target"] == 1, "attack_type"].unique()
)

unseen_attacks = testing_attacks - training_attacks

print("UNSEEN ATTACK TYPES:")
print(sorted(unseen_attacks))

# Step 4: Select only unseen attack records
unseen_mask = test_data["attack_type"].isin(unseen_attacks)

X_unseen = X_test.loc[unseen_mask].copy()
y_unseen = y_test[unseen_mask.to_numpy()]

# Step 5: Predict unseen attacks
predictions = model.predict(X_unseen)

# Isolation Forest: -1 means anomaly, +1 means normal
y_pred = (predictions == -1).astype(int)

# Step 6: Calculate detection rate
detected = (y_pred == 1).sum()
total = len(y_unseen)
missed = total - detected

print("\nISOLATION FOREST - UNSEEN ATTACK RESULTS")
print("------------------------------------------")
print("Total unseen attack records:", total)
print("Detected attacks:", detected)
print("Missed attacks:", missed)
print("Detection rate:", round((detected / total) * 100, 2), "%")

print("\nCONFUSION MATRIX:")
print(confusion_matrix(y_unseen, y_pred, labels=[0, 1]))

print("\nCLASSIFICATION REPORT:")
print(classification_report(
    y_unseen,
    y_pred,
    labels=[0, 1],
    zero_division=0
))


# Step 7: Evaluate each unseen attack separately

# Keep attack names in the same order as unseen predictions
unseen_attack_labels = (
    test_data.loc[unseen_mask, "attack_type"]
    .reset_index(drop=True)
)

results = []

for attack in sorted(unseen_attacks):

    # Select records belonging to this attack
    attack_mask = unseen_attack_labels == attack

    # Select predictions for this attack only
    attack_predictions = y_pred[attack_mask.to_numpy()]

    count = len(attack_predictions)
    detected_count = (attack_predictions == 1).sum()
    missed_count = count - detected_count

    detection_rate = (detected_count / count) * 100

    results.append({
        "Attack Type": attack,
        "Total Records": count,
        "Detected": detected_count,
        "Missed": missed_count,
        "Detection Rate (%)": round(detection_rate, 2)
    })

# Convert results into a table
results_df = pd.DataFrame(results)

print("\nINDIVIDUAL UNSEEN ATTACK RESULTS:")
print(results_df.to_string(index=False))

# Step 8: Save results
import os

os.makedirs("reports", exist_ok=True)

results_df.to_csv(
    "reports/unseen_isolation_forest_results.csv",
    index=False
)

print("\nResults saved successfully!")
