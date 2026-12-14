
import pandas as pd
import joblib

# Load the improved Random Forest model
model = joblib.load("models/improved_random_forest_model.pkl")

# Load test features and original labels
X_test = pd.read_csv("data/X_test.csv")
test_data = pd.read_csv("data/test_processed.csv")

# Load training data to identify known attacks
train_data = pd.read_csv("data/train_processed.csv")

known_attacks = set(
    train_data.loc[
        train_data["label"] != "normal", "label"
    ].unique()
)

# Identify unseen attack records
unseen_mask = (
    (test_data["label"] != "normal")
    & (~test_data["label"].isin(known_attacks))
)

unseen_data = test_data.loc[unseen_mask].copy()

# Predict attack or normal for all test records
predictions = model.predict(X_test)

# Add predictions for unseen records
unseen_data["prediction"] = predictions[unseen_mask]

# Calculate detection results for each unseen attack
results = []

for attack in sorted(unseen_data["label"].unique()):

    attack_data = unseen_data[
        unseen_data["label"] == attack
    ]

    total = len(attack_data)

    detected = (attack_data["prediction"] == 1).sum()

    missed = (attack_data["prediction"] == 0).sum()

    detection_rate = (detected / total) * 100

    results.append({
        "Attack Type": attack,
        "Total Records": total,
        "Detected": detected,
        "Missed": missed,
        "Detection Rate (%)": round(detection_rate, 2)
    })

# Display results
results_df = pd.DataFrame(results)

print("INDIVIDUAL UNSEEN ATTACK EVALUATION")
print("-" * 65)

print(results_df.to_string(index=False))

# Save results
results_df.to_csv(
    "reports/unseen_attack_results.csv",
    index=False
)

print("\nResults saved to reports/unseen_attack_results.csv")
print("\nINDIVIDUAL ATTACK EVALUATION COMPLETED!")
