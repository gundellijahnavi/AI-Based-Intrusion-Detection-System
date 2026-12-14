
import pandas as pd
import joblib
import matplotlib.pyplot as plt

# 1. Load the trained Random Forest model
model = joblib.load("models/random_forest_model.pkl")

# 2. Load the training feature dataset
X_train = pd.read_csv("data/X_train.csv")

# 3. Get feature importance scores
importance_scores = model.feature_importances_

# 4. Create a DataFrame with feature names and importance scores
importance_df = pd.DataFrame({
    "Feature": X_train.columns,
    "Importance": importance_scores
})

# 5. Sort features from highest to lowest importance
importance_df = importance_df.sort_values(
    by="Importance",
    ascending=False
)

# 6. Display the top 15 important features
print("TOP 15 IMPORTANT FEATURES:")
print(importance_df.head(15).to_string(index=False))

# 7. Plot the top 15 features
top_features = importance_df.head(15).sort_values(
    by="Importance"
)

plt.figure(figsize=(10, 7))
plt.barh(top_features["Feature"], top_features["Importance"])

plt.xlabel("Importance Score")
plt.ylabel("Network Traffic Features")
plt.title("Top 15 Feature Importance - Random Forest")

plt.tight_layout()

# 8. Save the graph
plt.savefig("reports/feature_importance.png", dpi=300)

print("\nFeature importance graph saved successfully!")
