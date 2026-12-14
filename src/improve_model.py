
import pandas as pd
import joblib

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# 1. Load prepared training and testing datasets
X_train = pd.read_csv("data/X_train.csv")
X_test = pd.read_csv("data/X_test.csv")

y_train = pd.read_csv("data/y_train.csv").squeeze()
y_test = pd.read_csv("data/y_test.csv").squeeze()

# 2. Create an improved Random Forest model
improved_model = RandomForestClassifier(
    n_estimators=200,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)

# 3. Train the improved model
print("Training improved Random Forest model...")

improved_model.fit(X_train, y_train)

print("Improved model training completed!")

# 4. Predict test results
y_pred = improved_model.predict(X_test)

# 5. Evaluate the improved model
accuracy = accuracy_score(y_test, y_pred)

print("\nIMPROVED MODEL ACCURACY:")
print(accuracy)

print("\nIMPROVED CLASSIFICATION REPORT:")
print(classification_report(
    y_test,
    y_pred,
    target_names=["Normal", "Attack"],
    zero_division=0
))

print("\nIMPROVED CONFUSION MATRIX:")
print(confusion_matrix(y_test, y_pred))

# 6. Save the improved model
joblib.dump(
    improved_model,
    "models/improved_random_forest_model.pkl"
)

print("\nImproved model saved successfully!")
