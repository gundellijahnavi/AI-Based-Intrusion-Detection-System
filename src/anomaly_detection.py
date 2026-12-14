
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)
import joblib
import os

# Step 1: Load the training and testing data
X_train = pd.read_csv("data/X_train.csv")
X_test = pd.read_csv("data/X_test.csv")

y_train = pd.read_csv("data/y_train.csv").values.ravel()
y_test = pd.read_csv("data/y_test.csv").values.ravel()

# Step 2: Select only normal training records
X_train_normal = X_train[y_train == 0]

print("Total training records:", len(X_train))
print("Normal training records:", len(X_train_normal))

# Step 3: Create the Isolation Forest model
model = IsolationForest(
    n_estimators=100,
    contamination="auto",
    random_state=42,
    n_jobs=-1
)

# Step 4: Train using only normal traffic
model.fit(X_train_normal)

# Step 5: Predict test traffic
predictions = model.predict(X_test)

# Isolation Forest: -1 means anomaly, +1 means normal
y_pred = (predictions == -1).astype(int)

# Step 6: Evaluate the model
print("\nISOLATION FOREST RESULTS")
print("Accuracy:", accuracy_score(y_test, y_pred))
print("Precision:", precision_score(y_test, y_pred, zero_division=0))
print("Recall:", recall_score(y_test, y_pred, zero_division=0))
print("F1-score:", f1_score(y_test, y_pred, zero_division=0))

print("\nCONFUSION MATRIX:")
print(confusion_matrix(y_test, y_pred))

print("\nCLASSIFICATION REPORT:")
print(classification_report(y_test, y_pred, zero_division=0))

# Step 7: Save the trained model
os.makedirs("models", exist_ok=True)
joblib.dump(model, "models/isolation_forest_model.pkl")

print("\nIsolation Forest model saved successfully!")
