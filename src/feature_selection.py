
import pandas as pd

# Load the processed training and testing datasets
train = pd.read_csv("data/train_processed.csv")
test = pd.read_csv("data/test_processed.csv")

# Columns that should not be used as model input
columns_to_remove = ["label", "attack_type", "target", "difficulty"]

# Separate input features (X) and target labels (y)
X_train = train.drop(columns=columns_to_remove)
y_train = train["target"]

X_test = test.drop(columns=columns_to_remove)
y_test = test["target"]

# Display dataset information
print("TRAINING FEATURES SHAPE:", X_train.shape)
print("TESTING FEATURES SHAPE:", X_test.shape)

print("\nTRAINING TARGET SHAPE:", y_train.shape)
print("TESTING TARGET SHAPE:", y_test.shape)

print("\nFEATURE COLUMNS:")
print(X_train.columns.tolist())

print("\nTARGET DISTRIBUTION:")
print(y_train.value_counts())
