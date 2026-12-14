
import pandas as pd
from sklearn.preprocessing import OneHotEncoder

# Load processed datasets
train = pd.read_csv("data/train_processed.csv")
test = pd.read_csv("data/test_processed.csv")

# Identify categorical columns
categorical_columns = ["protocol_type", "service", "flag"]

# Create the One-Hot Encoder
encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)

# Learn categories from training data and transform it
X_train_encoded = encoder.fit_transform(
    train[categorical_columns]
)

# Transform testing data using the same encoder
X_test_encoded = encoder.transform(
    test[categorical_columns]
)

# Get the generated column names
encoded_columns = encoder.get_feature_names_out(categorical_columns)

# Convert encoded arrays into DataFrames
X_train_encoded = pd.DataFrame(
    X_train_encoded,
    columns=encoded_columns
)

X_test_encoded = pd.DataFrame(
    X_test_encoded,
    columns=encoded_columns
)

# Display results
print("ORIGINAL CATEGORICAL COLUMNS:")
print(categorical_columns)

print("\nENCODED TRAINING SHAPE:", X_train_encoded.shape)
print("ENCODED TESTING SHAPE:", X_test_encoded.shape)

print("\nFIRST 5 ENCODED TRAINING RECORDS:")
print(X_train_encoded.head())

print("\nENCODING COMPLETED SUCCESSFULLY!")
