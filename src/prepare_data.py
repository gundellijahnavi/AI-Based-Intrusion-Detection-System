
import pandas as pd
import joblib
from sklearn.preprocessing import OneHotEncoder

# 1. Load processed datasets
train = pd.read_csv("data/train_processed.csv")
test = pd.read_csv("data/test_processed.csv")

# 2. Identify categorical columns
categorical_columns = ["protocol_type", "service", "flag"]

# 3. Identify numerical columns
columns_to_remove = [
    "label", "attack_type", "target",
    "difficulty", "protocol_type", "service", "flag"
]

numerical_columns = [
    column for column in train.columns
    if column not in columns_to_remove
]

# 4. Create the encoder
encoder = OneHotEncoder(
    handle_unknown="ignore",
    sparse_output=False
)

# 5. Encode categorical columns
X_train_cat = encoder.fit_transform(train[categorical_columns])
X_test_cat = encoder.transform(test[categorical_columns])

# 6. Convert encoded arrays into DataFrames
encoded_columns = encoder.get_feature_names_out(categorical_columns)

X_train_cat = pd.DataFrame(X_train_cat, columns=encoded_columns)
X_test_cat = pd.DataFrame(X_test_cat, columns=encoded_columns)

# 7. Select numerical columns
X_train_num = train[numerical_columns].reset_index(drop=True)
X_test_num = test[numerical_columns].reset_index(drop=True)

# 8. Combine numerical and encoded features
X_train = pd.concat([X_train_num, X_train_cat], axis=1)
X_test = pd.concat([X_test_num, X_test_cat], axis=1)

# 9. Separate target labels
y_train = train["target"]
y_test = test["target"]

# 10. Save prepared datasets
X_train.to_csv("data/X_train.csv", index=False)
X_test.to_csv("data/X_test.csv", index=False)

y_train.to_csv("data/y_train.csv", index=False)
y_test.to_csv("data/y_test.csv", index=False)

# 11. Save the encoder
joblib.dump(encoder, "models/encoder.pkl")

# 12. Display results
print("DATA PREPARATION COMPLETED!")

print("\nTRAINING FEATURES SHAPE:", X_train.shape)
print("TESTING FEATURES SHAPE:", X_test.shape)

print("\nTRAINING TARGET SHAPE:", y_train.shape)
print("TESTING TARGET SHAPE:", y_test.shape)

print("\nTOTAL FEATURES:", X_train.shape[1])
print("\nFEATURE PREVIEW:")
print(X_train.head())

print("\nALL FILES SAVED SUCCESSFULLY!")
