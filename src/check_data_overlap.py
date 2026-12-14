
import pandas as pd
from sklearn.model_selection import train_test_split

# Load the prepared features and their labels
X_train = pd.read_csv("data/X_train.csv")
X_test = pd.read_csv("data/X_test.csv")

y_train = pd.read_csv("data/y_train.csv").squeeze()
y_test = pd.read_csv("data/y_test.csv").squeeze()

# Generate a fingerprint for every feature row
train_hash = pd.util.hash_pandas_object(
    X_train, index=False
)

test_hash = pd.util.hash_pandas_object(
    X_test, index=False
)

# Find unique feature records shared by both datasets
shared_hashes = set(train_hash) & set(test_hash)

print("TRAINING-TESTING DATA OVERLAP")
print("-" * 50)

print("Unique shared feature records:", len(shared_hashes))
print(
    "Training rows matching test records:",
    train_hash.isin(shared_hashes).sum()
)
print(
    "Testing rows matching training records:",
    test_hash.isin(shared_hashes).sum()
)

# Check whether shared feature records have different labels
train_labels = pd.DataFrame({
    "hash": train_hash,
    "target": y_train
})

test_labels = pd.DataFrame({
    "hash": test_hash,
    "target": y_test
})

label_comparison = train_labels.merge(
    test_labels,
    on="hash",
    suffixes=("_train", "_test")
)

conflicts = (
    label_comparison["target_train"]
    != label_comparison["target_test"]
).sum()

print("\nShared records with conflicting labels:", conflicts)

# Recreate the same random validation split
X_subtrain, X_val, y_subtrain, y_val = train_test_split(
    X_train,
    y_train,
    test_size=0.20,
    random_state=42,
    stratify=y_train
)

subtrain_hash = pd.util.hash_pandas_object(
    X_subtrain, index=False
)

val_hash = pd.util.hash_pandas_object(
    X_val, index=False
)

validation_overlap = set(subtrain_hash) & set(val_hash)

print("\nTRAINING-VALIDATION DATA OVERLAP")
print("-" * 50)

print(
    "Unique shared feature records:",
    len(validation_overlap)
)

print(
    "Validation rows matching training records:",
    val_hash.isin(validation_overlap).sum()
)

print("\nOVERLAP INVESTIGATION COMPLETED!")
