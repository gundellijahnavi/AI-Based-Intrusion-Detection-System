
import pandas as pd

# Load training and testing datasets
X_train = pd.read_csv("data/X_train.csv")
X_test = pd.read_csv("data/X_test.csv")

y_train = pd.read_csv("data/y_train.csv").squeeze()
y_test = pd.read_csv("data/y_test.csv").squeeze()

# Check duplicate records inside training data
train_duplicates = X_train.duplicated().sum()

# Check duplicate records inside testing data
test_duplicates = X_test.duplicated().sum()

# Check records that appear in both datasets
combined = pd.concat([X_train, X_test], ignore_index=True)

overlap_count = (
    combined.duplicated(keep=False).sum()
)

# Compare the number of unique records
train_unique = len(X_train.drop_duplicates())
test_unique = len(X_test.drop_duplicates())

print("DATA LEAKAGE INVESTIGATION")
print("-" * 50)

print("Training records:", len(X_train))
print("Testing records:", len(X_test))

print("\nDuplicate training records:", train_duplicates)
print("Duplicate testing records:", test_duplicates)

print("\nUnique training records:", train_unique)
print("Unique testing records:", test_unique)

print("\nCombined duplicate occurrences:", overlap_count)

print("\nINVESTIGATION COMPLETED!")
