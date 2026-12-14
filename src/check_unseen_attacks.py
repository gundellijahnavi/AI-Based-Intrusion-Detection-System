
import pandas as pd

# Load processed datasets
train = pd.read_csv("data/train_processed.csv")
test = pd.read_csv("data/test_processed.csv")

# Get attack categories from training data
train_attacks = set(
    train.loc[train["label"] != "normal", "label"].unique()
)

# Get attack categories from testing data
test_attacks = set(
    test.loc[test["label"] != "normal", "label"].unique()
)

# Find attack types present only in testing data
unseen_attacks = test_attacks - train_attacks

print("ATTACK TYPE ANALYSIS")
print("-" * 50)

print("\nAttack types in training dataset:")
print(sorted(train_attacks))

print("\nAttack types in testing dataset:")
print(sorted(test_attacks))

print("\nUnseen attack types in testing dataset:")
print(sorted(unseen_attacks))

print("\nNumber of unseen attack types:", len(unseen_attacks))

print("\nUNSEEN ATTACK ANALYSIS COMPLETED!")
