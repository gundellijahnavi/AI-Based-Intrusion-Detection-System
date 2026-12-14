
import pandas as pd

# 1. Define all 43 dataset column names
columns = [
    "duration", "protocol_type", "service", "flag",
    "src_bytes", "dst_bytes", "land", "wrong_fragment",
    "urgent", "hot", "num_failed_logins", "logged_in",
    "num_compromised", "root_shell", "su_attempted",
    "num_root", "num_file_creations", "num_shells",
    "num_access_files", "num_outbound_cmds", "is_host_login",
    "is_guest_login", "count", "srv_count",
    "serror_rate", "srv_serror_rate", "rerror_rate",
    "srv_rerror_rate", "same_srv_rate", "diff_srv_rate",
    "srv_diff_host_rate", "dst_host_count", "dst_host_srv_count",
    "dst_host_same_srv_rate", "dst_host_diff_srv_rate",
    "dst_host_same_src_port_rate", "dst_host_srv_diff_host_rate",
    "dst_host_serror_rate", "dst_host_srv_serror_rate",
    "dst_host_rerror_rate", "dst_host_srv_rerror_rate",
    "label", "difficulty"
]

# 2. Load the original datasets
train = pd.read_csv("data/raw/KDDTrain+.txt", header=None)
test = pd.read_csv("data/raw/KDDTest+.txt", header=None)

# 3. Assign column names
train.columns = columns
test.columns = columns

# 4. Create binary labels
train["attack_type"] = train["label"]

train["target"] = (
    train["label"].apply(lambda x: 0 if x == "normal" else 1)
)

test["attack_type"] = test["label"]

test["target"] = (
    test["label"].apply(lambda x: 0 if x == "normal" else 1)
)

# 5. Display the results
print("TRAINING DATASET SHAPE:", train.shape)
print("TESTING DATASET SHAPE:", test.shape)

print("\nTRAINING TARGET DISTRIBUTION:")
print(train["target"].value_counts())

print("\nTESTING TARGET DISTRIBUTION:")
print(test["target"].value_counts())

print("\nSAMPLE RECORDS:")
print(train[["label", "attack_type", "target"]].head())

# 6. Save processed datasets
train.to_csv("data/train_processed.csv", index=False)
test.to_csv("data/test_processed.csv", index=False)

print("\nProcessed datasets saved successfully!")
