
import os
import pandas as pd
import matplotlib.pyplot as plt

# Create reports folder
os.makedirs("reports", exist_ok=True)

# Read model comparison CSV file
results = pd.read_csv("reports/model_performance_comparison.csv")

# Remove accidental spaces from column names
results.columns = results.columns.str.strip()

print("\nMODEL PERFORMANCE DATA")
print(results)

# Graph 1: Model accuracy comparison
plt.figure(figsize=(9, 5))
plt.bar(results["Model"], results["Accuracy (%)"])
plt.title("IDS Model Accuracy Comparison")
plt.xlabel("Machine Learning Models")
plt.ylabel("Accuracy (%)")
plt.xticks(rotation=15)
plt.tight_layout()
plt.savefig("reports/model_accuracy_comparison.png")
plt.close()

# Graph 2: Attack recall comparison
plt.figure(figsize=(9, 5))
plt.bar(results["Model"], results["Attack Recall (%)"])
plt.title("IDS Attack Detection Rate Comparison")
plt.xlabel("Machine Learning Models")
plt.ylabel("Attack Recall (%)")
plt.xticks(rotation=15)
plt.tight_layout()
plt.savefig("reports/attack_recall_comparison.png")
plt.close()

# Graph 3: Missed attacks comparison
plt.figure(figsize=(9, 5))
plt.bar(results["Model"], results["Missed Attacks"])
plt.title("Missed Attacks Comparison")
plt.xlabel("Machine Learning Models")
plt.ylabel("Number of Missed Attacks")
plt.tight_layout()
plt.savefig("reports/missed_attacks_comparison.png")
plt.close()

print("\nEvaluation graphs generated successfully!")
print("Check the reports folder.")
