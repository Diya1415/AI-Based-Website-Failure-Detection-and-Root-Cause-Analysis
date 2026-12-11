
import pandas as pd
from pathlib import Path

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

from anomaly_detector import detect_anomalies

# Locate the dataset
BASE_DIR = Path(__file__).resolve().parent

DATA_PATH = (
    BASE_DIR.parent
    / "Ekta_data"
    / "data"
    / "features.csv"
)

# Load dataset
df = pd.read_csv(DATA_PATH, parse_dates=["timestamp"])

# Recreate the original chronological test split
split_index = int(len(df) * 0.70)

test_data = df.iloc[split_index:].copy()

# Actual labels
y_true = test_data["is_anomaly"].astype(int)

# Predict using the saved model
results = detect_anomalies(test_data)

y_pred = results["predicted_anomaly"]

# Evaluation
print("\nSAVED MODEL EVALUATION")

print("Accuracy:", accuracy_score(y_true, y_pred))
print("Precision:", precision_score(y_true, y_pred))
print("Recall:", recall_score(y_true, y_pred))
print("F1 Score:", f1_score(y_true, y_pred))

print("\nClassification Report:")
print(classification_report(y_true, y_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_true, y_pred))

# Save predictions
final_output = test_data[
    ["timestamp", "is_anomaly", "anomaly_type"]
].copy()

final_output["predicted_anomaly"] = results[
    "predicted_anomaly"
]

final_output["anomaly_score"] = results[
    "anomaly_score"
]

output_path = BASE_DIR / "outputs" / "saved_model_evaluation.csv"

final_output.to_csv(output_path, index=False)

print("\nEvaluation completed!")
print("Results saved to:", output_path)
