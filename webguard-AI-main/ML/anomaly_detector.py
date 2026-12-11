
import joblib
import pandas as pd
from pathlib import Path

# Find the Member_2 directory
BASE_DIR = Path(__file__).resolve().parent

# Load the saved model
model = joblib.load(
    BASE_DIR / "models" / "isolation_forest.joblib"
)

# Load the expected feature columns
feature_cols = joblib.load(
    BASE_DIR / "models" / "feature_columns.joblib"
)


def detect_anomalies(new_data):

    # Check that all required features are present
    missing_features = [
        col for col in feature_cols
        if col not in new_data.columns
    ]

    if missing_features:
        raise ValueError(
            f"Missing features: {missing_features}"
        )

    # Select features in the correct order
    X_new = new_data[feature_cols]

    # Generate predictions
    predictions = model.predict(X_new)

    # Convert -1 and 1 to 1 and 0
    predicted_anomalies = (
        predictions == -1
    ).astype(int)

    # Calculate anomaly scores
    anomaly_scores = (
        -model.decision_function(X_new)
    )

    # Return results
    results = pd.DataFrame({
        "predicted_anomaly": predicted_anomalies,
        "anomaly_score": anomaly_scores
    })

    return results
