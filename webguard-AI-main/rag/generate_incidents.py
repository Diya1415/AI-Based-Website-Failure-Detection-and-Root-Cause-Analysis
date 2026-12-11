import pandas as pd
from pathlib import Path

# STEP 1: Define project folders

BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR / "datasets" / "mem1_handoff" / "data"

KNOWLEDGE_DIR = BASE_DIR / "knowledge_base"

KNOWLEDGE_DIR.mkdir(exist_ok=True)


# STEP 2: Read the datasets

features = pd.read_csv(DATA_DIR / "features.csv")

events = pd.read_csv(DATA_DIR / "anomaly_labels.csv")

logs = pd.read_csv(DATA_DIR / "parsed_logs.csv")

# Convert timestamps into datetime format

features["timestamp"] = pd.to_datetime(features["timestamp"])

events["start"] = pd.to_datetime(events["start"])

events["end"] = pd.to_datetime(events["end"])

logs["timestamp"] = pd.to_datetime(logs["timestamp"])


print("Datasets loaded successfully!")

print("Total feature records:", len(features))

print("Total historical incidents:", len(events))


# STEP 3: Process each historical incident

for index, event in events.iterrows():

    start = event["start"]

    end = event["end"]

    incident_type = event["type"]

    # Find feature records belonging to this incident

    incident_features = features[
        (features["timestamp"] >= start) &
        (features["timestamp"] <= end)
    ]

    # Include all log records within the ending minute

    incident_logs = logs[
        (logs["timestamp"] >= start) &
        (logs["timestamp"] < end + pd.Timedelta(minutes=1))
    ]

    if incident_features.empty:
        print("Skipping incident:", index)
        continue

    # STEP 4: Extract important metrics

    total_requests = incident_features["request_count"].sum()

    avg_response = incident_features["avg_response_time"].mean()

    max_response = incident_features["max_response_time"].max()

    total_4xx = incident_features["error_4xx"].sum()

    total_5xx = incident_features["error_5xx"].sum()

    avg_error_rate = incident_features["error_rate"].mean()

    # Extract HTTP status code information

    status_counts = incident_logs["status"].value_counts().to_dict()

    # Find frequently accessed endpoints

    top_endpoints = incident_logs["endpoint"].value_counts().head(5)

    endpoint_info = "\n".join(
        [f"{name}: {count} requests"
         for name, count in top_endpoints.items()]
    )

    status_info = "\n".join(
        [f"HTTP {status}: {count} requests"
         for status, count in status_counts.items()]
    )

    # STEP 5: Create incident document

    incident_id = f"INC_{index + 1:03d}"

    document = f"""
Incident ID: {incident_id}

Incident Category: {incident_type}

Incident Start: {start}

Incident End: {end}

OBSERVED METRICS:

Total Requests: {total_requests}

Average Response Time: {avg_response:.4f} seconds

Maximum Response Time: {max_response:.4f} seconds

Total HTTP 4xx Errors: {total_4xx}

Total HTTP 5xx Errors: {total_5xx}

Average Error Rate: {avg_error_rate:.4f}

HTTP STATUS DISTRIBUTION:

{status_info}

MOST FREQUENT ENDPOINTS:

{endpoint_info}

EVIDENCE SOURCE:

Team-generated historical website log dataset.

NOTE:

This document records observed anomaly evidence.
The actual root cause has not been independently verified.
"""

    # STEP 6: Save document in knowledge_base

    file_path = KNOWLEDGE_DIR / f"{incident_id}.txt"

    file_path.write_text(document, encoding="utf-8")


print("\nIncident document generation completed!")

print("Documents created:", len(list(KNOWLEDGE_DIR.glob("*.txt"))))

print("Location:", KNOWLEDGE_DIR)