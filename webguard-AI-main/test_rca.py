from llm.root_cause_analysis import analyze_root_cause

sample_anomaly = {
    "timestamp": "2026-12-05 12:00:00",
    "endpoint": "/api/payment",
    "status_code": 500,
    "response_time": 8.5,
    "anomaly_score": -0.95,
    "is_anomaly": True
}

sample_incidents = [
    {
        "incident": "Database connection failure",
        "cause": "Database connection pool exhausted",
        "solution": "Increase connection pool and optimize database queries"
    }
]

result = analyze_root_cause(sample_anomaly, sample_incidents)

print("\\n===== AI ROOT CAUSE ANALYSIS =====\\n")
for key, value in result.items():
    print(f"{key}: {value}")
