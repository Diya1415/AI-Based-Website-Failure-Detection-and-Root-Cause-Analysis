# WebGuard AI – AI-Based Website Failure Detection and Root Cause Analysis

## 1. Project Overview

WebGuard AI is an AI-powered website monitoring and failure detection system designed to identify abnormal website behaviour and analyse its probable root causes using Machine Learning, Retrieval-Augmented Generation (RAG), and Large Language Models (LLMs).

Traditional website monitoring systems often require developers to manually inspect logs to identify failures. WebGuard AI aims to simplify this process by combining automated anomaly detection with intelligent incident retrieval and AI-powered root cause analysis.

The system detects unusual website activity, retrieves relevant historical incidents, and generates explanations along with recommended corrective actions through an interactive Streamlit dashboard.

## 2. Key Objectives

- Monitor website activity and collect application logs.
- Detect abnormal website behaviour using Machine Learning.
- Identify probable causes of detected anomalies.
- Retrieve similar historical incidents using RAG.
- Generate AI-powered explanations and recommended solutions.
- Provide an interactive dashboard for website monitoring and analysis.

## 3. System Architecture

The project follows a modular pipeline consisting of the following components:

1. **Website Activity Generation:** A Flask-based dummy website generates normal and abnormal website activity.
2. **Log Collection:** Captures website logs containing timestamps, IP addresses, HTTP methods, endpoints, status codes, and response times.
3. **Log Preprocessing:** Cleans and transforms collected logs into structured data for analysis.
4. **Machine Learning – Isolation Forest:** Analyses website activity and identifies anomalies using an Isolation Forest model.
5. **RAG Pipeline – ChromaDB:** Retrieves relevant historical incidents from a knowledge base using semantic similarity search.
6. **LLM Integration – Ollama:** Analyses ML-detected anomalies along with supporting log evidence and retrieved historical incidents to generate probable root causes and recommended actions.
7. **Streamlit Dashboard:** Presents website logs, anomaly detection results, incident information, and AI-generated root cause analysis.

## 4. Technologies Used

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Backend / Website Simulation | Flask |
| Frontend / Dashboard | Streamlit |
| Data Processing | Pandas |
| Machine Learning | Scikit-learn, Isolation Forest |
| Retrieval-Augmented Generation | RAG |
| Vector Database | ChromaDB |
| Embedding Model | Sentence Transformers |
| Large Language Model | Llama 3.2 (1B) |
| Local LLM Runtime | Ollama |
| Data Storage | CSV, JSON |

## 5. Project Structure

```text
WebGuard-AI/
│
├── dashboard/
│   └── streamlit_app.py
│
├── ML/
│   └── outputs/
│       ├── final_confusion_matrix.png
│       ├── final_ml_predictions.csv
│       ├── saved_model_evaluation.csv
│       └── validation_comparison.csv
│
├── rag/
│   ├── knowledge_base/
│   ├── chroma_db/
│   ├── build_database.py
│   ├── generate_incidents.py
│   ├── retrieve.py
│   └── README.md
│
├── llm/
│   ├── __init__.py
│   ├── llm_config.py
│   └── root_cause_analysis.py
│
├── data/
│   ├── parsed_logs.csv
│   ├── final_ml_predictions.csv
│   └── sample_incidents.json
│
├── requirements.txt
├── .gitignore
└── README.md
```

## 6. Setup and Installation

### Prerequisites

- Python 3.10 or later
- Git
- Ollama
- Sufficient system memory to run the selected local LLM

### Step 1: Clone the Repository

```powershell
git clone https://github.com/DishaRaikar15/webguard-AI.git
cd webguard-AI
```

### Step 2: Create a Virtual Environment

```powershell
python -m venv .venv
```

Activate the environment:

```powershell
.\.venv\Scripts\Activate.ps1
```

### Step 3: Install Dependencies

```powershell
pip install -r requirements.txt
```

### Step 4: Set Up Ollama

Install Ollama and download the Llama 3.2 1B model:

```powershell
ollama pull llama3.2:1b
```

Ensure the Ollama service is running before using the AI root cause analysis functionality.

### Step 5: Run the Streamlit Dashboard

From the project root directory, execute:

```powershell
streamlit run dashboard/streamlit_app.py
```

The dashboard will open in your default browser.

## 7. Dashboard Features

### Overview
Provides a summary of website monitoring activity and important statistics.

### Live Logs
Displays collected website logs, including request details, HTTP status codes, endpoints, and response times.

### Anomaly Detection
Displays abnormal website activity identified through the Machine Learning anomaly detection pipeline.

### AI Root Cause Analysis
Combines ML-detected anomalies, supporting log evidence, RAG-retrieved historical incidents, and LLM analysis to identify probable root causes and recommend corrective actions.

### Incident History
Provides access to historical incident information used to support anomaly investigation.

## 8. Integration and Workflow

WebGuard AI integrates Machine Learning, RAG, and LLM technologies into a unified website monitoring and analysis workflow.

- **ML Integration:** Uses Isolation Forest predictions to identify abnormal website behaviour.
- **RAG Integration:** Uses ChromaDB and Sentence Transformers to retrieve similar historical incidents.
- **LLM Integration:** Uses Ollama and Llama 3.2 to analyse anomalies and generate structured root cause explanations.
- **Dashboard Integration:** Connects the components through Streamlit to provide an interactive monitoring and analysis interface.

## 9. Team Contributions

The WebGuard AI project was developed collaboratively, with each team member contributing to a specialised component of the system.

| Team Member | Role & Responsibilities |
|---|---|
| **Disha Raikar** | **LLM Integration & Root Cause Analysis:** Integrated the Large Language Model to analyse ML-detected anomalies, interpret supporting evidence, identify probable root causes, and generate actionable recommendations. |
| **Diya Kamadoli** | **Machine Learning & Anomaly Detection:** Developed the Isolation Forest-based Machine Learning component to identify abnormal website behaviour. |
| **Bhumika Dalabhanjan** | **RAG Pipeline Development:** Implemented the Retrieval-Augmented Generation pipeline for semantic retrieval of relevant historical incidents using ChromaDB and Sentence Transformers. |
| **Ekta Singh** | **Log Generation & Dashboard Frontend Development:** Created website activity logs for monitoring and analysis and designed and developed the Streamlit dashboard to visualise logs, anomalies, and analysis results. |

## 10. Expected Outcome

WebGuard AI aims to provide an intelligent and integrated approach to website failure detection and root cause analysis.

By combining Machine Learning-based anomaly detection, historical incident retrieval, and LLM-powered explanations, the system helps developers investigate website issues more efficiently and make informed decisions about corrective actions.

---

**WebGuard AI – Detecting failures, understanding causes, and enabling smarter website monitoring.**
