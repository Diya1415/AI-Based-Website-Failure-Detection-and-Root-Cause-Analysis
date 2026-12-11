# AI-Based Failure Detection and Root Cause Analysis for Web Applications

## Project Overview

This project focuses on developing an AI-based system for detecting failures and identifying possible root causes in web applications using historical server logs.

The system integrates multiple techniques:

- Machine Learning for anomaly detection.
- Event Correlation for connecting related events.
- Retrieval-Augmented Generation (RAG) for retrieving relevant historical incidents.
- Large Language Models (LLMs) for generating possible root causes and suggesting corrective actions.

The main objective is to build a specialised failure diagnosis pipeline that helps identify abnormal behaviour in web applications and provides evidence-based explanations.

## RAG Module – Project Contribution

This repository contains the RAG pipeline developed as part of the mini project.

The RAG module retrieves relevant historical incidents based on newly detected anomalies.

It performs the following operations:

1. Processes historical website log datasets.
2. Generates structured incident documents.
3. Converts incident documents into numerical embeddings.
4. Stores embeddings in a ChromaDB vector database.
5. Converts incoming anomaly descriptions into embeddings.
6. Performs similarity-based retrieval.
7. Returns relevant historical incidents as supporting evidence.

## RAG Architecture

```text
Historical Website Logs
          |
          v
   Data Processing
          |
          v
 Incident Generation
          |
          v
  Knowledge Base
  (134 Incidents)
          |
          v
 Embedding Generation
          |
          v
     ChromaDB
  Vector Database
          |
          |
 New Anomaly Query
          |
          v
   Query Embedding
          |
          v
 Similarity Search
          |
          v
Retrieved Historical
      Incidents
          |
          v
   LLM Integration
       (Planned)
          |
          v
 Root Cause Analysis
       (Planned)