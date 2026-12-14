# Employee Policy Assistant Using Retrieval-Augmented Generation (RAG)

## Project Overview
This project evaluates three approaches for answering employee policy questions:

1. Small LLM without RAG
2. Small LLM with RAG
3. Large LLM without RAG

The assistant uses synthetic employee policy documents from Apex Technologies Pvt. Ltd.
The RAG system retrieves relevant policy chunks and generates grounded responses.

## Project Structure

- Employee_Policy_Assistant_RAG.ipynb — Main project notebook
- knowledge_base/ — 12 synthetic employee policy documents
- evaluation/ — Development and held-out evaluation datasets
- vector_store/ — FAISS index, chunk metadata and embedding configuration
- outputs/ — Model responses, evaluation results, configurations and reports
- Final_Project_Report.pdf — Final project report
- Final_Project_Report.md — Editable Markdown report

## Evaluation
- 12 development questions
- 45 held-out test questions
- 3 model configurations
- 135 held-out model responses
- Retrieval Recall@3: 95% on 40 answerable test questions

## Important Evaluation Note
Semantic similarity and heuristic abstention scores are automated evaluation measures.
They should not be interpreted as human-verified factual accuracy.
Human evaluation was performed on the development set.

## Reproducibility
Open the notebook in Google Colab and execute the cells in order.
The notebook uses Google Drive for project storage.
