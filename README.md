# Clarity Assessment in Viva Answers Using Textual Content

This project focuses on analyzing and assessing the clarity of student viva answers
using machine learning and natural language processing techniques. The objective is
to evaluate how clearly a student explains a concept in a viva based on textual
responses, rather than relying solely on manual evaluation.

The work was carried out as part of an academic machine learning project and
emphasizes comparative analysis, methodological clarity, and interpretability.

---

## Problem Statement

Manual evaluation of viva answers is subjective and varies across evaluators.
This project explores whether machine learning models can assist in assessing
the clarity of student responses by learning patterns from textual data.

The goal is to classify and analyze viva answers based on clarity levels using
different embedding techniques and classifiers.

---

## Methodology

1. Text preprocessing and normalization  
2. Feature extraction using multiple embedding techniques  
3. Model training and evaluation  
4. Comparative analysis of embeddings  
5. Interpretation of results using performance metrics  

---

## Embedding Techniques Used

The project includes a comparative study of classical and transformer-based
text representations:

- GloVe
- BERT
- RoBERTa
- MPNet

Each embedding approach was evaluated using identical datasets and classification
pipelines to ensure fair comparison.

---

## Models and Experiments

Multiple machine learning models were trained using the extracted embeddings.
Class imbalance was addressed where required, and performance was evaluated using
accuracy, precision, recall, F1-score, and confusion matrices.

Several experimental iterations were conducted, and insights from earlier runs
were used to refine the final models.

---

## Project Structure

- `data/` – Processed datasets and embedding outputs  
- `notebooks/` – Jupyter notebooks for experiments and analysis  
- `src/` – Core scripts for embeddings, models, and utilities  
- `experiments/` – Intermediate and comparative experiment results  
- `plots/` – Visualizations and confusion matrices  
- `app/` – Application-level scripts (academic prototype)  
- `reports/` – Final IEEE-style project report  

---

## Academic Context

This project was completed as part of coursework and focuses on understanding
model behavior, comparative evaluation, and practical application of NLP
techniques rather than production deployment.

---

## Technologies Used

- Python  
- Scikit-learn  
- Transformer-based models (BERT, RoBERTa, MPNet)  
- Natural Language Processing  
- Jupyter Notebook  

---

## Author

Aditya Pavale, Pranav Sathwik

Computer Science Engineering  
Amrita Vishwa Vidyapeetham, Bengaluru
