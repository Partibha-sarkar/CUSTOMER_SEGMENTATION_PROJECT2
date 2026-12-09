# **END TO END MACHINE LEARNING PROJECT (CUSTOMER SEGMENTATION)**



An end-to-end Machine Learning project that analyzes e-commerce customer behaviour, identifies customer groups using unsupervised learning, and predicts customer segments using classification algorithms.

**Project Domain:** Machine Learning | Data Science | Customer Analytics  
**Language:** Python  
**Dataset:** Marketing Campaign Dataset  
**Final Clustering Algorithm:** K-Means  
**Number of Clusters:** 3  
**Deployment:** FastAPI + HTML, CSS, JavaScript

---

## 1. Project Overview

Customer Segmentation is a Machine Learning project designed to group customers based on their demographic information, purchasing behaviour, spending patterns, and engagement with marketing campaigns.

In traditional marketing, businesses often send the same offers and promotions to all customers. However, every customer has different interests, purchasing habits, and spending capacities.

This project uses Machine Learning techniques to identify groups of customers with similar characteristics.

The project follows two major approaches:

1. **Unsupervised Learning:** Uses clustering algorithms to discover different customer segments.
2. **Supervised Learning:** Uses classification algorithms to predict the cluster of new customers based on their input features.

The final model is integrated with a FastAPI application that allows users to enter customer information and receive a predicted customer segment.

---

## 2. Problem Statement

E-commerce businesses deal with a large number of customers having different purchasing behaviours and preferences.

Without proper customer segmentation, businesses may face difficulties in:

- Understanding customer purchasing patterns.
- Identifying high-value customers.
- Creating personalized marketing campaigns.
- Improving customer retention.
- Managing promotional offers effectively.

The objective of this project is to analyze customer data and divide customers into meaningful groups using Machine Learning techniques.

---

## 3. Project Objectives

- Perform Exploratory Data Analysis (EDA).
- Understand customer demographics and purchasing behaviour.
- Handle missing values, duplicates, and outliers.
- Perform feature engineering.
- Analyze multicollinearity between features.
- Apply feature scaling.
- Reduce dimensionality using PCA.
- Implement and compare different clustering algorithms.
- Identify three customer segments using K-Means.
- Train classification models to predict generated cluster labels.
- Deploy the prediction system using FastAPI.
- Develop an interactive frontend for customer prediction.

---

## 4. Key Features

- Complete Exploratory Data Analysis.
- Data preprocessing and feature engineering.
- Outlier detection and treatment.
- Multicollinearity analysis using VIF.
- Feature scaling using StandardScaler.
- Dimensionality reduction using PCA.
- Comparison of multiple clustering algorithms.
- Customer segmentation using K-Means.
- Classification model comparison.
- Logistic Regression model evaluation.
- Model serialization using Pickle.
- FastAPI-based prediction system.
- Interactive web interface.
- Customer segment prediction.

---

## 5. Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Data Manipulation | Pandas, NumPy |
| Data Visualization | Matplotlib, Seaborn |
| Machine Learning | Scikit-learn |
| Clustering | K-Means, Agglomerative, GMM, DBSCAN |
| Dimensionality Reduction | PCA |
| Backend | FastAPI |
| Server | Uvicorn |
| Data Validation | Pydantic |
| Database | MongoDB |
| Frontend | HTML, CSS, JavaScript |
| Development Environment | VS Code, Jupyter Notebook |
| Model Serialization | Pickle |

---

## 6. Project Structure

The project follows a modular architecture to maintain code readability, reusability, and scalability.

```text
CUSTOMER_SEGMENTATION/
│
├── app.py
├── upload_data.py
├── test_model.py
├── requirements.txt
├── setup.py
├── README.md
│
├── config/
│   ├── model.yaml
│   ├── schema.yaml
│   └── prediction_schema.yaml
│
├── artifacts/
│   ├── data.csv
│   ├── train.csv
│   ├── test.csv
│   └── models/
│
├── frontend/
│   └── index.html
│
├── notebook/
│   ├── EDA.ipynb
│   ├── Model_Building.ipynb
│   │
│   ├── Data/
│   │   ├── final_data.csv
│   │   └── scaled_data.csv
│   │
│   └── models/
│       └── Saved model files
│
└── src/
    │
    ├── components/
    ├── configuration/
    ├── constant/
    ├── data_access/
    ├── entity/
    ├── exception/
    ├── logger/
    ├── ml/
    ├── pipeline/
    └── utils/