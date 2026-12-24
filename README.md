# 🛍️ Customer Segmentation Using Machine Learning

### An End-to-End Machine Learning Project | Unsupervised Learning | PCA | K-Means | MongoDB | FastAPI

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.11-blue?logo=python" />
  <img src="https://img.shields.io/badge/Machine%20Learning-Scikit--Learn-orange?logo=scikitlearn" />
  <img src="https://img.shields.io/badge/Database-MongoDB-green?logo=mongodb" />
  <img src="https://img.shields.io/badge/API-FastAPI-009688?logo=fastapi" />
  <img src="https://img.shields.io/badge/Deployment-Ready-success" />
  <img src="https://img.shields.io/badge/Project-End--to--End-purple" />
</p>

---

## 📌 Project Overview

Customer Segmentation is an end-to-end Machine Learning project that focuses on identifying different groups of customers based on their purchasing behavior, demographics, and shopping patterns.

The project uses **Unsupervised Machine Learning**, particularly the K-Means Clustering algorithm, to divide customers into meaningful segments without requiring predefined target labels.

The objective is to help businesses understand their customers better, identify valuable customer groups, and make data-driven marketing decisions.

The complete solution covers the entire Machine Learning lifecycle, starting from data collection and exploratory data analysis to preprocessing, dimensionality reduction, clustering, model development, database integration, API development, and frontend integration.

### 🎯 Key Objectives

- Identify meaningful customer segments using purchasing behavior.
- Understand customer demographics and spending patterns.
- Perform exploratory data analysis to discover hidden patterns.
- Apply dimensionality reduction using PCA.
- Implement K-Means clustering for customer segmentation.
- Store and manage customer data using MongoDB.
- Develop an end-to-end prediction pipeline.
- Build a REST API using FastAPI.
- Create an interactive frontend for customer predictions.

---

## 🖥️ Project Demo

### Application Preview

<!-- Add your application screenshot here -->

<p align="center">
  <img src="images/homepage.png" width="850" alt="Customer Segmentation Application"/>
</p>

### Prediction Interface

<p align="center">
  <img src="images/prediction.png" width="850" alt="Customer Segmentation Prediction"/>
</p>

### Prediction Results

<p align="center">
  <img src="images/results.png" width="850" alt="Customer Segmentation Results"/>
</p>

> Note: Upload your actual application screenshots into an `images` folder in your GitHub repository and use the same filenames.

---

## ⚙️ Complete Project Workflow

The project follows a structured end-to-end Machine Learning workflow.

```mermaid
flowchart TD
    A[Customer Marketing Dataset] --> B[MongoDB Integration]
    B --> C[Data Loading]
    C --> D[Exploratory Data Analysis]
    D --> E[Data Cleaning]
    E --> F[Feature Engineering]
    F --> G[Data Preprocessing]
    G --> H[Feature Scaling]
    H --> I[PCA Dimensionality Reduction]
    I --> J[K-Means Clustering]
    J --> K[Cluster Analysis]
    K --> L[Customer Segment Mapping]
    L --> M[Trained Model Artifacts]
    M --> N[Prediction Pipeline]
    N --> O[FastAPI Backend]
    O --> P[Frontend Interface]
    P --> Q[Customer Segment Prediction]
```

### 🔄 Workflow Explanation

**1. Data Collection**

The project uses a marketing campaign dataset containing customer demographic information, purchasing history, and shopping behavior.

**2. Database Integration**

MongoDB is used to store and manage the raw customer dataset.

**3. Exploratory Data Analysis (EDA)**

EDA is performed to understand the dataset, identify distributions, analyze relationships between features, and discover customer purchasing patterns.

**4. Data Cleaning**

The dataset is examined for missing values, duplicate records, inconsistent values, and potential data quality issues.

**5. Feature Engineering**

Relevant customer features are selected and transformed to prepare the dataset for Machine Learning.

**6. Data Preprocessing**

The preprocessing pipeline handles missing values, outliers, and feature scaling.

**7. Dimensionality Reduction**

Principal Component Analysis (PCA) is applied to reduce the dimensionality of the dataset while retaining important information.

**8. Model Building**

K-Means clustering is implemented to divide customers into three different segments.

**9. Cluster Interpretation**

The resulting clusters are analyzed and mapped into meaningful customer categories.

**10. Model Saving**

The trained model components and preprocessing objects are saved as artifacts for future predictions.

**11. Prediction Pipeline**

A reusable prediction pipeline loads the saved model and processes new customer information.

**12. API Development**

FastAPI provides REST API endpoints to receive customer information and return segmentation predictions.

**13. Frontend Integration**

An HTML-based frontend allows users to enter customer details and obtain their predicted customer segment.

---

## 📂 Dataset Description

The project uses the **Marketing Campaign Dataset** (`marketing_campaign.csv`).

The dataset contains customer information related to demographics, purchasing behavior, and marketing campaign interactions.

### Important Features

| Feature | Description |
|---|---|
| Age | Customer's age |
| Education | Customer's education level |
| Marital_Status | Customer's marital status |
| Parental_Status | Customer's parental status |
| Child_Number | Number of children |
| Income | Customer's annual income |
| Days_As_Customer | Duration of customer relationship |
| Recency | Days since the last purchase |
| Wines | Spending on wine products |
| Fruits | Spending on fruit products |
| Meat | Spending on meat products |
| Fish | Spending on fish products |
| Sweets | Spending on sweet products |
| Gold | Spending on gold products |
| Web | Number of web purchases |
| Catalog | Number of catalog purchases |
| Store | Number of store purchases |
| Discount_Purchases | Purchases made using discounts |
| Total_Promo | Total promotional purchases |
| NumWebVisitsMonth | Monthly website visits |
| Total_Spent | Total customer spending |

These features help identify similarities and differences between customers.

---

## 📊 Exploratory Data Analysis (EDA)

Exploratory Data Analysis is performed to understand customer behavior and identify patterns before applying clustering algorithms.

The analysis includes:

- Dataset structure and statistical summaries.
- Missing value analysis.
- Duplicate record analysis.
- Univariate analysis.
- Bivariate analysis.
- Customer demographic analysis.
- Income distribution.
- Purchasing behavior analysis.
- Spending patterns across product categories.
- Correlation analysis.
- Outlier detection.
- Data visualization.

### Visualization Libraries

- Matplotlib
- Seaborn
- Pandas

<!-- Add EDA screenshots here -->

<p align="center">
  <img src="images/eda.png" width="850" alt="Exploratory Data Analysis"/>
</p>

---

## 🧹 Data Preprocessing

Data preprocessing is an important part of this project because clustering algorithms are sensitive to feature scales and outliers.

The preprocessing workflow includes:

### 1. Missing Value Handling

Missing values are handled using an imputation strategy.

### 2. Outlier Treatment

Outlier handling is incorporated into the preprocessing pipeline to reduce the impact of extreme values.

### 3. Feature Transformation

Power transformation is applied to improve the distribution of selected features.

### 4. Feature Scaling

StandardScaler is used to standardize numerical features so that variables with larger scales do not dominate the clustering process.

### 5. Pipeline Integration

Scikit-learn Pipeline and ColumnTransformer are used to organize preprocessing operations into a reusable workflow.

---

## 📉 Dimensionality Reduction Using PCA

Principal Component Analysis (PCA) is used to reduce the number of dimensions while preserving important information from the original dataset.

The project explores different numbers of principal components.

| PCA Components | Explained Variance |
|---|---|
| 2 Components | Approximately 50.30% |
| 17 Components | Approximately 98.14% |

The 17-component representation retains approximately 98.14% of the total variance.

PCA helps reduce dimensionality and makes the dataset more manageable for clustering.

---

## 🤖 Machine Learning Model: K-Means Clustering

The project uses the **K-Means Clustering Algorithm**, an unsupervised Machine Learning algorithm.

K-Means groups customers into clusters based on similarities in their feature values.

### Model Configuration

| Parameter | Value |
|---|---|
| Algorithm | K-Means Clustering |
| Number of Clusters | 3 |
| Random State | 42 |
| N Init | 10 |
| Dimensionality Reduction | PCA |

### Customer Segments

The three resulting clusters are mapped into meaningful customer categories.

| Cluster | Customer Category | Interpretation |
|---|---|---|
| Cluster 0 | Premium Customers | Customers with relatively higher spending and valuable purchasing behavior |
| Cluster 1 | Budget Customers | Customers with relatively lower spending and budget-oriented purchasing behavior |
| Cluster 2 | Regular Customers | Customers with relatively moderate and consistent purchasing behavior |

These labels are assigned after analyzing the characteristics of the generated clusters.

**Important:** K-Means generates numerical cluster labels. The business categories are assigned through cluster interpretation and mapping.

---

## 🗄️ MongoDB Integration

MongoDB is integrated into the project for storing and managing customer data.

### Database Configuration

| Component | Name |
|---|---|
| Database | Customer_Segmentation |
| Collection | marketing_campaign_raw_clean |
| Database | MongoDB |

### Data Upload Workflow

1. Load MongoDB connection credentials from environment variables.
2. Establish a connection using PyMongo.
3. Verify the connection using a ping command.
4. Read the marketing campaign CSV dataset.
5. Convert DataFrame records into dictionaries.
6. Insert customer records into MongoDB.
7. Verify the total number of inserted documents.

MongoDB integration makes customer data management easier and provides a database-backed component to the project.

---

## 🔄 End-to-End Machine Learning Pipeline

The project implements a modular prediction pipeline to make predictions using the trained clustering model.

The pipeline is designed to separate different stages of the Machine Learning lifecycle.

### Pipeline Components

- Data Ingestion
- Data Validation
- Data Transformation
- Model Training
- Model Evaluation
- Model Artifact Management
- Prediction Pipeline

### Prediction Workflow

```mermaid
flowchart TD
    A[New Customer Input] --> B[FastAPI Request]
    B --> C[Pydantic Validation]
    C --> D[Prediction Pipeline]
    D --> E[Load Trained Model Bundle]
    E --> F[Data Preprocessing]
    F --> G[PCA Transformation]
    G --> H[K-Means Prediction]
    H --> I[Cluster Mapping]
    I --> J[Customer Category]
    J --> K[JSON Response]
    K --> L[Frontend Display]
```

The prediction pipeline reuses the trained preprocessing and clustering components instead of training the model again for every prediction request.

---

## 🚀 FastAPI Backend

FastAPI is used to develop the backend REST API.

The backend receives customer information, validates the input, executes the prediction pipeline, and returns the predicted customer segment.

### API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | Displays the frontend application |
| GET | `/status` | Checks API and model loading status |
| POST | `/predict` | Predicts the customer segment |

### Prediction API

**Endpoint:**

```http
POST /predict
```

The API accepts customer information in JSON format.

**Example Response:**

```json
{
  "success": true,
  "cluster": 0,
  "category": "Premium",
  "message": "Customer belongs to Premium segment"
}
```

The actual response depends on the customer's input features and the trained model.

### API Documentation

FastAPI automatically generates interactive API documentation.

After starting the application, access:

```text
http://127.0.0.1:8000/docs
```

---

## 🎨 Frontend

The project includes an HTML-based frontend connected to the FastAPI backend.

Users can enter customer information through the application interface and receive predictions without directly interacting with Python code.

### Frontend Features

- User-friendly interface.
- Customer information input form.
- Backend API integration.
- Real-time prediction requests.
- Display of predicted cluster.
- Display of customer category.
- Prediction response handling.

---

## 🛠️ Technologies & Tools Used

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Data Manipulation | Pandas, NumPy |
| Data Visualization | Matplotlib, Seaborn |
| Machine Learning | Scikit-learn |
| Clustering | K-Means |
| Dimensionality Reduction | PCA |
| Data Preprocessing | StandardScaler, PowerTransformer, Imputation |
| Machine Learning Architecture | Pipeline, ColumnTransformer |
| Database | MongoDB |
| Database Connectivity | PyMongo |
| Backend Development | FastAPI |
| API Server | Uvicorn |
| Data Validation | Pydantic |
| Environment Management | Python-dotenv |
| Frontend | HTML, CSS, JavaScript |
| Package Management | pip |
| Project Packaging | Setuptools |
| Development Environment | Jupyter Notebook, VS Code |

---

## 📁 Project Structure

```text
CUSTOMER_SEGMENTATION/
│
├── notebook/
│   ├── Data/
│   │   └── marketing_campaign.csv
│   │
│   ├── EDA.ipynb
│   └── Model_Building.ipynb
│
├── src/
│   │
│   ├── components/
│   │   ├── data_ingestion.py
│   │   ├── data_validation.py
│   │   ├── data_transformation.py
│   │   ├── model_trainer.py
│   │   └── model_evaluation.py
│   │
│   ├── pipeline/
│   │   └── predict_pipeline.py
│   │
│   ├── configuration/
│   │   └── mongodb_connection.py
│   │
│   ├── utils/
│   │   └── ...
│   │
│   ├── exception.py
│   └── logger.py
│
├── frontend/
│   └── index.html
│
├── artifacts/
│   └── ...
│
├── app.py
├── upload_data.py
├── test_model.py
├── setup.py
├── requirements.txt
├── .env
├── .gitignore
└── README.md
```

*Note: This is the intended logical project structure. Adjust filenames and folders to match the actual contents of your repository.*

---

## ⚡ Installation & Setup

Follow these steps to run the project locally.

### 1. Clone the Repository

```bash
git clone https://github.com/YOUR_USERNAME/YOUR_REPOSITORY.git
```

### 2. Navigate to the Project Directory

```bash
cd CUSTOMER_SEGMENTATION
```

### 3. Create a Virtual Environment

```bash
python -m venv venv
```

### 4. Activate Virtual Environment

**Windows:**

```bash
venv\Scripts\activate
```

### 5. Install Dependencies

```bash
pip install -r requirements.txt
```

### 6. Configure Environment Variables

Create a `.env` file in the root directory.

```env
MONGO_URI=your_mongodb_connection_string
```

Replace the placeholder with your actual MongoDB connection string.

Never upload your real database credentials or `.env` file to GitHub.

### 7. Upload Dataset to MongoDB

```bash
python upload_data.py
```

This script connects to MongoDB, reads the customer dataset, and uploads the records into the configured collection.

### 8. Test the Trained Model

```bash
python test_model.py
```

This script loads the trained model bundle and checks the preprocessing component, PCA configuration, K-Means clusters, feature count, and cluster mapping.

### 9. Run the FastAPI Application

```bash
uvicorn app:app --reload
```

### 10. Open the Application

Frontend:

```text
http://127.0.0.1:8000/
```

API Documentation:

```text
http://127.0.0.1:8000/docs
```

---

## 📦 Requirements

The project uses the following major dependencies:

```text
numpy
pandas
scikit-learn
scipy
matplotlib
seaborn
pymongo
python-dotenv
dnspython
fastapi
uvicorn
pydantic
python-multipart
```

Install all dependencies using:

```bash
pip install -r requirements.txt
```

---

## 🔍 Key Highlights

- End-to-end Unsupervised Machine Learning implementation.
- Customer segmentation using K-Means clustering.
- Dimensionality reduction using PCA.
- Comprehensive exploratory data analysis.
- Modular data preprocessing pipeline.
- Reusable model artifacts.
- MongoDB database integration.
- REST API development using FastAPI.
- Pydantic-based input validation.
- HTML frontend integration.
- Structured and reusable prediction workflow.

---

## 🔮 Future Improvements

Some possible improvements for the project include:

- Deploying the application on a cloud platform.
- Implementing automated model retraining.
- Adding customer segmentation visualizations to the frontend.
- Integrating model monitoring.
- Implementing experiment tracking using MLflow.
- Adding Docker containerization.
- Building a more advanced interactive dashboard.
- Implementing automated data and model validation.

---

## 👩‍💻 Author

**Pratibha Sarkar**

Machine Learning | Artificial Intelligence | Data Science

### Connect With Me

<p>
  <a href="https://github.com/Partibha-sarkar">
    <img src="https://img.shields.io/badge/GitHub-Profile-black?logo=github"/>
  </a>
  <a href="https://www.linkedin.com/">
    <img src="https://img.shields.io/badge/LinkedIn-Connect-blue?logo=linkedin"/>
  </a>
</p>

---

## ⭐ Support

If you find this project interesting or useful, consider giving this repository a ⭐ on GitHub!

Thank you for visiting my project!