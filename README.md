# Intelligent Fraud Detection System

Built a machine learning project to detect fraudulent credit card transactions using Python and XGBoost. Used a real-world credit card dataset to train and test the model. Created a FastAPI backend for fraud predictions and a Streamlit dashboard to enter transaction details and view prediction results.

## Technologies Used
- Python
- Pandas and NumPy
- Scikit-learn
- XGBoost
- FastAPI
- Streamlit
- PostgreSQL (not used in this version)

## Features
- Credit card fraud detection
- Data cleaning and preparation
- Machine learning model training
- Fraud probability prediction
- REST API using FastAPI
- Interactive Streamlit dashboard
- Transaction history

## Model Results
- ROC-AUC: 97.72%
- PR-AUC: 86.55%
- Fraud precision: 84%
- Fraud recall: 83%
- Fraud F1-score: 84%

## How to Run
1. Install dependencies: `pip install -r requirements.txt`
2. Download the Credit Card Fraud Detection dataset from Kaggle.
3. Place `creditcard.csv` inside `data/raw/`.
4. Prepare the data: `python -m src.prepare_data`
5. Train the model: `python -m src.train_model`
6. Start the API: `python -m uvicorn api.main:app --reload`
7. Start the dashboard: `python -m streamlit run dashboard/app.py`

## Dataset
Credit Card Fraud Detection dataset:
https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud

## Project Screenshots

### Fraud Detection Dashboard

![Fraud Detection Dashboard](screenshots/dashboard.png)