# 🛡️ Fraud Detection System for E-commerce & Banking

## Project Overview
Advanced fraud detection system for Adey Innovations Inc.

## Setup Instructions

### 1. Create virtual environment
\\\ash
python -m venv venv
venv\Scripts\activate
\\\

### 2. Install dependencies
\\\ash
pip install -r requirements.txt
\\\

### 3. Download datasets
Place the following files in \data/raw/\:
- Fraud_Data.csv
- IpAddress_to_Country.csv
- creditcard.csv

## Project Structure
- \
otebooks/\ - Jupyter notebooks for EDA, modeling, and SHAP analysis
- \src/\ - Reusable Python modules
- \data/\ - Raw and processed datasets (gitignored)
- \models/\ - Saved model artifacts
