# Global Inflation Analysis

## Project Overview

This project it analyzes and predicts global inflation using annual consumer price inflation data from the World Bank and it also demonstrates the complete data lifecycle by collecting raw data from the World Bank API, cleaning and validating the data, storing it in PostgreSQL, performing exploratory data analysis (EDA), training machine learning models, visualizing the results using Tableau and providing an AI assistant that answers questions using natural language

The dataset uses the World Bank indicator:

**`FP.CPI.TOTL.ZG` Inflation consumer prices (annual %)**

---

## Project Objectives

The project aims to:

- Extract inflation data automatically from the World Bank API
- Clean and validate the extracted data
- Store raw and cleaned data in PostgreSQL
- Perform exploratory data analysis (EDA)
- Train machine learning models to predict inflation
- Compare multiple machine learning models
- Visualize inflation data using Tableau
- Provide an AI assistant for natural-language queries
- Demonstrate a complete ETL pipeline

---

## Technologies Used

- Python
- Pandas
- Requests
- PostgreSQL
- Psycopg2
- Scikit-learn
- Joblib
- Pytest
- Tableau
- Groq API

---

## Project Structure

```text
BigData Final Project/
│
├── data/
│   ├── raw/
│   ├── cleaned/
│   └── tableau/
│
├── logs/
│   └── pipeline.log
│
├── models/
│   └── best_inflation_model.pkl
├── notebooks/
│   └── inflation_eda.ipynb
│   └── charts/
│   └── eda_report.md
├── src/
│   ├── extract.py
│   ├── transform.py
│   ├── load.py
│   ├── train_model.py
│   ├── config.py
│   ├── ai_assistant.py
│   └── main.py
│
├── tests/
│   ├── test_transform.py
│   └── test_ai_assistant.py
│
├── .env
├── .gitignore
├── requirements.txt
├── Data_dictionary.md
├── README.md
└── run_pipeline.py
```

---

## Dataset

**Source:** World Bank Open Data

**Indicator Code:** `FP.CPI.TOTL.ZG`

**Indicator Name:** Inflation, consumer prices (annual %)

The project retrieves the latest five years of inflation data for countries and regions available from the World Bank API from 2021 - 2025

---

## ETL Pipeline

The ETL pipeline consists of three stages:

### Extract
Downloads inflation data from the World Bank API and stores the raw JSON response.

### Transform
Cleans and validates the data by:
- Removing missing values
- Removing duplicate records
- Standardizing country codes
- Converting data types
- Exporting a cleaned CSV

### Load
Loads the cleaned data into PostgreSQL tables for analysis and machine learning.

---

## Machine Learning

Two regression models were trained and compared:

- Linear Regression
- Random Forest Regressor

The models were evaluated using:

- MAE (Mean Absolute Error)
- RMSE (Root Mean Squared Error)
- R² Score

The Random Forest model produced the best overall performance and was saved for future predictions

---

## Tableau Dashboard

The Tableau dashboard provides interactive visualizations including:

- Global Inflation Map
- Inflation Trend by Year
- Top Countries by Inflation
- Actual vs Predicted Inflation

**Tableau Public Dashboard:**

> *https://public.tableau.com/app/profile/mucyo.fabrice6453/viz/GlobalInflationAnalysisDashboard_17861128832420/GlobalInflationAnalysisDashboard?publish=yes*

---

## AI Assistant

The AI Assistant uses the Groq API to convert natural-language questions into SQL queries

Example:

**Question**

```text
Which country had the highest inflation in 2025?
```

**Answer**

```text
Iran, Islamic Rep had the highest inflation in 2025.
```

The assistant only executes safe `SELECT` queries against the `cleaned_inflation` table.

---

## Running the Project

Install the required packages:

```bash
pip install -r requirements.txt
```

Run the ETL pipeline:

```bash
python run_pipeline.py
```

Run the machine learning model:

```bash
python src/train_model.py
```

Run the AI Assistant:

```bash
python src/ai_assistant.py
```

---

