# EDA Report
## 1. Dataset Overview

The cleaned dataset contains **1085 records** and **6 columns**.
The data represents annual inflation rates obtained from the World Bank Consumer Price Index (CPI) indicator (**FP.CPI.TOTL.ZG**).
The dataset includes **222** countries across **5** years.

## 2. Data Quality

Several checks were performed to evaluate the quality of the cleaned dataset.
The analysis confirmed that:

- There are no missing values.
- There are no duplicate rows.
- There are no duplicate country-year records.
- All required text fields contain valid values.
- The year column is stored as integers.
- The inflation_rate column is stored as numeric values.


## 3. Numerical Analysis

The descriptive statistics showed the average, median, minimum, maximum, and standard deviation of inflation rates.
The analysis also identified:

- Countries with the highest inflation.
- Countries with the lowest inflation.
- Countries experiencing negative inflation (deflation).
- Average inflation for each available year.

The difference between the average and median inflation indicates that a small number of countries experienced unusually high inflation

## 4. Data Visualization

Several charts were created to better understand the dataset.
These included:

- Number of records by year.
- Distribution of inflation rates.
- Distribution excluding extreme values.
- Top 10 highest inflation observations.
- Average inflation by year.


## 5. Country Comparison

Inflation trends were compared for Rwanda, Kenya, Uganda, Tanzania, and Burundi.
The comparison showed that inflation patterns differed across countries.
Rwanda's inflation trend was also analyzed separately to identify its highest and lowest inflation years.
This comparison demonstrated that neighboring countries do not necessarily experience the same inflation patterns.

## 6. Conclusion

The exploratory data analysis provided a clear understanding of the inflation dataset before building machine learning models.
The dataset is clean, complete, and suitable for predictive analysis.
The analysis also identified variations in inflation across countries and years, highlighting the importance of using data-driven methods to study inflation trends.
The next phase of the project will use this cleaned dataset to train and evaluate machine learning models for inflation prediction.