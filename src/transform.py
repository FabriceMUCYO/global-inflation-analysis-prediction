import json
import logging
import os

import pandas as pd


CLEANED_CSV_FILE = "data/cleaned/inflation_cleaned.csv"
RAW_JSON_FILE = "data/raw/inflation_data.json"


def transform_data(raw_data):
    """
    Convert raw World Bank inflation data into a clean DataFrame.
    """

    # Check whether raw data was provided
    if raw_data is None:
        logging.error(
            "No raw data was provided for transformation."
        )
        return None

    # World Bank response should be a list
    if not isinstance(raw_data, list):
        logging.error(
            "Raw data is not in the expected list format."
        )
        return None

    # World Bank response normally contains metadata and records
    if len(raw_data) < 2:
        logging.error(
            "Raw data does not contain inflation records."
        )
        return None

    records = raw_data[1]

    # Check whether records exist
    if not records:
        logging.warning(
            "The raw data contains no inflation records."
        )
        return None

    cleaned_rows = []

    # Read one API record at a time
    for record in records:

        cleaned_row = {
            "indicator_code": (
                record.get("indicator", {}).get("id")
            ),

            "indicator_name": (
                record.get("indicator", {}).get("value")
            ),

            "country_code": record.get(
                "countryiso3code"
            ),

            "country_name": (
                record.get("country", {}).get("value")
            ),

            "year": record.get("date"),

            "inflation_rate": record.get("value"),
        }

        cleaned_rows.append(cleaned_row)

    # Convert the list of dictionaries into a DataFrame
    dataframe = pd.DataFrame(cleaned_rows)

    logging.info(
        "Created DataFrame with %s raw rows.",
        len(dataframe),
    )

    # Convert year into a number
    dataframe["year"] = pd.to_numeric(
        dataframe["year"],
        errors="coerce",
    )

    # Convert inflation rate into a number
    dataframe["inflation_rate"] = pd.to_numeric(
        dataframe["inflation_rate"],
        errors="coerce",
    )

    # Count missing values before cleaning
    missing_values = dataframe.isnull().sum()

    logging.info(
        "Missing values before cleaning: %s",
        missing_values.to_dict(),
    )

    # Save the number of rows before removing missing values
    rows_before_missing_cleanup = len(dataframe)

    # Remove rows missing important values
    dataframe = dataframe.dropna(
        subset=[
            "indicator_code",
            "indicator_name",
            "country_code",
            "country_name",
            "year",
            "inflation_rate",
        ]
    )

    removed_missing_rows = (
        rows_before_missing_cleanup - len(dataframe)
    )

    if removed_missing_rows > 0:
        logging.warning(
            "%s rows removed because required values were missing.",
            removed_missing_rows,
        )

    # Find country codes that are empty or contain only spaces
    blank_country_codes = (
        dataframe["country_code"]
        .astype(str)
        .str.strip()
        .eq("")
    )

    blank_country_code_count = blank_country_codes.sum()

    if blank_country_code_count > 0:
        logging.warning(
            "%s rows removed because country codes were blank.",
            blank_country_code_count,
        )

    # Keep only rows whose country code is not blank
    dataframe = dataframe[
        ~blank_country_codes
    ]

    # Remove extra spaces from text columns
    dataframe["indicator_code"] = (
        dataframe["indicator_code"]
        .astype(str)
        .str.strip()
    )

    dataframe["indicator_name"] = (
        dataframe["indicator_name"]
        .astype(str)
        .str.strip()
    )

    dataframe["country_code"] = (
        dataframe["country_code"]
        .astype(str)
        .str.strip()
        .str.upper()
    )

    dataframe["country_name"] = (
        dataframe["country_name"]
        .astype(str)
        .str.strip()
    )

    # Count duplicate records
    duplicate_count = dataframe.duplicated(
        subset=[
            "country_code",
            "year",
            "indicator_code",
        ]
    ).sum()

    if duplicate_count > 0:
        logging.warning(
            "%s duplicate records found.",
            duplicate_count,
        )

# Remove duplicate records
    dataframe = dataframe.drop_duplicates(
        subset=[
            "country_code",
            "year",
            "indicator_code",
        ]
    )

    # Convert year from decimal format to integer
    dataframe["year"] = dataframe[
        "year"
    ].astype(int)

    # Round inflation rate to three decimal places
    dataframe["inflation_rate"] = dataframe[
        "inflation_rate"
    ].round(3)

    # Sort records by country and year
    dataframe = dataframe.sort_values(
        by=[
            "country_name",
            "year",
        ],
        ascending=[
            True,
            True,
        ],
    )

    # Reset row numbers after cleaning
    dataframe = dataframe.reset_index(
        drop=True
    )

    logging.info(
        "Transformation completed with %s clean rows.",
        len(dataframe),
    )

    return dataframe


def validate_data(dataframe):
    """
    Check whether the transformed data is valid.
    """

    # Check whether transformation returned data
    if dataframe is None:
        logging.error(
            "Validation failed because the DataFrame is None."
        )
        return False

    # Check whether the DataFrame contains rows
    if dataframe.empty:
        logging.error(
            "Validation failed because the DataFrame is empty."
        )
        return False

    required_columns = [
        "indicator_code",
        "indicator_name",
        "country_code",
        "country_name",
        "year",
        "inflation_rate",
    ]

    # Check whether every required column exists
    for column in required_columns:

        if column not in dataframe.columns:
            logging.error(
                "Required column is missing: %s",
                column,
            )
            return False

    # Count remaining missing values
    missing_required_values = dataframe[
        required_columns
    ].isnull().sum().sum()

    if missing_required_values > 0:
        logging.error(
            "%s missing required values remain.",
            missing_required_values,
        )
        return False

    # Check whether year is an integer column
    if not pd.api.types.is_integer_dtype(
        dataframe["year"]
    ):
        logging.error(
            "The year column is not stored as an integer."
        )
        return False

    # Check whether inflation rate is numeric
    if not pd.api.types.is_numeric_dtype(
        dataframe["inflation_rate"]
    ):
        logging.error(
            "The inflation_rate column is not numeric."
        )
        return False

    # Check for years earlier than expected
    invalid_old_years = (
        dataframe["year"] < 1960
    ).sum()

    if invalid_old_years > 0:
        logging.error(
            "%s records contain a year earlier than 1960.",
            invalid_old_years,
        )
        return False

    # Check for unrealistic future years
    invalid_future_years = (
        dataframe["year"] > 2100
    ).sum()

    if invalid_future_years > 0:
        logging.error(
            "%s records contain an unrealistic future year.",
            invalid_future_years,
        )
        return False

    # Check for blank country codes
    blank_country_codes = (
        dataframe["country_code"]
        .astype(str)
        .str.strip()
        .eq("")
        .sum()
    )

    if blank_country_codes > 0:
        logging.error(
            "%s blank country codes were found.",
            blank_country_codes,
        )
        return False

    # Check for blank country names
    blank_country_names = (
        dataframe["country_name"]
        .astype(str)
        .str.strip()
        .eq("")
        .sum()
    )

    if blank_country_names > 0:
        logging.error(
            "%s blank country names were found.",
            blank_country_names,
        )
        return False

    # Check whether duplicates remain
    duplicate_count = dataframe.duplicated(
        subset=[
            "country_code",
            "year",
            "indicator_code",
        ]
    ).sum()

    if duplicate_count > 0:
        logging.error(
            "%s duplicate records remain after cleaning.",
            duplicate_count,
        )
        return False

    logging.info(
        "Data validation passed successfully."
    )

    return True


def export_cleaned_csv(dataframe):
    """
    Export cleaned data to CSV for inspection and Tableau.
    """

    if dataframe is None:
        logging.error(
            "Cleaned CSV was not exported because DataFrame is None."
        )
        return False

    if dataframe.empty:
        logging.error(
            "Cleaned CSV was not exported because DataFrame is empty."
        )
        return False

    # Create the cleaned-data folder if it does not exist
    os.makedirs(
        "data/cleaned",
        exist_ok=True,
    )

    # Export the cleaned DataFrame
    dataframe.to_csv(
        CLEANED_CSV_FILE,
        index=False,
    )

    logging.info(
        "Cleaned data exported to %s.",
        CLEANED_CSV_FILE,
    )

    return True

