import hashlib
import json
import logging

import psycopg2
from psycopg2.extras import Json, execute_batch

from src.config import (
    DB_HOST,
    DB_PORT,
    DB_NAME,
    DB_USER,
    DB_PASSWORD,
)


def get_database_connection():
    """
    Connect Python to PostgreSQL.
    """

    try:
        connection = psycopg2.connect(
            host=DB_HOST,
            port=DB_PORT,
            database=DB_NAME,
            user=DB_USER,
            password=DB_PASSWORD,
        )

        logging.info(
            "Connected to PostgreSQL successfully."
        )

        return connection

    except psycopg2.Error as error:
        logging.error(
            "PostgreSQL connection failed: %s",
            error,
        )

        return None


def create_tables(connection):
    """
    Create the raw and cleaned PostgreSQL tables.
    """

    if connection is None:
        logging.error(
            "Tables cannot be created without a database connection."
        )
        return False

    raw_table_query = """
        CREATE TABLE IF NOT EXISTS raw_inflation (
            id SERIAL PRIMARY KEY,
            record_hash VARCHAR(64) UNIQUE NOT NULL,
            raw_record JSONB NOT NULL,
            loaded_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );
    """

    cleaned_table_query = """
        CREATE TABLE IF NOT EXISTS cleaned_inflation (
            id SERIAL PRIMARY KEY,
            indicator_code VARCHAR(50) NOT NULL,
            indicator_name TEXT NOT NULL,
            country_code VARCHAR(10) NOT NULL,
            country_name VARCHAR(150) NOT NULL,
            year INTEGER NOT NULL,
            inflation_rate NUMERIC(12, 3) NOT NULL,
            loaded_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,

            CONSTRAINT unique_cleaned_record
            UNIQUE (
                indicator_code,
                country_code,
                year
            )
        );
    """

    try:
        with connection.cursor() as cursor:
            cursor.execute(raw_table_query)
            cursor.execute(cleaned_table_query)

        connection.commit()

        logging.info(
            "Raw and cleaned tables are ready."
        )

        return True

    except psycopg2.Error as error:
        connection.rollback()

        logging.error(
            "Table creation failed: %s",
            error,
        )

        return False


def create_record_hash(record):
    """
    Create a unique fingerprint for one raw record.
    """

    record_text = json.dumps(
        record,
        sort_keys=True,
    )

    record_hash = hashlib.sha256(
        record_text.encode("utf-8")
    ).hexdigest()

    return record_hash


def load_raw_data(connection, raw_data):
    """
    Load the original API records into raw_inflation.
    """

    if connection is None:
        logging.error(
            "Raw data cannot be loaded without a database connection."
        )
        return False

    if raw_data is None:
        logging.error(
            "No raw data was provided."
        )
        return False

    if not isinstance(raw_data, list) or len(raw_data) < 2:
        logging.error(
            "Raw data does not have the expected World Bank structure."
        )
        return False

    records = raw_data[1]

    if not records:
        logging.warning(
            "No raw records were available."
        )
        return False

    insert_query = """
        INSERT INTO raw_inflation (
            record_hash,
            raw_record
        )
        VALUES (
            %s,
            %s
        )
        ON CONFLICT (record_hash)
        DO NOTHING;
    """

    rows_to_insert = []

    for record in records:
        record_hash = create_record_hash(record)

        rows_to_insert.append(
            (
                record_hash,
                Json(record),
            )
        )

    try:
        with connection.cursor() as cursor:
            execute_batch(
                cursor,
                insert_query,
                rows_to_insert,
                page_size=100,
            )

        connection.commit()

        logging.info(
            "%s raw records processed.",
            len(rows_to_insert),
        )

        return True

    except psycopg2.Error as error:
        connection.rollback()

        logging.error(
            "Raw-data loading failed: %s",
            error,
        )

        return False


def load_cleaned_data(connection, dataframe):
    """
    Load cleaned records into cleaned_inflation.
    """

    if connection is None:
        logging.error(
            "Cleaned data cannot be loaded without a connection."
        )
        return False

    if dataframe is None:
        logging.error(
            "No cleaned DataFrame was provided."
        )
        return False

    if dataframe.empty:
        logging.error(
            "The cleaned DataFrame is empty."
        )
        return False

    insert_query = """
        INSERT INTO cleaned_inflation (
            indicator_code,
            indicator_name,
            country_code,
            country_name,
            year,
            inflation_rate
        )
        VALUES (
            %s,
            %s,
            %s,
            %s,
            %s,
            %s
        )
        ON CONFLICT (
            indicator_code,
            country_code,
            year
        )
        DO UPDATE SET
            indicator_name = EXCLUDED.indicator_name,
            country_name = EXCLUDED.country_name,
            inflation_rate = EXCLUDED.inflation_rate,
            loaded_at = CURRENT_TIMESTAMP;
    """

    rows_to_insert = []

    for _, row in dataframe.iterrows():
        rows_to_insert.append(
            (
                row["indicator_code"],
                row["indicator_name"],
                row["country_code"],
                row["country_name"],
                int(row["year"]),
                float(row["inflation_rate"]),
            )
        )

    try:
        with connection.cursor() as cursor:
            execute_batch(
                cursor,
                insert_query,
                rows_to_insert,
                page_size=100,
            )

        connection.commit()

        logging.info(
            "%s cleaned records processed.",
            len(rows_to_insert),
        )

        return True

    except psycopg2.Error as error:
        connection.rollback()

        logging.error(
            "Cleaned-data loading failed: %s",
            error,
        )

        return False


def count_table_rows(connection, table_name):
    """
    Count records in an allowed table.
    """

    allowed_tables = [
        "raw_inflation",
        "cleaned_inflation",
    ]

    if table_name not in allowed_tables:
        logging.error(
            "Table name is not allowed: %s",
            table_name,
        )
        return None

    query = f"SELECT COUNT(*) FROM {table_name};"

    try:
        with connection.cursor() as cursor:
            cursor.execute(query)
            result = cursor.fetchone()

        return result[0]

    except psycopg2.Error as error:
        logging.error(
            "Could not count rows in %s: %s",
            table_name,
            error,
        )

        return None


def close_database_connection(connection):
    """
    Close the PostgreSQL connection.
    """

    if connection is not None:
        connection.close()

        logging.info(
            "PostgreSQL connection closed."
        )