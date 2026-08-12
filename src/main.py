import logging

from src.extract import (
    extract_data,
    load_backup_data,
    setup_logging,
)

from src.transform import (
    export_cleaned_csv,
    transform_data,
    validate_data,
)

from src.load import (
    close_database_connection,
    count_table_rows,
    create_tables,
    get_database_connection,
    load_cleaned_data,
    load_raw_data,
)


def run_pipeline():
    """
    Run the complete inflation ETL pipeline.
    """

    setup_logging()

    logging.info(
        "Complete inflation ETL pipeline started."
    )

    connection = None

    try:
        # Step 1: Extract data from the World Bank API
        raw_data = extract_data()

        # Use the saved raw file when the API request fails
        if raw_data is None:
            logging.warning(
                "API extraction failed. Trying saved raw data."
            )

            raw_data = load_backup_data()

        # Stop when no raw data is available
        if raw_data is None:
            logging.error(
                "Pipeline stopped because no raw data was available."
            )
            return False

        # Step 2: Connect to PostgreSQL
        connection = get_database_connection()

        if connection is None:
            logging.error(
                "Pipeline stopped because PostgreSQL was unavailable."
            )
            return False

        # Step 3: Create raw and cleaned tables
        if not create_tables(connection):
            logging.error(
                "Pipeline stopped because tables could not be created."
            )
            return False

        # Step 4: Load unchanged API records into the raw table
        if not load_raw_data(connection, raw_data):
            logging.error(
                "Pipeline stopped because raw data could not be loaded."
            )
            return False

        # Step 5: Transform the raw data
        cleaned_data = transform_data(raw_data)

        # Step 6: Validate the cleaned data
        if not validate_data(cleaned_data):
            logging.error(
                "Pipeline stopped because cleaned data failed validation."
            )
            return False

        # Step 7: Load cleaned data into PostgreSQL
        if not load_cleaned_data(
            connection,
            cleaned_data,
        ):
            logging.error(
                "Pipeline stopped because cleaned data could not be loaded."
            )
            return False

        # Step 8: Export an optional CSV for inspection and Tableau
        export_cleaned_csv(cleaned_data)

        # Step 9: Count database records
        raw_count = count_table_rows(
            connection,
            "raw_inflation",
        )

        cleaned_count = count_table_rows(
            connection,
            "cleaned_inflation",
        )

        print(
            "\nInflation ETL pipeline completed successfully."
        )

        print(
            "Rows in raw_inflation:",
            raw_count,
        )

        print(
            "Rows in cleaned_inflation:",
            cleaned_count,
        )

        print(
            "Cleaned CSV:",
            "data/cleaned/inflation_cleaned.csv",
        )

        logging.info(
            "Complete inflation ETL pipeline finished successfully."
        )

        return True

    except Exception as error:
        logging.exception(
            "Unexpected pipeline error: %s",
            error,
        )

        return False

    finally:
        close_database_connection(connection)


if __name__ == "__main__":
    run_pipeline()