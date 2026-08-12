import json
import logging
import os
import time

import pandas as pd
import requests


API_URL = (
    "https://api.worldbank.org/v2/"
    "country/all/indicator/FP.CPI.TOTL.ZG"
)

RAW_FILE = "data/raw/inflation_data.json"


def setup_logging():
    """Prepare logging for the extraction process."""

    os.makedirs("logs", exist_ok=True)

    logging.basicConfig(
        filename="logs/pipeline.log",
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
    )


def load_backup_data():
    """Load the previously saved raw data."""

    try:
        with open(
            RAW_FILE,
            "r",
            encoding="utf-8",
        ) as file:
            data = json.load(file)

        logging.info(
            "Backup inflation data loaded successfully."
        )

        return data

    except FileNotFoundError:
        logging.error(
            "No backup inflation data was found."
        )

        return None

    except json.JSONDecodeError:
        logging.error(
            "The backup file does not contain valid JSON."
        )

        return None


def extract_data():
    """Download inflation data from the World Bank API."""

    parameters = {
        "format": "json",
        "per_page": 20000,
        "mrv": 5,
    }

    retries = 3
    delay = 2

    for attempt in range(retries):

        try:
            logging.info(
                "Requesting inflation data, attempt %s of %s",
                attempt + 1,
                retries,
            )

            response = requests.get(
                API_URL,
                params=parameters,
                timeout=60,
            )

            logging.info(
                "Response status: %s",
                response.status_code,
            )

            logging.info(
                "Response content type: %s",
                response.headers.get(
                    "Content-Type"
                ),
            )

            response.raise_for_status()

            data = response.json()

            if (
                not isinstance(data, list)
                or len(data) < 2
            ):
                logging.error(
                    "The World Bank API returned "
                    "an unexpected response."
                )

                return None

            records = data[1]

            if not records:
                logging.warning(
                    "The World Bank API returned "
                    "no inflation records."
                )

                return None

            os.makedirs(
                "data/raw",
                exist_ok=True,
            )

            with open(
                RAW_FILE,
                "w",
                encoding="utf-8",
            ) as file:
                json.dump(
                    data,
                    file,
                    indent=4,
                )

            logging.info(
                "%s raw inflation records "
                "downloaded successfully.",
                len(records),
            )

            logging.info(
                "Raw response saved to %s.",
                RAW_FILE,
            )

            return data

        except requests.exceptions.RequestException as error:
            logging.error(
                "Request attempt %s failed: %s",
                attempt + 1,
                error,
            )

        except requests.exceptions.JSONDecodeError:
            logging.error(
                "The API response was not valid JSON."
            )

        if attempt < retries - 1:
            logging.info(
                "Retrying in %s seconds.",
                delay,
            )

            time.sleep(delay)

            delay = delay * 2

    logging.error(
        "All API request attempts failed."
    )

    return None


def show_first_five_rows(data):
    """Display the first five inflation records."""

    if data is None:
        print(
            "No data is available."
        )

        return

    records = data[1]

    dataframe = pd.DataFrame(
        records
    )

    selected_columns = [
        "countryiso3code",
        "country",
        "date",
        "value",
        "unit",
        "obs_status",
    ]

    existing_columns = []

    for column in selected_columns:

        if column in dataframe.columns:
            existing_columns.append(
                column
            )

    print(
        "\nFirst five inflation records:\n"
    )

    print(
        dataframe[
            existing_columns
        ].head()
    )


if __name__ == "__main__":

    setup_logging()

    logging.info(
        "Starting inflation data extraction."
    )

    inflation_data = extract_data()

    if inflation_data is None:
        logging.info(
            "Trying to load saved backup data."
        )

        inflation_data = load_backup_data()

    show_first_five_rows(
        inflation_data
    )