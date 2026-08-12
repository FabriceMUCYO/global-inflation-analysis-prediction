import pandas as pd

from src.transform import (
    transform_data,
    validate_data,
)


def create_sample_raw_data():
    """
    Create small World Bank-style sample data for testing.
    """

    return [
        {
            "page": 1,
            "pages": 1,
            "per_page": 10,
            "total": 5,
        },
        [
            {
                "indicator": {
                    "id": "FP.CPI.TOTL.ZG",
                    "value": "Inflation, consumer prices (annual %)",
                },
                "country": {
                    "id": "RW",
                    "value": "Rwanda",
                },
                "countryiso3code": "RWA",
                "date": "2023",
                "value": 14.033,
            },
            {
                "indicator": {
                    "id": "FP.CPI.TOTL.ZG",
                    "value": "Inflation, consumer prices (annual %)",
                },
                "country": {
                    "id": "KE",
                    "value": "Kenya",
                },
                "countryiso3code": "KEN",
                "date": "2023",
                "value": 7.657,
            },
        ],
    ]


def test_transform_data_returns_dataframe():
    """
    Check that valid raw data becomes a DataFrame.
    """

    raw_data = create_sample_raw_data()

    result = transform_data(raw_data)

    assert isinstance(result, pd.DataFrame)
    assert len(result) == 2


def test_transform_data_creates_required_columns():
    """
    Check that all expected cleaned columns are created.
    """

    raw_data = create_sample_raw_data()

    result = transform_data(raw_data)

    expected_columns = [
        "indicator_code",
        "indicator_name",
        "country_code",
        "country_name",
        "year",
        "inflation_rate",
    ]

    assert list(result.columns) == expected_columns


def test_missing_inflation_value_is_removed():
    """
    Check that a row with missing inflation is removed.
    """

    raw_data = create_sample_raw_data()

    raw_data[1].append(
        {
            "indicator": {
                "id": "FP.CPI.TOTL.ZG",
                "value": "Inflation, consumer prices (annual %)",
            },
            "country": {
                "id": "UG",
                "value": "Uganda",
            },
            "countryiso3code": "UGA",
            "date": "2023",
            "value": None,
        }
    )

    result = transform_data(raw_data)

    assert len(result) == 2
    assert "UGA" not in result["country_code"].values


def test_blank_country_code_is_removed():
    """
    Check that a record with a blank country code is removed.
    """

    raw_data = create_sample_raw_data()

    raw_data[1].append(
        {
            "indicator": {
                "id": "FP.CPI.TOTL.ZG",
                "value": "Inflation, consumer prices (annual %)",
            },
            "country": {
                "id": "",
                "value": "Example Region",
            },
            "countryiso3code": "",
            "date": "2023",
            "value": 5.2,
        }
    )

    result = transform_data(raw_data)

    assert len(result) == 2
    assert "" not in result["country_code"].values


def test_duplicate_record_is_removed():
    """
    Check that duplicate indicator-country-year rows are removed.
    """

    raw_data = create_sample_raw_data()

    duplicate_record = {
        "indicator": {
            "id": "FP.CPI.TOTL.ZG",
            "value": "Inflation, consumer prices (annual %)",
        },
        "country": {
            "id": "RW",
            "value": "Rwanda",
        },
        "countryiso3code": "RWA",
        "date": "2023",
        "value": 14.033,
    }

    raw_data[1].append(duplicate_record)

    result = transform_data(raw_data)

    assert len(result) == 2

    rwanda_rows = result[
        (result["country_code"] == "RWA")
        & (result["year"] == 2023)
    ]

    assert len(rwanda_rows) == 1


def test_year_is_converted_to_integer():
    """
    Check that the year column becomes an integer.
    """

    raw_data = create_sample_raw_data()

    result = transform_data(raw_data)

    assert pd.api.types.is_integer_dtype(
        result["year"]
    )


def test_inflation_rate_is_numeric():
    """
    Check that inflation_rate becomes numeric.
    """

    raw_data = create_sample_raw_data()

    result = transform_data(raw_data)

    assert pd.api.types.is_numeric_dtype(
        result["inflation_rate"]
    )


def test_negative_inflation_is_allowed():
    """
    Check that valid negative inflation is kept.
    """

    raw_data = create_sample_raw_data()

    raw_data[1].append(
        {
            "indicator": {
                "id": "FP.CPI.TOTL.ZG",
                "value": "Inflation, consumer prices (annual %)",
            },
            "country": {
                "id": "XX",
                "value": "Example Country",
            },
            "countryiso3code": "EXC",
            "date": "2023",
            "value": -1.5,
        }
    )

    result = transform_data(raw_data)

    negative_rows = result[
        result["inflation_rate"] < 0
    ]

    assert len(negative_rows) == 1


def test_validate_data_returns_true_for_valid_data():
    """
    Check that valid transformed data passes validation.
    """

    raw_data = create_sample_raw_data()

    result = transform_data(raw_data)

    assert validate_data(result) is True


def test_validate_data_returns_false_for_none():
    """
    Check that validation safely rejects None.
    """

    assert validate_data(None) is False


def test_validate_data_returns_false_for_empty_dataframe():
    """
    Check that validation rejects an empty DataFrame.
    """

    empty_dataframe = pd.DataFrame()

    assert validate_data(empty_dataframe) is False


def test_transform_data_returns_none_for_invalid_structure():
    """
    Check that invalid raw data does not crash transformation.
    """

    invalid_raw_data = {
        "message": "This is not the expected format"
    }

    result = transform_data(invalid_raw_data)

    assert result is None