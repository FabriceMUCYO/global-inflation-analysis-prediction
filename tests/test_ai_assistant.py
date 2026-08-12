import pytest

from src.ai_assistant import is_safe_sql


def test_safe_select_query():
    """
    A normal SELECT query should be allowed.
    """

    query = """
        SELECT country_name, inflation_rate
        FROM cleaned_inflation
        WHERE year = 2025;
    """

    assert is_safe_sql(query) is True


def test_delete_query_is_blocked():
    """
    DELETE queries must be rejected.
    """

    query = """
        DELETE FROM cleaned_inflation;
    """

    assert is_safe_sql(query) is False


def test_update_query_is_blocked():
    """
    UPDATE queries must be rejected.
    """

    query = """
        UPDATE cleaned_inflation
        SET inflation_rate = 0;
    """

    assert is_safe_sql(query) is False


def test_drop_query_is_blocked():
    """
    DROP queries must be rejected.
    """

    query = """
        DROP TABLE cleaned_inflation;
    """

    assert is_safe_sql(query) is False


def test_query_using_wrong_table_is_blocked():
    """
    Queries must only use cleaned_inflation.
    """

    query = """
        SELECT *
        FROM users;
    """

    assert is_safe_sql(query) is False


def test_none_query_is_blocked():
    """
    None should be handled safely.
    """

    assert is_safe_sql(None) is False


def test_empty_query_is_blocked():
    """
    Empty SQL should be rejected.
    """

    assert is_safe_sql("") is False