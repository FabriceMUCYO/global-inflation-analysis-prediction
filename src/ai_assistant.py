import logging
import os

import psycopg2

from dotenv import load_dotenv
from groq import Groq


try:
    from src.config import (
        DB_HOST,
        DB_PORT,
        DB_NAME,
        DB_USER,
        DB_PASSWORD,
    )

except ModuleNotFoundError:
    from config import (
        DB_HOST,
        DB_PORT,
        DB_NAME,
        DB_USER,
        DB_PASSWORD,
    )


load_dotenv()

GROQ_API_KEY = os.getenv(
    "GROQ_API_KEY"
)


def get_database_connection():
    """
    Connect the AI assistant to PostgreSQL.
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
            "AI assistant connected to PostgreSQL."
        )

        return connection

    except psycopg2.Error as error:
        logging.error(
            "AI assistant database connection failed: %s",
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
            "AI assistant database connection closed."
        )


def is_safe_sql(sql_query):
    """
    Allow only safe SELECT queries.
    """

    if sql_query is None:
        return False

    cleaned_query = sql_query.strip().lower()

    if not cleaned_query.startswith("select"):
        return False

    dangerous_words = [
        "insert",
        "update",
        "delete",
        "drop",
        "alter",
        "truncate",
        "create",
        "grant",
        "revoke",
    ]

    for word in dangerous_words:
        if word in cleaned_query:
            return False

    if "cleaned_inflation" not in cleaned_query:
        return False

    return True


def run_query(
    connection,
    sql_query,
):
    """
    Run a safe SELECT query on PostgreSQL.
    """

    if connection is None:
        logging.error(
            "SQL query could not run because "
            "there is no database connection."
        )

        return None

    if not is_safe_sql(sql_query):
        logging.warning(
            "Unsafe SQL query was blocked."
        )

        return None

    try:
        with connection.cursor() as cursor:

            cursor.execute(
                sql_query
            )

            columns = [
                description[0]
                for description in cursor.description
            ]

            rows = cursor.fetchall()

        result = {
            "columns": columns,
            "rows": rows,
        }

        logging.info(
            "SQL query executed successfully."
        )

        return result

    except psycopg2.Error as error:
        logging.error(
            "SQL query failed: %s",
            error,
        )

        return None


def generate_sql(question):
    """
    Convert an English question into a SQL SELECT query.
    """

    if not question:
        logging.warning(
            "No question was provided."
        )

        return None

    if not GROQ_API_KEY:
        logging.error(
            "Groq API key was not found."
        )

        return None

    try:
        client = Groq(
            api_key=GROQ_API_KEY
        )

        prompt = f"""
You are a PostgreSQL SQL assistant.

The database contains one table that you may query:

cleaned_inflation

Columns:
- indicator_code
- indicator_name
- country_code
- country_name
- year
- inflation_rate

Rules:
- Return only one SQL SELECT query.
- Use only the cleaned_inflation table.
- Never use INSERT, UPDATE, DELETE, DROP,
  ALTER, TRUNCATE, CREATE, GRANT or REVOKE.
- Use PostgreSQL syntax.
- Do not return markdown code blocks.
- Do not explain the query.
- Use LIMIT for ranked questions.
- Select the columns needed to answer the question clearly.
- For highest or lowest inflation questions,
  return both country_name and inflation_rate.
- If the user question is not related to inflation,
  countries, years, or the available inflation dataset,
  return exactly: NOT_RELATED
- If the question cannot be answered using the available
  columns, return exactly: NOT_RELATED

User question:
{question}
"""

        response = client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[
                {
                    "role": "user",
                    "content": prompt,
                }
            ],
            temperature=0,
        )

        sql_query = (
            response
            .choices[0]
            .message
            .content
            .strip()
        )

        if sql_query.upper() == "NOT_RELATED":

            logging.info(
                "Question was not related "
                "to the inflation dataset."
            )

            return "NOT_RELATED"

        logging.info(
            "SQL generated successfully."
        )

        return sql_query

    except Exception as error:
        logging.error(
            "Groq SQL generation failed: %s",
            error,
        )

        return None


def generate_answer(
    question,
    result,
):
    """
    Convert database results into a normal English answer.
    """

    if result is None:
        return (
            "I could not get an answer from the database."
        )

    if not result["rows"]:
        return (
            "No matching data was found for that question."
        )

    if not GROQ_API_KEY:
        return (
            "The Groq API key is not available."
        )

    try:
        client = Groq(
            api_key=GROQ_API_KEY
        )

        columns = result["columns"]
        rows = result["rows"]

        prompt = f"""
You are helping answer questions about inflation data.

User question:
{question}

Database columns:
{columns}

Database result:
{rows}

Rules:
- Answer using only the database result.
- Give a short and clear answer.
- Do not mention SQL.
- Do not invent information.
- If an inflation rate is included,
  show it as a percentage.
"""

        response = client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[
                {
                    "role": "user",
                    "content": prompt,
                }
            ],
            temperature=0,
        )

        answer = (
            response
            .choices[0]
            .message
            .content
            .strip()
        )

        logging.info(
            "Natural-language answer generated successfully."
        )

        return answer

    except Exception as error:
        logging.error(
            "Answer generation failed: %s",
            error,
        )

        return (
            "I could not generate a final answer."
        )


if __name__ == "__main__":

    logging.basicConfig(
        level=logging.INFO,
        format=(
            "%(asctime)s - "
            "%(levelname)s - "
            "%(message)s"
        ),
    )

    connection = get_database_connection()

    if connection is not None:

        print(
            "AI assistant database connection successful."
        )

        question = input(
            "\nAsk a question about inflation data: "
        ).strip()

        if not question:

            print(
                "Please enter a question."
            )

        else:

            sql_query = generate_sql(
                question
            )

            if sql_query == "NOT_RELATED":

                print(
                    "\nSorry, I can only answer questions "
                    "related to the inflation "
                )

            elif sql_query is None:

                print(
                    "\nI could not understand the question. "
                    "Please try asking it differently."
                )

            else:

                print(
                    "\nGenerated SQL:"
                )

                print(
                    sql_query
                )

                result = run_query(
                    connection,
                    sql_query,
                )

                if result is not None:

                    print(
                        "\nQuery Results:"
                    )

                    for row in result["rows"]:
                        print(
                            row
                        )

                    final_answer = generate_answer(
                        question,
                        result,
                    )

                    print(
                        "\nFinal Answer:"
                    )

                    print(
                        final_answer
                    )

                else:

                    print(
                        "\nI could not answer that question "
                        "using the inflation database."
                    )

    else:

        print(
            "AI assistant could not connect to PostgreSQL."
        )

    close_database_connection(
        connection
    )