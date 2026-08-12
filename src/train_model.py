import logging
import os

import pandas as pd

from joblib import dump
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


CLEANED_DATA_FILE = "data/cleaned/inflation_cleaned.csv"
MODEL_DATA_FILE = "data/cleaned/inflation_model_data.csv"
BEST_MODEL_FILE = (
    "models/best_inflation_model.pkl"
)
PREDICTIONS_FILE = (
    "data/tableau/model_predictions.csv"
)

MODEL_COMPARISON_FILE = (
    "data/tableau/model_comparison.csv"
)

DEPTH_RESULTS_FILE = (
    "data/tableau/random_forest_depth_results.csv"
)


def load_cleaned_data():
    """
    Load the cleaned inflation CSV.
    """

    try:
        dataframe = pd.read_csv(
            CLEANED_DATA_FILE
        )

        logging.info(
            "Loaded %s cleaned inflation records.",
            len(dataframe),
        )

        return dataframe

    except FileNotFoundError:
        logging.error(
            "Cleaned inflation file was not found."
        )

        return None

    except pd.errors.EmptyDataError:
        logging.error(
            "Cleaned inflation file is empty."
        )

        return None


def prepare_model_data(dataframe):
    """
    Create historical inflation features.
    """

    if dataframe is None:
        logging.error(
            "Model data could not be prepared because no data was provided."
        )

        return None

    if dataframe.empty:
        logging.error(
            "Model data could not be prepared because the DataFrame is empty."
        )

        return None

    required_columns = [
        "country_code",
        "country_name",
        "year",
        "inflation_rate",
    ]

    for column in required_columns:

        if column not in dataframe.columns:
            logging.error(
                "Required modeling column is missing: %s",
                column,
            )

            return None

    model_data = dataframe[
        required_columns
    ].copy()

    model_data = model_data.sort_values(
        by=[
            "country_code",
            "year",
        ]
    ).reset_index(drop=True)

    # Inflation from one observation earlier
    model_data["previous_inflation"] = (
        model_data
        .groupby("country_code")["inflation_rate"]
        .shift(1)
    )

    # Inflation from two observations earlier
    model_data["second_previous_inflation"] = (
        model_data
        .groupby("country_code")["inflation_rate"]
        .shift(2)
    )

    # Years connected to the earlier values
    model_data["previous_year"] = (
        model_data
        .groupby("country_code")["year"]
        .shift(1)
    )

    model_data["second_previous_year"] = (
        model_data
        .groupby("country_code")["year"]
        .shift(2)
    )

    # Calculate the gaps between years
    model_data["first_year_gap"] = (
        model_data["year"]
        - model_data["previous_year"]
    )

    model_data["second_year_gap"] = (
        model_data["year"]
        - model_data["second_previous_year"]
    )

    rows_before = len(model_data)

    # Keep only records with consecutive historical years
    model_data = model_data[
        (model_data["first_year_gap"] == 1)
        & (model_data["second_year_gap"] == 2)
    ].copy()

    rows_removed = (
        rows_before - len(model_data)
    )

    logging.info(
        "%s rows removed because they did not have "
        "two consecutive years of inflation history.",
        rows_removed,
    )

    model_data = model_data[
        [
            "country_code",
            "country_name",
            "year",
            "previous_inflation",
            "second_previous_inflation",
            "inflation_rate",
        ]
    ]

    model_data = model_data.reset_index(
        drop=True
    )

    logging.info(
        "%s records are ready for machine learning.",
        len(model_data),
    )

    return model_data


def validate_model_data(model_data):
    """
    Check whether the prepared modeling data is valid.
    """

    if model_data is None:
        logging.error(
            "Model validation failed because data is None."
        )

        return False

    if model_data.empty:
        logging.error(
            "Model validation failed because data is empty."
        )

        return False

    required_columns = [
        "country_code",
        "country_name",
        "year",
        "previous_inflation",
        "second_previous_inflation",
        "inflation_rate",
    ]

    missing_values = model_data[
        required_columns
    ].isnull().sum().sum()

    if missing_values > 0:
        logging.error(
            "%s missing modeling values were found.",
            missing_values,
        )

        return False

    duplicate_count = model_data.duplicated(
        subset=[
            "country_code",
            "year",
        ]
    ).sum()

    if duplicate_count > 0:
        logging.error(
            "%s duplicate country-year records were found.",
            duplicate_count,
        )

        return False

    logging.info(
        "Modeling data validation passed."
    )

    return True


def save_model_data(model_data):
    """
    Save the prepared modeling dataset.
    """

    try:
        os.makedirs(
            "data/cleaned",
            exist_ok=True,
        )

        model_data.to_csv(
            MODEL_DATA_FILE,
            index=False,
        )

        logging.info(
            "Modeling data saved to %s.",
            MODEL_DATA_FILE,
        )

        return True

    except Exception as error:
        logging.error(
            "Could not save modeling data: %s",
            error,
        )

        return False


def split_model_data(model_data):
    """
    Use earlier years for training and the latest year for testing.
    """

    if model_data is None or model_data.empty:
        logging.error(
            "Data could not be split because modeling data is unavailable."
        )

        return None

    latest_year = model_data["year"].max()

    training_data = model_data[
        model_data["year"] < latest_year
    ].copy()

    testing_data = model_data[
        model_data["year"] == latest_year
    ].copy()

    if training_data.empty:
        logging.error(
            "Training data is empty."
        )

        return None

    if testing_data.empty:
        logging.error(
            "Testing data is empty."
        )

        return None

    feature_columns = [
        "country_code",
        "year",
        "previous_inflation",
        "second_previous_inflation",
    ]

    target_column = "inflation_rate"

    X_train = training_data[
        feature_columns
    ]

    y_train = training_data[
        target_column
    ]

    X_test = testing_data[
        feature_columns
    ]

    y_test = testing_data[
        target_column
    ]

    logging.info(
        "Training data contains %s rows.",
        len(X_train),
    )

    logging.info(
        "Testing data contains %s rows from year %s.",
        len(X_test),
        latest_year,
    )

    return (
        X_train,
        X_test,
        y_train,
        y_test,
        testing_data,
        latest_year,
    )


def create_preprocessor():
    """
    Prepare country codes and numerical columns.
    """

    categorical_columns = [
        "country_code",
    ]

    numerical_columns = [
        "year",
        "previous_inflation",
        "second_previous_inflation",
    ]

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "country",
                OneHotEncoder(
                    handle_unknown="ignore"
                ),
                categorical_columns,
            ),
            (
                "numbers",
                "passthrough",
                numerical_columns,
            ),
        ]
    )

    return preprocessor


def train_linear_regression(
    X_train,
    y_train,
):
    """
    Train the Linear Regression model.
    """

    preprocessor = create_preprocessor()

    linear_model = Pipeline(
        steps=[
            (
                "preprocessor",
                preprocessor,
            ),
            (
                "model",
                LinearRegression(),
            ),
        ]
    )

    linear_model.fit(
        X_train,
        y_train,
    )

    logging.info(
        "Linear Regression trained successfully."
    )

    return linear_model


def calculate_metrics(
    actual_values,
    predicted_values,
):
    """
    Calculate MAE, RMSE and R-squared.
    """

    mae = mean_absolute_error(
        actual_values,
        predicted_values,
    )

    rmse = mean_squared_error(
        actual_values,
        predicted_values,
    ) ** 0.5

    r2 = r2_score(
        actual_values,
        predicted_values,
    )

    return {
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2,
    }


def evaluate_linear_regression(
    linear_model,
    X_train,
    X_test,
    y_train,
    y_test,
):
    """
    Evaluate Linear Regression on training and testing data.
    """

    training_predictions = linear_model.predict(
        X_train
    )

    testing_predictions = linear_model.predict(
        X_test
    )

    training_metrics = calculate_metrics(
        y_train,
        training_predictions,
    )

    testing_metrics = calculate_metrics(
        y_test,
        testing_predictions,
    )

    return (
        training_metrics,
        testing_metrics,
        testing_predictions,
    )


def create_prediction_results(
    testing_data,
    testing_predictions,
):
    """
    Create a table containing actual and predicted values.
    """

    results = testing_data[
        [
            "country_code",
            "country_name",
            "year",
            "inflation_rate",
        ]
    ].copy()

    results = results.rename(
        columns={
            "inflation_rate": "actual_inflation"
        }
    )

    results["predicted_inflation"] = (
        testing_predictions
    )

    results["prediction_error"] = (
        results["actual_inflation"]
        - results["predicted_inflation"]
    ).abs()

    return results


def display_metrics(
    title,
    metrics,
):
    """
    Print model measurements clearly.
    """

    print(f"\n{title}")
    print("-" * len(title))

    print(
        "MAE:",
        round(metrics["MAE"], 3),
    )

    print(
        "RMSE:",
        round(metrics["RMSE"], 3),
    )

    print(
        "R²:",
        round(metrics["R2"], 3),
    )

def train_random_forest(
    X_train,
    y_train,
    max_depth=6,
):
    """
    Train the Random Forest model.
    """

    preprocessor = create_preprocessor()

    random_forest_model = Pipeline(
        steps=[
            (
                "preprocessor",
                preprocessor,
            ),
            (
                "model",
                RandomForestRegressor(
                    n_estimators=100,
                    max_depth=max_depth,
                    random_state=42,
                ),
            ),
        ]
    )

    random_forest_model.fit(
        X_train,
        y_train,
    )

    logging.info(
        "Random Forest trained successfully "
        "with max_depth=%s.",
        max_depth,
    )

    return random_forest_model

def evaluate_model(
    model,
    X_train,
    X_test,
    y_train,
    y_test,
):
    """
    Evaluate a model using training and testing data.
    """

    training_predictions = model.predict(
        X_train
    )

    testing_predictions = model.predict(
        X_test
    )

    training_metrics = calculate_metrics(
        y_train,
        training_predictions,
    )

    testing_metrics = calculate_metrics(
        y_test,
        testing_predictions,
    )

    return (
        training_metrics,
        testing_metrics,
        testing_predictions,
    )

def create_model_comparison(
    linear_training_metrics,
    linear_testing_metrics,
    forest_training_metrics,
    forest_testing_metrics,
):
    """
    Create a table comparing both models.
    """

    comparison = pd.DataFrame(
        {
            "Model": [
                "Linear Regression",
                "Random Forest",
            ],
            "Training MAE": [
                linear_training_metrics["MAE"],
                forest_training_metrics["MAE"],
            ],
            "Testing MAE": [
                linear_testing_metrics["MAE"],
                forest_testing_metrics["MAE"],
            ],
            "Training RMSE": [
                linear_training_metrics["RMSE"],
                forest_training_metrics["RMSE"],
            ],
            "Testing RMSE": [
                linear_testing_metrics["RMSE"],
                forest_testing_metrics["RMSE"],
            ],
            "Training R2": [
                linear_training_metrics["R2"],
                forest_training_metrics["R2"],
            ],
            "Testing R2": [
                linear_testing_metrics["R2"],
                forest_testing_metrics["R2"],
            ],
        }
    )

    return comparison

def check_random_forest_depths(
    X_train,
    X_test,
    y_train,
    y_test,
):
    """
    Compare Random Forest models using different tree depths.
    """

    depth_values = [
        2,
        4,
        6,
        8,
        None,
    ]

    depth_results = []

    for depth in depth_values:

        model = train_random_forest(
            X_train,
            y_train,
            max_depth=depth,
        )

        (
            training_metrics,
            testing_metrics,
            testing_predictions,
        ) = evaluate_model(
            model,
            X_train,
            X_test,
            y_train,
            y_test,
        )

        depth_name = (
            "None"
            if depth is None
            else str(depth)
        )

        depth_results.append(
            {
                "Max Depth": depth_name,
                "Training MAE": training_metrics["MAE"],
                "Testing MAE": testing_metrics["MAE"],
                "Training RMSE": training_metrics["RMSE"],
                "Testing RMSE": testing_metrics["RMSE"],
                "Training R2": training_metrics["R2"],
                "Testing R2": testing_metrics["R2"],
            }
        )

    results_dataframe = pd.DataFrame(
        depth_results
    )

    return results_dataframe

def save_best_model(model):
    """
    Save the final trained machine-learning model.
    """

    try:
        os.makedirs(
            "models",
            exist_ok=True,
        )

        dump(
            model,
            BEST_MODEL_FILE,
        )

        logging.info(
            "Best model saved to %s.",
            BEST_MODEL_FILE,
        )

        return True

    except Exception as error:
        logging.error(
            "Could not save the best model: %s",
            error,
        )

        return False

def export_machine_learning_results(
    prediction_results,
    model_comparison,
    depth_results,
):
    """
    Export machine-learning results for Tableau.
    """

    try:
        os.makedirs(
            "data/tableau",
            exist_ok=True,
        )

        prediction_results.to_csv(
            PREDICTIONS_FILE,
            index=False,
        )

        model_comparison.to_csv(
            MODEL_COMPARISON_FILE,
            index=False,
        )

        depth_results.to_csv(
            DEPTH_RESULTS_FILE,
            index=False,
        )

        logging.info(
            "Machine-learning results exported successfully."
        )

        return True

    except Exception as error:
        logging.error(
            "Could not export machine-learning results: %s",
            error,
        )

        return False


if __name__ == "__main__":

    logging.basicConfig(
        level=logging.INFO,
        format=(
            "%(asctime)s - "
            "%(levelname)s - "
            "%(message)s"
        ),
    )

    cleaned_data = load_cleaned_data()

    model_data = prepare_model_data(
        cleaned_data
    )

    if not validate_model_data(model_data):

        print(
            "Modeling data preparation failed."
        )

    else:
        save_model_data(model_data)

        split_results = split_model_data(
            model_data
        )

        if split_results is None:

            print(
                "Training and testing split failed."
            )

        else:
            (
                X_train,
                X_test,
                y_train,
                y_test,
                testing_data,
                latest_year,
            ) = split_results

                        # Train Linear Regression
            linear_model = train_linear_regression(
                X_train,
                y_train,
            )

            (
                linear_training_metrics,
                linear_testing_metrics,
                linear_testing_predictions,
            ) = evaluate_model(
                linear_model,
                X_train,
                X_test,
                y_train,
                y_test,
            )

            # Train Random Forest
            random_forest_model = train_random_forest(
                X_train,
                y_train,
                max_depth=6,
            )

            (
                forest_training_metrics,
                forest_testing_metrics,
                forest_testing_predictions,
            ) = evaluate_model(
                random_forest_model,
                X_train,
                X_test,
                y_train,
                y_test,
            )

            # Display Linear Regression results
            display_metrics(
                "Linear Regression Training Results",
                linear_training_metrics,
            )

            display_metrics(
                "Linear Regression Testing Results",
                linear_testing_metrics,
            )

            # Display Random Forest results
            display_metrics(
                "Random Forest Training Results",
                forest_training_metrics,
            )

            display_metrics(
                "Random Forest Testing Results",
                forest_testing_metrics,
            )

            # Compare both models
            model_comparison = create_model_comparison(
                linear_training_metrics,
                linear_testing_metrics,
                forest_training_metrics,
                forest_testing_metrics,
            )

            print(
                "\nModel Comparison\n"
            )

            print(
                model_comparison.round(3).to_string(
                    index=False
                )
            )

            # Create prediction results for both models
            linear_prediction_results = (
                create_prediction_results(
                    testing_data,
                    linear_testing_predictions,
                )
            )

            forest_prediction_results = (
                create_prediction_results(
                    testing_data,
                    forest_testing_predictions,
                )
            )

            print(
                "\nTesting year:",
                latest_year,
            )

            print(
                "\nFirst five Linear Regression predictions:\n"
            )

            print(
                linear_prediction_results.head()
            )

            print(
                "\nFirst five Random Forest predictions:\n"
            )

            print(
                forest_prediction_results.head()
            )

            print(
                "\nBoth machine-learning models "
                "completed successfully."
            )

            depth_results = (
                check_random_forest_depths(
                    X_train,
                    X_test,
                    y_train,
                    y_test,
                )
            )

            print(
                "\nRandom Forest Overfitting Check\n"
            )

            print(
                depth_results.round(3).to_string(
                    index=False
                )
            )
            best_depth = 8

            best_model = train_random_forest(
                X_train,
                y_train,
                max_depth=best_depth,
            )

            (
                best_training_metrics,
                best_testing_metrics,
                best_testing_predictions,
            ) = evaluate_model(
                best_model,
                X_train,
                X_test,
                y_train,
                y_test,
            )

            display_metrics(
                "Final Random Forest Training Results",
                best_training_metrics,
            )

            display_metrics(
                "Final Random Forest Testing Results",
                best_testing_metrics,
            )

            final_prediction_results = (
                create_prediction_results(
                    testing_data,
                    best_testing_predictions,
                )
            )

            model_saved = save_best_model(
                best_model
            )

            if model_saved:
                print(
                    "\nBest model saved successfully."
                )

                print(
                    "Model file:",
                    BEST_MODEL_FILE,
                )
            else:
                print(
                    "\nBest model could not be saved."
                )

            results_exported = (
                export_machine_learning_results(
                    final_prediction_results,
                    model_comparison,
                    depth_results,
                )
            )

            if results_exported:
                print(
                    "\nMachine-learning result files "
                    "exported successfully."
                )

                print(
                    "Predictions:",
                    PREDICTIONS_FILE,
                )

                print(
                    "Model comparison:",
                    MODEL_COMPARISON_FILE,
                )

                print(
                    "Depth results:",
                    DEPTH_RESULTS_FILE,
                )
            else:
                print(
                    "\nMachine-learning result files "
                    "could not be exported."
                )    