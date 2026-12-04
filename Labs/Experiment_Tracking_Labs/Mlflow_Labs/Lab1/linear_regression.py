# The data set used in this example is the California Housing dataset that comes with scikit-learn

import logging
import sys
import warnings
from typing import cast
from urllib.parse import urlparse

import numpy as np
import pandas as pd
from sklearn.datasets import fetch_california_housing
from sklearn.linear_model import ElasticNet
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils import Bunch

import mlflow
import mlflow.sklearn as mlflow_sklearn
from mlflow.data.pandas_dataset import from_pandas
from mlflow.models import infer_signature

logging.basicConfig(level=logging.WARN)
logger = logging.getLogger(__name__)


def eval_metrics(actual, pred):
    rmse = np.sqrt(mean_squared_error(actual, pred))
    mae = mean_absolute_error(actual, pred)
    r2 = r2_score(actual, pred)
    return rmse, mae, r2


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    np.random.seed(40)

    # Load the California Housing dataset (downloaded on first use, then cached by scikit-learn)
    try:
        # cast() tells the type checker this returns a Bunch (scikit-learn's type hints also allow a tuple)
        data = cast(Bunch, fetch_california_housing(as_frame=True)).frame
    except Exception as e:
        logger.exception(
            "Unable to download the California Housing dataset, check your internet connection. Error: %s", e
        )
        sys.exit(1)

    # Split the data into training and test sets. (0.75, 0.25) split.
    train, test = cast(list[pd.DataFrame], train_test_split(data))

    # The predicted column is "MedHouseVal", a district's median house value in $100,000s
    train_x = train.drop(["MedHouseVal"], axis=1)
    test_x = test.drop(["MedHouseVal"], axis=1)
    train_y = train[["MedHouseVal"]]
    test_y = test[["MedHouseVal"]]

    alpha = float(sys.argv[1]) if len(sys.argv) > 1 else 0.5
    l1_ratio = float(sys.argv[2]) if len(sys.argv) > 2 else 0.5

    # Keep all runs for this project together in one experiment instead of "Default"
    mlflow.set_experiment("California_Housing")

    with mlflow.start_run(run_name=f"ElasticNet alpha={alpha} l1_ratio={l1_ratio}"):
        # Scale the features first: ElasticNet penalizes all coefficients the same way, so without scaling,
        # features on very different scales (population in the thousands, rooms around 5) are penalized
        # unevenly and their coefficients can't be compared with each other
        lr = make_pipeline(StandardScaler(), ElasticNet(alpha=alpha, l1_ratio=l1_ratio, random_state=42))
        lr.fit(train_x, train_y)

        predicted_values = lr.predict(test_x)

        (rmse, mae, r2) = eval_metrics(test_y, predicted_values)

        print(f"Elasticnet model (alpha={alpha:f}, l1_ratio={l1_ratio:f}):")
        print(f"  RMSE: {rmse}")
        print(f"  MAE: {mae}")
        print(f"  R2: {r2}")

        mlflow.log_param("Model", "ElasticNet")
        mlflow.log_param("alpha", alpha)
        mlflow.log_param("l1_ratio", l1_ratio)
        mlflow.log_metric("rmse", rmse)
        mlflow.log_metric("r2", r2)
        mlflow.log_metric("mae", mae)

        # Record which dataset the run was trained on (shown in the run's "Datasets" section)
        mlflow.log_input(from_pandas(train, targets="MedHouseVal", name="california_housing_train"), context="training")

        # Save each feature's coefficient as an artifact, to see which features drive the prediction
        coefficients = dict(zip(train_x.columns, np.ravel(lr.named_steps["elasticnet"].coef_).round(4).tolist()))
        mlflow.log_dict(coefficients, "coefficients.json")

        predictions = lr.predict(train_x)
        signature = infer_signature(train_x, predictions)

        tracking_url_type_store = urlparse(mlflow.get_tracking_uri()).scheme

        # Model registry does not work with file store
        if tracking_url_type_store != "file":
            # Register the model
            # There are other ways to use the Model Registry, which depends on the use case,
            # please refer to the doc for more information:
            # https://mlflow.org/docs/latest/model-registry.html#api-workflow
            mlflow_sklearn.log_model(
                lr, name="model", registered_model_name="ElasticnetHousingModel", signature=signature
            )
        else:
            mlflow_sklearn.log_model(lr, name="model", signature=signature)
