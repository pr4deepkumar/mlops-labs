## Changes made for the MLflow Lab 1 assignment

### `linear_regression.py`
- Switched from the Wine Quality dataset to the California Housing dataset that ships with scikit-learn: 20,640 California districts from the 1990 U.S. census. The model predicts a district's median house value (in $100,000s) from 8 features such as median income, house age and location.
- Added feature scaling (`StandardScaler`) before the ElasticNet model. ElasticNet penalizes all coefficients the same way, so without scaling, features on very different scales were penalized unevenly and their coefficients couldn't be compared. At the best setting, accuracy is the same with or without scaling (R² 0.595).
- All runs now go into a named experiment, `California_Housing`, instead of `Default`. Each run gets a readable name (for example "ElasticNet alpha=0.01 l1_ratio=0.5") and logs a `Model` parameter, which makes runs of different models easy to tell apart in the UI.
- Each run now logs the training dataset (shown under "Datasets" on the run page) and saves the model's coefficients as a `coefficients.json` artifact.
- The model is registered as `ElasticnetHousingModel`, and each run adds a new version.
- If the dataset download fails, the script now stops with a clear error. Previously it logged the error and then crashed later with a confusing one.
- Fixed the printout, which labeled `l1_ratio` as "l2_ratio".
- Replaced the deprecated `artifact_path` argument of `log_model` with `name` (MLflow 3).

### `linear_regression.ipynb`
- This is the notebook version of `linear_regression.py`, updated with the same changes. In the notebook, a failed download raises the error instead of exiting.
- Added the "Adding more models" section from the course notes: a plain Linear Regression run and Random Forest runs with 50 and 100 trees, all logged to the same experiment so the models can be compared side by side. The forests have a maximum depth of 15. That keeps the larger saved model at about 60 MB instead of the roughly 136 MB it reaches with unlimited depth, with almost the same accuracy.
- Removed the unused `sys` import.

### `starter.ipynb`
- Switched the autologging, model-saving and model-loading examples from the Diabetes dataset to California Housing.
- The "Load a model" cell used a hard-coded run folder from the original author's machine (`mlruns/0/a7edd.../`), so it failed anywhere else. It now loads the model logged by the "Store ML models" cell, using that run's ID.
- Logging the random forest failed with current MLflow, which saves scikit-learn models in the safer skops format and refuses types that aren't marked as trusted. The cell now marks the random forest's tree type (`sklearn.tree._tree.Tree`) as trusted.
- Replaced the deprecated `artifact_path` argument of `log_model` with `name`.

### `serving.ipynb`
- Switched from the Diabetes dataset to California Housing.
- The linear regression model had been registered under the name "RandomForest". It is now registered as `LinearRegressionHousingModel`.
- The `mlflow models serve` command pointed at a run folder on the original author's machine. It now serves the latest registered version (`models:/LinearRegressionHousingModel/latest`), so it works on any machine.
- Cleared the saved outputs from the original Diabetes run, since they no longer matched the code.
- Replaced the deprecated `artifact_path` argument of `log_model` with `name`.
- Removed unused imports (pandas, `ElasticNet`, the metric functions and `json`) and the imports that appeared twice.

### `serving.py`
- Switched the XGBoost model from the Iris dataset to California Housing.
- Replaced the deprecated `artifact_path` argument with `name` in all six `log_model` calls.

### `.gitignore` (new)
- Keeps `mlflow.db`, MLflow's local tracking database, out of Git.

### Results

All runs from the script and the notebook, compared in the MLflow UI (RMSE and MAE are in $100,000s):

| Run | RMSE | MAE | R² |
|---|---|---|---|
| ElasticNet alpha=0.5 l1_ratio=0.5 | 0.924 | 0.712 | 0.372 |
| ElasticNet alpha=0.1 l1_ratio=0.5 | 0.809 | 0.601 | 0.518 |
| ElasticNet alpha=0.01 l1_ratio=0.5 | 0.742 | 0.543 | 0.595 |
| ElasticNet alpha=0.01 l1_ratio=1.0 | 0.744 | 0.545 | 0.592 |
| Linear Regression | 0.739 | 0.541 | 0.598 |
| Random Forest, 50 trees | 0.536 | 0.349 | 0.789 |
| Random Forest, 100 trees | 0.531 | 0.346 | 0.792 |

The best ElasticNet run (alpha 0.01, l1_ratio 0.5) scores almost the same as plain linear regression, so it is close to the best a linear model can do on this data. Its coefficients show that median income and location (latitude and longitude) have the biggest effect on house value, and population's coefficient was shrunk to 0. The random forests do much better, with an average error of about $35k instead of $54k, because house values depend on location and income in ways a straight line can't capture.

### How to run

```bash
pip install -r requirements.txt
python linear_regression.py              # alpha=0.5, l1_ratio=0.5
python linear_regression.py 0.1 0.5
python linear_regression.py 0.01 0.5
python linear_regression.py 0.01 1.0
mlflow ui --port 5001
```

Running `linear_regression.ipynb` from the same folder adds the Linear Regression and Random Forest runs. Then open http://localhost:5001, go to the `California_Housing` experiment, select the runs and click Compare.

The notebooks run top to bottom from this folder. In `serving.ipynb`, start the `mlflow models serve` command in a separate terminal (it keeps running), then run the request cells. `serving.py` needs XGBoost, which on a Mac also needs the OpenMP library (`brew install libomp`, or `conda install -c conda-forge llvm-openmp` in a conda environment).

All the notebooks and both scripts ran successfully with MLflow 3.16.1.