# 🌦️ Rain Prediction Using Machine Learning

## **Project Overview**

This project uses historical weather data from the **Australian Bureau of Meteorology** to predict whether it will rain the next day (`RainTomorrow`).
The workflow includes data preprocessing, feature engineering, model training, evaluation, and prediction.

---

## **Project Structure**

```
project/
│
├── data/
│   ├── raw/                # Original weather dataset
│   ├── processed/          # Cleaned and transformed datasets
│
├── notebooks/              # Jupyter notebooks for exploration
│
├── src/
│   ├── data/
│   │   ├── preprocess.py               # Handles cleaning, imputing, encoding
│   │   └── feature_engineering.py      # Creates derived features, saves pipeline
│   │
│   ├── models/
│   │   ├── train_model.py              # Trains models, evaluates, and saves best one
│   │   └── predict.py                  # Loads pipeline and best model to make predictions
│
├── models/                # Trained model files (.joblib)
│
├── reports/               # (Optional) Model evaluation or performance reports
│
└── README.md
```

---

## **Key Files**

| File                     | Description                                                              |
| ------------------------ | ------------------------------------------------------------------------ |
| `preprocess.py`          | Cleans and prepares raw weather data.                                    |
| `feature_engineering.py` | Performs transformations and builds the preprocessing pipeline.          |
| `train_model.py`         | Trains multiple models, evaluates them, and saves the best one.          |
| `predict.py`             | Uses the saved model and preprocessing pipeline to make new predictions. |

---

## **Data Flow**

1. **`preprocess.py`** loads and cleans the raw dataset → outputs a processed CSV.
2. **`feature_engineering.py`** transforms features, handles missing values, and saves the preprocessing pipeline.
3. **`train_model.py`** uses the processed data and pipeline to train multiple models and saves the best one.
4. **`predict.py`** loads the pipeline and model to make predictions on unseen data.

---

## **Dependencies**

* Python 3.10+
* pandas
* numpy
* scikit-learn
* seaborn
* matplotlib
* joblib
* xgboost

**Install all required packages:**

```bash
pip install -r requirements.txt
```

---

## **How to Run**

1. **Preprocess the data:**

   ```bash
   python src/data/preprocess.py
   ```

2. **Feature Engineering:**

   ```bash
   python src/data/feature_engineering.py
   ```

3. **Train the model:**

   ```bash
   python src/models/train_model.py
   ```

4. **Make predictions:**

   ```bash
   python src/models/predict.py
   ```

---

## **Possible Project Extensions**

The following improvements can extend the functionality and robustness of this project:

* **Model Evaluation Report:** Automatically save performance metrics (accuracy, F1, ROC AUC) for each run as JSON or CSV.
* **Model Registry:** Track multiple model versions and their performance.
* **Experiment Tracking:** Integrate MLflow or Weights & Biases to visualize training metrics.
* **Hyperparameter Optimization:** Use GridSearchCV or Optuna for better tuning.
* **Automated Pipeline Testing:** Validate each step with unit tests for reproducibility.
* **Interactive Dashboard:** Build a Streamlit or Dash app for predictions and visual analysis.
