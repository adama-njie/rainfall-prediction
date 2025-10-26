import pandas as pd
import numpy as np

from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer

import joblib
import os

## Paths (aligned with preprocess.py)
PROCESSED_DATA_PATH = "../../data/processed/weatherAUS_processed.csv"
PIPELINE_DATA_PATH = "../../data/processed/preprocessing_pipeline.joblib"

## Ensure directories exist
os.makedirs(os.path.dirname(PROCESSED_DATA_PATH), exist_ok=True)
os.makedirs(os.path.dirname(PIPELINE_DATA_PATH), exist_ok=True)

#---------------------------------------------------------------------------------
# Load processed data
#---------------------------------------------------------------------------------
def load_processed_data(path=PROCESSED_DATA_PATH):
    df = pd.read_csv(path, parse_dates=["Date"])
    print("Processed data loaded successfully.")
    print(f"Data shape: {df.shape}")
    return df

df = load_processed_data()

#---------------------------------------------------------------------------------
# Identify feature types
#---------------------------------------------------------------------------------
target_col = "RainTomorrow"
non_feature_cols = ["Date", "Location", target_col]

feature_cols = [col for col in df.columns if col not in non_feature_cols]
numeric_features = df[feature_cols].select_dtypes(include=np.number).columns.tolist()
categorical_features = df[feature_cols].select_dtypes(exclude=np.number).columns.tolist()

print(f"Numeric features: {numeric_features}")
print(f"Categorical features: {categorical_features}")

#---------------------------------------------------------------------------------
# Build Transformation Pipeline
#---------------------------------------------------------------------------------
numeric_pipeline = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_pipeline = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_pipeline, numeric_features),
        ("cat", categorical_pipeline, categorical_features)
    ]
)

#---------------------------------------------------------------------------------
# Fit Transformer and Transform Dataset
#---------------------------------------------------------------------------------
X = df[feature_cols]
y = df[target_col]

preprocessor.fit(X)
x_transformed = preprocessor.transform(X)
print(f"Transformed data shape: {x_transformed.shape}")

#---------------------------------------------------------------------------------
# Save the preprocessing pipeline
#---------------------------------------------------------------------------------
joblib.dump(preprocessor, PIPELINE_DATA_PATH)
print(f"Preprocessing pipeline saved to {PIPELINE_DATA_PATH}")

#---------------------------------------------------------------------------------
# Inspect Feature Names
#---------------------------------------------------------------------------------
try:
    feature_names = preprocessor.get_feature_names_out()
    print("Number of features after transformation:", len(feature_names))
    print("Sample feature names after transformation:", feature_names[:10])
except Exception as e:
    print("Could not retrieve feature names:", e)

#---------------------------------------------------------------------------------
# Sanity Check
#---------------------------------------------------------------------------------
# Check raw features
null_counts = X.isnull().sum()
null_counts = null_counts[null_counts > 0]
if len(null_counts) == 0:
    print("✅ No missing values found in feature columns.")
else:
    print("⚠️ Missing values detected in the following columns:")
    print(null_counts)

#---------------------------------------------------------------------------------
# Check transformed features
#---------------------------------------------------------------------------------

# Optional: Check after transformation
X_transformed_df = pd.DataFrame(x_transformed.toarray() if hasattr(x_transformed, "toarray") else x_transformed,
                                columns=preprocessor.get_feature_names_out())

null_counts_after = X_transformed_df.isnull().sum()
if null_counts_after.sum() == 0:
    print("✅ No missing values remain after transformation.")
else:
    print("⚠️ Missing values still present after transformation:")
    print(null_counts_after[null_counts_after>0])
