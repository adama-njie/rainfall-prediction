import os
import joblib
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# define paths
MODEL_PATH = "../../models/random_forest_model.joblib"
PIPELINE_DATA_PATH = "../../data/processed/preprocessing_pipeline.joblib"
NEW_DATA_PATH = "../../data/new/new_weather_data.csv" # Path to new data for prediction
OUTPUT_PATH = "../../data/predictions/predicted_weatherAUS.csv"


# ensure output directory exists
os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)

#---------------------------------------------------------------------------------
# Load the trained model and preprocessing pipeline
#---------------------------------------------------------------------------------

model = joblib.load(MODEL_PATH)
print(f"Model loaded successfully. {MODEL_PATH}")

preprocessor = joblib.load(PIPELINE_DATA_PATH)
print(f"Preprocessing pipeline loaded successfully. {PIPELINE_DATA_PATH}")

#---------------------------------------------------------------------------------
# Load new data for prediction
#---------------------------------------------------------------------------------

# Note: If you do not have a new dataset, you can temporarily use the processed dataset for testing
try:
    df_new = pd.read_csv(NEW_DATA_PATH, parse_dates=["Date"])
    print(f"New data loaded successfully. {df_new.shape}")
except FileNotFoundError:
    print(f"New data file not found at {NEW_DATA_PATH}. Using processed data for testing.")
    PROCESSED_DATA_PATH = "../../data/processed/weatherAUS_processed.csv"
    df_new = pd.read_csv(PROCESSED_DATA_PATH, parse_dates=["Date"])
    print(f"Processed data loaded successfully. {df_new.shape}")

#---------------------------------------------------------------------------------
# prepare data for prediction
#---------------------------------------------------------------------------------

drop_cols = ["RainTomorrow"] if "RainTomorrow" in df_new.columns else [] # Drop target column if present
feauture_df = df_new.drop(columns=drop_cols, errors='ignore') # Features for prediction

meta_cols = feauture_df[["Date", "Location"]] if {"Date", "Location"}.issubset(feauture_df.columns) else None # Meta data to retain

#---------------------------------------------------------------------------------
# Transform new data using the preprocessing pipeline
#---------------------------------------------------------------------------------

X_new = preprocessor.transform (feauture_df)
print(f"Transformed new data shape: {X_new.shape}")

#---------------------------------------------------------------------------------
# Generate predictions
#---------------------------------------------------------------------------------

# predict classes (0/1 for RainTomorrow) and probabilities
pred_classes = model.predict(X_new)
pred_probs = model.predict_proba(X_new)[:, 1] if hasattr(model, "predict_proba") else None

#---------------------------------------------------------------------------------
# Combine predictions with meta data
#---------------------------------------------------------------------------------

results = pd.DataFrame({
    "Predicted_RainTomorrow": pred_classes.astype(int) 
}) # Add predicted classes to the newly created DataFrame

if pred_probs is not None:
    results["RainTomorrow_Prob"] = pred_probs # Add predicted probabilities if available
    
if meta_cols is not None:
    results = pd.concat([meta_cols.reset_index(drop=True), results], axis=1) # Combine with meta data

#---------------------------------------------------------------------------------
# Save predictions to CSV
#---------------------------------------------------------------------------------

results.to_csv(OUTPUT_PATH, index=False)
print(f"Predictions saved to {OUTPUT_PATH}")

print("Prediction Results Summary:")
print(results.head(30))

#---------------------------------------------------------------------------------
# Analyze prediction probabilities
#---------------------------------------------------------------------------------

print("Statistics for Predicted_RainTomorrow = 1:")
print(results[results['Predicted_RainTomorrow'] == 1]['RainTomorrow_Prob'].describe())

print("\nStatistics for Predicted_RainTomorrow = 0:")
print(results[results['Predicted_RainTomorrow'] == 0]['RainTomorrow_Prob'].describe())

# Find the exact threshold
min_prob_for_rain = results[results['Predicted_RainTomorrow'] == 1]['RainTomorrow_Prob'].min()
max_prob_for_no_rain = results[results['Predicted_RainTomorrow'] == 0]['RainTomorrow_Prob'].max()

print(f"\nMinimum probability when predicting rain: {min_prob_for_rain:.4f}")
print(f"Maximum probability when predicting no rain: {max_prob_for_no_rain:.4f}")
print(f"\nDecision threshold appears to be: ~{(min_prob_for_rain + max_prob_for_no_rain) / 2:.4f}")