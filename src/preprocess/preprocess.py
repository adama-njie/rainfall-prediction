import os
import pandas as pd
import numpy as np

# Define file paths
RAW_DATA_PATH = "../../data/raw/weatherAUS.csv"
PROCESSED_DATA_PATH = "../../data/processed/weatherAUS_processed.csv"

# Display options for pandas
pd.set_option('display.max_columns', None)
pd.set_option('display.max_rows', 20)

#---------------------------------------------------------------------------------
# Load raw data
#---------------------------------------------------------------------------------
df = pd.read_csv(RAW_DATA_PATH)

# parse dates
df["Date"] = pd.to_datetime(df["Date"], format="%Y-%m-%d")

# quick look at the data
df.info() 
df.head() 
df.describe() # Display summary statistics for numerical columns
df["Location"].unique() # List unique locations in the dataset
df["Date"].dtype
df.shape # Print the shape of the DataFrame (rows, columns)
df.isnull().sum() # Check for missing values in each column

#---------------------------------------------------------------------------------
# Handle missing values
#---------------------------------------------------------------------------------

target_col = "RainTomorrow" # Define target column

df["RainTomorrow"] = df["RainTomorrow"].map({"No": 0, "Yes": 1}) # Convert target column to binary values

# Drop rows where target column is missing
df = df.dropna(subset=[target_col])

df["RainTomorrow"] = df["RainTomorrow"].astype(int) # Convert target column to integer type

# Identify columns with more than 40% missing values (excluding target column)
missing_fraction = df.isnull().mean()
cols_to_drop = missing_fraction[(missing_fraction > 0.4) & (missing_fraction.index != target_col)].index.tolist()

if cols_to_drop:
    print(f"Dropping columns with more than 40% missing values: {cols_to_drop}")
    df = df.drop(columns=cols_to_drop)

# Show remaining missing columns
remaining_missing_cols = df.isnull().sum()
remaining_missing_cols = remaining_missing_cols[remaining_missing_cols > 0]

if not remaining_missing_cols.empty:
    print(f"Remaining columns with missing values:\n{remaining_missing_cols}")
else:
    print("No remaining columns with missing values.")

#---------------------------------------------------------------------------------
# Split Columns By Type
#---------------------------------------------------------------------------------

# separate input features (independent variables) and target (dependent variable)
X = df.drop(columns=[target_col]) # Features
y = df[target_col] # Target variable

numerical_features = X.select_dtypes(include=["number"]).columns.tolist() # Numerical columns
categorical_features = X.select_dtypes(include=["object"]).columns.tolist() # Categorical columns

print(f"Numerical features: {numerical_features}")
print(f"Categorical features: {categorical_features}")

#---------------------------------------------------------------------------------
# Save Cleaned Data
#---------------------------------------------------------------------------------

os.makedirs(os.path.dirname(PROCESSED_DATA_PATH), exist_ok=True) # Create directory if it doesn't exist

# Save cleaned DataFrame to CSV (features and target combined)
df.to_csv(PROCESSED_DATA_PATH, index=False)
print(f"✅ Cleaned data saved to {PROCESSED_DATA_PATH}")
