#---------------------------------------------------------------------------------
# import necessary libraries
#---------------------------------------------------------------------------------
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

#---------------------------------------------------------------------------------
# load data
#---------------------------------------------------------------------------------
df = pd.read_csv("../../data/raw/weatherAUS.csv")

#---------------------------------------------------------------------------------
# Basic Info and Missing Values
#---------------------------------------------------------------------------------

df.info() # Display summary information about the DataFrame
df.head() # Display the first few rows of the DataFrame
df.describe() # Display summary statistics for numerical columns
df["Location"].unique() # List unique locations in the dataset
df["Date"].dtype
missing = df.isnull().sum() # Check for missing values in each column
print(f"Missing values in each column:\n{missing}")

missing_percentage = ((df.isnull().sum() / len(df)) * 100).sort_values(ascending=False).round(2) # Calculate percentage of missing values in each column
print(f"Percentage of missing values in each column:\n{missing_percentage}")

#---------------------------------------------------------------------------------
# Target Distribution (Rain Tomorrow)
#---------------------------------------------------------------------------------

df["RainTomorrow"].unique() # List unique values in the target column

df["RainTomorrow"] = df["RainTomorrow"].map({"No": 0, "Yes": 1}) # Convert target column to binary values

rain_counts = df["RainTomorrow"].value_counts() # Count occurrences of each class in the target column

print(rain_counts)
# 0: No Rain Tomorrow 110316
# 1: Rain Tomorrow 31877

print(f"Percentage of No Rain Tomorrow: {rain_counts[0] / len(df) * 100:.2f}%") # Percentage of No Rain Tomorrow
print(f"Percentage of Rain Tomorrow: {rain_counts[1] / len(df) * 100:.2f}%") # Percentage of Rain Tomorrow  
print(f"Percentage of Missing values: {missing_percentage['RainTomorrow']:.2f}%") # Percentage of Missing values in target column

rain_yes_df = df[df["RainTomorrow"] == 1] # Subset of data where Rain Tomorrow is Yes
rain_no_df = df[df["RainTomorrow"] == 0] # Subset of data where Rain Tomorrow is No
missing_target_df = df[df["RainTomorrow"].isnull()] # Subset of data where Rain Tomorrow is missing

sns.countplot(x="RainTomorrow", data=df, hue="RainTomorrow") # Plot count of each class in the target column
plt.title("Distribution of Rain Tomorrow")
plt.show()

#---------------------------------------------------------------------------------
# Temporal Coverage
#---------------------------------------------------------------------------------

# plotting the number of observations per year
df["Date"] = pd.to_datetime(df["Date"], format="%Y-%m-%d") # Convert Date column to datetime format

print(f"Date range: {df['Date'].min()} to {df['Date'].max()}") # Print the date range of the dataset

df["Year"] = df["Date"].dt.year # Extract year from Date column
df.groupby("Year").size().plot(kind="bar", figsize=(10, 4)) # Plot number of observations per year
plt.title("Number of Observations per Year")
plt.ylabel("Number of Observations")
plt.show()

year_count = df["Year"].value_counts() # Count number of observations per year
lowest_year = year_count.idxmin() # Year with the least observations
lowest_count = year_count.min() # Number of observations in the year with the least observations

print(f"Year with the least observations is {lowest_year} with {lowest_count} observations") # Print year with the least observations

#---------------------------------------------------------------------------------
# Location Coverage
#---------------------------------------------------------------------------------

df["Location"].nunique() # Number of unique locations in the dataset

station_counts = df["Location"].value_counts() # Count number of observations per location

station_counts.head(10).plot(kind="bar", figsize=(10, 4)) # Plot top 10 locations with the most observations
plt.title("Top 10 Locations with Most Observations")
plt.ylabel("Number of Observations")
plt.show()

#---------------------------------------------------------------------------------
# Continous Features Summary
#---------------------------------------------------------------------------------

numeric_cols = df.select_dtypes(include=np.number).columns # List of numerical columns in the dataset
df[numeric_cols].describe() # Display summary statistics for numerical columns

#---------------------------------------------------------------------------------
# Correlation Heatmap
#---------------------------------------------------------------------------------

plt.figure(figsize=(12, 8)) # Set figure size
corr = df[numeric_cols].corr() # Calculate correlation matrix for numerical columns
sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm") # Plot heatmap of the correlation matrix
plt.title("Correlation Heatmap")
plt.show()

#---------------------------------------------------------------------------------
# Seasonality Analysis
#---------------------------------------------------------------------------------

df["Month"] = df["Date"].dt.month # Extract month from Date column
montly_rain = df.groupby("Month")["Rainfall"].mean() # Calculate average rainfall per month

plt.figure(figsize=(10, 4)) # Set figure size
montly_rain.plot(kind="bar") # Plot average rainfall per month
plt.title("Average Monthly Rainfall Across All Stations")
plt.ylabel("Average Rainfall (mm)")
plt.show()

#---------------------------------------------------------------------------------
# Missing Values Visualization
#---------------------------------------------------------------------------------

plt.figure(figsize=(12, 6)) # Set figure size
sns.heatmap(df.isnull(), cbar=False) # Plot heatmap of missing values
plt.title("Missing Values Heatmap")
plt.show()