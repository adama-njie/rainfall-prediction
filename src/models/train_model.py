import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.model_selection import train_test_split, TimeSeriesSplit
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, confusion_matrix, classification_report
import xgboost as xgb

# Paths to preprocessed data and saved pipeline
PROCESSED_DATA_PATH = "../../data/processed/weatherAUS_processed.csv"
PIPELINE_DATA_PATH = "../../data/processed/preprocessing_pipeline.joblib"

#---------------------------------------------------------------------------------
# Load processed data and pipeline
#---------------------------------------------------------------------------------

df = pd.read_csv(PROCESSED_DATA_PATH, parse_dates=["Date"])
print("Processed data loaded.")
print(f"Data shape: {df.shape}")

preprocessor = joblib.load(PIPELINE_DATA_PATH)
print("Preprocessing pipeline loaded successfully.")


#---------------------------------------------------------------------------------
# Train/Test Split (Temporal)
#---------------------------------------------------------------------------------

split_date = "2015-01-01" # Define a split date for training and testing
train_df = df[df["Date"] < split_date] # Training data before split date
test_df = df[df["Date"] >= split_date] # Testing data on/after split date

#---------------------------------------------------------------------------------
# Separate features and target
#---------------------------------------------------------------------------------

target_col = "RainTomorrow"
non_feature_cols = ["Date", "Location", target_col]
feature_cols = [col for col in df.columns if col not in non_feature_cols] 

X_train = train_df[feature_cols]
y_train = train_df[target_col]

X_test = test_df[feature_cols]
y_test = test_df[target_col]

#---------------------------------------------------------------------------------
# Apply Transformation Pipeline
#---------------------------------------------------------------------------------

# Transform features using the loaded pipeline
X_train_transformed = preprocessor.transform(X_train)
X_test_transformed = preprocessor.transform(X_test)

print(f"Transformed training data shape: {X_train_transformed.shape}")  
print(f"Transformed testing data shape: {X_test_transformed.shape}")   

#---------------------------------------------------------------------------------
# Sanity Check
#---------------------------------------------------------------------------------

# Check for NaN values in transformed data
nan_train = pd.DataFrame(X_train_transformed).isna().sum().sum()
nan_test = pd.DataFrame(X_test_transformed).isna().sum().sum()

if nan_train == 0 and nan_test == 0:
    print("No NaN values in transformed data.")
else:
    print(f"NaN values found - Train: {nan_train}, Test: {nan_test}")

#---------------------------------------------------------------------------------
# Train Multiple Models
#---------------------------------------------------------------------------------

# Define models to train
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42, n_jobs=-1),
    "Random Forest": RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1),
    "Gradient Boosting": GradientBoostingClassifier(random_state=42)
    
}

trained_models = {} # Dictionary to store trained models
train_accuracies = {} # Dictionary to store training accuracies

for model_name, model in models.items():
    print(f"\nTraining {model_name}...")
    model.fit(X_train_transformed, y_train) # Train the model
    preds = model.predict(X_train_transformed) # Make predictions on test data
    accuracy = accuracy_score(y_train, preds) # Calculate accuracy
    trained_models[model_name] = model # Store the trained model
    train_accuracies[model_name] = accuracy # Store training accuracy
    print(f"{model_name} Accuracy: {accuracy:.4f}")
    
print("\nTraining Accuracy Comparison:")
for model_name, accuracy in train_accuracies.items():
    print(f"{model_name}: {accuracy:.4f}")

#---------------------------------------------------------------------------------
# Evaluate Models on Test Set
# ---------------------------------------------------------------------------------

test_results = {} # Dictionary to store test results

for model_name, model in trained_models.items():
    print(f"\nEvaluating {model_name} on test set...")
    preds = model.predict(X_test_transformed) # Make predictions on test data
    accuracy = accuracy_score(y_test, preds) # Calculate accuracy
    test_results[model_name] = accuracy # Store test accuracy
    
    print(f"Test Accuracy: {accuracy:.4f}")
    print("Classification Report: ")
    print(classification_report (y_test, preds, target_names=["No Rain", "Rain"]))
    
    
    # Plot confusion matrix
    cm = confusion_matrix(y_test, preds)
    plt.figure(figsize=(6,4))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False,)
    plt.title(f'Confusion Matrix for {model_name}')
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.tight_layout()
    plt.show()
    
print("\nTest Accuracy Comparison:")
for model_name, accuracy in test_results.items():
    print(f"{model_name}: {accuracy:.4f}")
#---------------------------------------------------------------------------------
# Select and save the best model
#---------------------------------------------------------------------------------

# Pick the model with the highest test accuracy
best_model_name = max(test_results, key=test_results.get)
best_model = trained_models[best_model_name]

print(f"\nBest Model: {best_model_name} with Test Accuracy: {test_results[best_model_name]:.4f}")

MODEL_PATH = f"../../models/{best_model_name.replace(' ', '_').lower()}_model.joblib"
os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)

# Save the best model
joblib.dump(best_model, MODEL_PATH)
print(f"✅ Best model saved to {MODEL_PATH}")

#---------------------------------------------------------------------------------
# Feature Importance / Coefficients
#---------------------------------------------------------------------------------

try:
    feature_names = preprocessor.get_feature_names_out()
    
    if best_model_name == "Logistic Regression":
        coefficients = best_model.coef_[0]
        top_idx = np.argsort(np.abs(coefficients))[::-1][-10:]  # Top 10 features by absolute coefficient value
        top_features = feature_names[top_idx] # Top feature names
        top_values = coefficients[top_idx] # Top coefficient values
        
        print("\nTop 10 Features by Coefficient (Logistic Regression):")
        for feat, val in zip(top_features, top_values):
            print(f"{feat}: {val:.4f}")
            
        plt.figure(figsize=(10, 6))
        sns.barplot(x=top_values, y=top_features)
        plt.title("Top 10 Feature Coefficients (Logistic Regression)")
        plt.xlabel("Coefficient Value")
        plt.tight_layout()
        plt.show()
        
    elif best_model_name in ["Random Forest", "Gradient Boosting"]:
        importances = best_model.feature_importances_
        top_idx = np.argsort(importances)[::-1][:10]  # Top 10 features by importance
        top_features = feature_names[top_idx] # Top feature names
        top_values = importances[top_idx] # Top importance values
        
        print(f"\nTop 10 Features by Importance ({best_model_name}):")
        for feat, val in zip(top_features, top_values):
            print(f"{feat}: {val:.4f}")
            
        plt.figure(figsize=(10, 6))
        sns.barplot(x=top_values, y=top_features)
        plt.title(f"Top 10 Feature Importances ({best_model_name})")
        plt.xlabel("Importance Value")
        plt.tight_layout()
        plt.show()
        
    
    elif best_model_name == "Gradient Boosting":
        importances = best_model.feature_importances_
        top_idx = np.argsort(importances)[::-1][:10]  # Top 10 features by importance
        top_features = feature_names[top_idx] # Top feature names
        top_values = importances[top_idx] # Top importance values
        
        print("\nTop 10 Features by Importance (Gradient Boosting):")
        for feat, val in zip(top_features, top_values):
            print(f"{feat}: {val:.4f}")
            
        plt.figure(figsize=(10, 6))
        sns.barplot(x=top_values, y=top_features)
        plt.title("Top 10 Feature Importances (Gradient Boosting)")
        plt.xlabel("Importance Value")
        plt.tight_layout()
        plt.show()

except Exception as e:
    print("Could not retrieve feature names or importance:", e)