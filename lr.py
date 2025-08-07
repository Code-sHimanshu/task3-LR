import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.ensemble import RandomForestRegressor
import os
import warnings
warnings.filterwarnings('ignore')

def clean_dataset(df):
    """
    Comprehensive data cleaning function
    """
    print("Starting data cleaning process...")
    
    # Create a copy to avoid modifying original data
    df_cleaned = df.copy()
    
    # 1. Check initial data info
    print(f"Initial dataset shape: {df_cleaned.shape}")
    print(f"Initial missing values:\n{df_cleaned.isnull().sum()}")
    
    # 2. Handle missing values
    # For numerical columns, fill with median
    numerical_columns = df_cleaned.select_dtypes(include=[np.number]).columns
    for col in numerical_columns:
        if df_cleaned[col].isnull().sum() > 0:
            median_val = df_cleaned[col].median()
            df_cleaned[col].fillna(median_val, inplace=True)
            print(f"Filled missing values in {col} with median: {median_val}")
    
    # For categorical columns, fill with mode
    categorical_columns = df_cleaned.select_dtypes(include=['object']).columns
    for col in categorical_columns:
        if df_cleaned[col].isnull().sum() > 0:
            mode_val = df_cleaned[col].mode()[0]
            df_cleaned[col].fillna(mode_val, inplace=True)
            print(f"Filled missing values in {col} with mode: {mode_val}")
    
    # 3. Handle outliers using IQR method for numerical columns
    for col in numerical_columns:
        Q1 = df_cleaned[col].quantile(0.25)
        Q3 = df_cleaned[col].quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR
        
        outliers_count = len(df_cleaned[(df_cleaned[col] < lower_bound) | (df_cleaned[col] > upper_bound)])
        if outliers_count > 0:
            print(f"Found {outliers_count} outliers in {col}")
            # Cap outliers instead of removing them
            df_cleaned[col] = np.where(df_cleaned[col] < lower_bound, lower_bound, df_cleaned[col])
            df_cleaned[col] = np.where(df_cleaned[col] > upper_bound, upper_bound, df_cleaned[col])
            print(f"Capped outliers in {col}")
    
    # 4. Convert data types appropriately
    # Convert price and area to numeric if they're not already
    if 'price' in df_cleaned.columns:
        df_cleaned['price'] = pd.to_numeric(df_cleaned['price'], errors='coerce')
    if 'area' in df_cleaned.columns:
        df_cleaned['area'] = pd.to_numeric(df_cleaned['area'], errors='coerce')
    
    # 5. Remove any remaining rows with NaN values
    initial_rows = len(df_cleaned)
    df_cleaned.dropna(inplace=True)
    final_rows = len(df_cleaned)
    removed_rows = initial_rows - final_rows
    if removed_rows > 0:
        print(f"Removed {removed_rows} rows with remaining NaN values")
    
    # 6. Final data info
    print(f"Final dataset shape: {df_cleaned.shape}")
    print(f"Final missing values:\n{df_cleaned.isnull().sum()}")
    print("Data cleaning completed successfully!")
    
    return df_cleaned

def feature_engineering(df):
    """
    Advanced feature engineering for better model performance
    """
    print("Starting feature engineering...")
    
    # Create new features
    df['price_per_sqft'] = df['price'] / df['area']
    df['bedroom_bathroom_ratio'] = df['bedrooms'] / (df['bathrooms'] + 1)  # +1 to avoid division by zero
    df['total_rooms'] = df['bedrooms'] + df['bathrooms']
    df['area_per_bedroom'] = df['area'] / (df['bedrooms'] + 1)
    
    # Create interaction features
    df['area_bedrooms_interaction'] = df['area'] * df['bedrooms']
    df['area_bathrooms_interaction'] = df['area'] * df['bathrooms']
    
    # Create binary features from categorical variables
    le = LabelEncoder()
    categorical_cols = ['mainroad', 'guestroom', 'basement', 'hotwaterheating', 'airconditioning', 'prefarea']
    
    for col in categorical_cols:
        if col in df.columns:
            df[col + '_encoded'] = le.fit_transform(df[col])
    
    # Handle furnishingstatus (3 categories)
    if 'furnishingstatus' in df.columns:
        df['furnishingstatus_encoded'] = le.fit_transform(df['furnishingstatus'])
    
    print("Feature engineering completed!")
    return df

def prepare_features(df):
    """
    Prepare features for modeling
    """
    # Select numerical features
    numerical_features = ['area', 'bedrooms', 'bathrooms', 'stories', 'parking',
                         'price_per_sqft', 'bedroom_bathroom_ratio', 'total_rooms', 
                         'area_per_bedroom', 'area_bedrooms_interaction', 
                         'area_bathrooms_interaction']
    
    # Select encoded categorical features
    categorical_features = ['mainroad_encoded', 'guestroom_encoded', 'basement_encoded',
                          'hotwaterheating_encoded', 'airconditioning_encoded', 
                          'prefarea_encoded', 'furnishingstatus_encoded']
    
    # Combine all features
    feature_columns = [col for col in numerical_features + categorical_features if col in df.columns]
    
    X = df[feature_columns]
    y = df['price']
    
    print(f"Selected {len(feature_columns)} features: {feature_columns}")
    return X, y

def evaluate_models(X, y):
    """
    Evaluate multiple models and select the best one
    """
    print("Evaluating multiple models...")
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    models = {
        'Linear Regression': LinearRegression(),
        'Ridge Regression': Ridge(),
        'Lasso Regression': Lasso(),
        'Random Forest': RandomForestRegressor(n_estimators=100, random_state=42)
    }
    
    results = {}
    
    for name, model in models.items():
        print(f"\nTraining {name}...")
        
        if name == 'Random Forest':
            # Random Forest doesn't need scaling
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)
        else:
            model.fit(X_train_scaled, y_train)
            y_pred = model.predict(X_test_scaled)
        
        # Calculate metrics
        mae = mean_absolute_error(y_test, y_pred)
        mse = mean_squared_error(y_test, y_pred)
        rmse = np.sqrt(mse)
        r2 = r2_score(y_test, y_pred)
        
        # Cross-validation score
        if name == 'Random Forest':
            cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring='r2')
        else:
            cv_scores = cross_val_score(model, X_train_scaled, y_train, cv=5, scoring='r2')
        
        results[name] = {
            'model': model,
            'scaler': scaler if name != 'Random Forest' else None,
            'mae': mae,
            'mse': mse,
            'rmse': rmse,
            'r2': r2,
            'cv_mean': cv_scores.mean(),
            'cv_std': cv_scores.std(),
            'y_pred': y_pred
        }
        
        print(f"{name} Results:")
        print(f"  MAE: ₹{mae:,.2f}")
        print(f"  RMSE: ₹{rmse:,.2f}")
        print(f"  R² Score: {r2:.4f}")
        print(f"  CV R² Score: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")
    
    # Find best model
    best_model_name = max(results.keys(), key=lambda x: results[x]['r2'])
    best_model = results[best_model_name]
    
    print(f"\n🏆 Best Model: {best_model_name}")
    print(f"R² Score: {best_model['r2']:.4f}")
    print(f"RMSE: ₹{best_model['rmse']:,.2f}")
    
    return best_model, results, X_test, y_test

def hyperparameter_tuning(X, y, model_name):
    """
    Perform hyperparameter tuning for the best model
    """
    print(f"\nPerforming hyperparameter tuning for {model_name}...")
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    if model_name == 'Ridge Regression':
        param_grid = {'alpha': [0.1, 1, 10, 100, 1000]}
        model = Ridge()
    elif model_name == 'Lasso Regression':
        param_grid = {'alpha': [0.1, 1, 10, 100, 1000]}
        model = Lasso()
    elif model_name == 'Random Forest':
        param_grid = {
            'n_estimators': [50, 100, 200],
            'max_depth': [10, 20, None],
            'min_samples_split': [2, 5, 10]
        }
        model = RandomForestRegressor(random_state=42)
    else:
        return None
    
    # Scale features for linear models
    if model_name in ['Ridge Regression', 'Lasso Regression']:
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        grid_search = GridSearchCV(model, param_grid, cv=5, scoring='r2', n_jobs=-1)
        grid_search.fit(X_train_scaled, y_train)
        best_model = grid_search.best_estimator_
        y_pred = best_model.predict(X_test_scaled)
    else:
        grid_search = GridSearchCV(model, param_grid, cv=5, scoring='r2', n_jobs=-1)
        grid_search.fit(X_train, y_train)
        best_model = grid_search.best_estimator_
        y_pred = best_model.predict(X_test)
    
    print(f"Best parameters: {grid_search.best_params_}")
    print(f"Best CV score: {grid_search.best_score_:.4f}")
    
    return best_model, y_pred, y_test

def create_visualizations(df, results, X_test, y_test):
    """
    Create comprehensive visualizations
    """
    print("Creating visualizations...")
    
    # 1. Feature importance plot
    plt.figure(figsize=(12, 8))
    
    # Get feature importance for Random Forest
    if 'Random Forest' in results:
        rf_model = results['Random Forest']['model']
        feature_importance = rf_model.feature_importances_
        feature_names = X_test.columns if hasattr(X_test, 'columns') else [f'Feature_{i}' for i in range(len(feature_importance))]
        
        # Sort features by importance
        sorted_idx = np.argsort(feature_importance)[::-1]
        
        plt.subplot(2, 2, 1)
        plt.bar(range(len(sorted_idx)), feature_importance[sorted_idx])
        plt.xticks(range(len(sorted_idx)), [feature_names[i] for i in sorted_idx], rotation=45, ha='right')
        plt.title('Feature Importance (Random Forest)')
        plt.tight_layout()
    
    # 2. Model comparison
    plt.subplot(2, 2, 2)
    model_names = list(results.keys())
    r2_scores = [results[name]['r2'] for name in model_names]
    
    bars = plt.bar(model_names, r2_scores, color=['blue', 'green', 'red', 'orange'])
    plt.title('Model Comparison (R² Scores)')
    plt.ylabel('R² Score')
    plt.xticks(rotation=45)
    
    # Add value labels on bars
    for bar, score in zip(bars, r2_scores):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, 
                f'{score:.3f}', ha='center', va='bottom')
    
    # 3. Actual vs Predicted plot
    plt.subplot(2, 2, 3)
    best_model_name = max(results.keys(), key=lambda x: results[x]['r2'])
    y_pred_best = results[best_model_name]['y_pred']
    
    plt.scatter(y_test, y_pred_best, alpha=0.6)
    plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
    plt.xlabel('Actual Price')
    plt.ylabel('Predicted Price')
    plt.title(f'Actual vs Predicted ({best_model_name})')
    
    # 4. Residual plot
    plt.subplot(2, 2, 4)
    residuals = y_test - y_pred_best
    plt.scatter(y_pred_best, residuals, alpha=0.6)
    plt.axhline(y=0, color='r', linestyle='--')
    plt.xlabel('Predicted Price')
    plt.ylabel('Residuals')
    plt.title('Residual Plot')
    
    plt.tight_layout()
    plt.savefig("screenshots/comprehensive_analysis.png", dpi=300, bbox_inches='tight')
    plt.close()
    
    # 5. Correlation heatmap
    plt.figure(figsize=(10, 8))
    numerical_cols = df.select_dtypes(include=[np.number]).columns
    correlation_matrix = df[numerical_cols].corr()
    
    sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0, 
                square=True, fmt='.2f')
    plt.title('Feature Correlation Matrix')
    plt.tight_layout()
    plt.savefig("screenshots/correlation_heatmap.png", dpi=300, bbox_inches='tight')
    plt.close()

# Load dataset
print("Loading dataset...")
df = pd.read_csv("dataset/Housing.csv")  

# Clean the dataset
df_cleaned = clean_dataset(df)

# Feature engineering
df_engineered = feature_engineering(df_cleaned)

# Save cleaned dataset
cleaned_file_path = "dataset/cleanedHousePricePredictionDataset.csv"
df_engineered.to_csv(cleaned_file_path, index=False)
print(f"Cleaned and engineered dataset saved to: {cleaned_file_path}")

# Create screenshots directory
os.makedirs("screenshots", exist_ok=True)

# Prepare features
X, y = prepare_features(df_engineered)

# Evaluate multiple models
best_model, results, X_test, y_test = evaluate_models(X, y)

# Hyperparameter tuning for the best model
best_model_name = max(results.keys(), key=lambda x: results[x]['r2'])
tuned_model, tuned_pred, tuned_y_test = hyperparameter_tuning(X, y, best_model_name)

if tuned_model:
    # Evaluate tuned model
    tuned_mae = mean_absolute_error(tuned_y_test, tuned_pred)
    tuned_rmse = np.sqrt(mean_squared_error(tuned_y_test, tuned_pred))
    tuned_r2 = r2_score(tuned_y_test, tuned_pred)
    
    print(f"\n🎯 Tuned {best_model_name} Results:")
    print(f"MAE: ₹{tuned_mae:,.2f}")
    print(f"RMSE: ₹{tuned_rmse:,.2f}")
    print(f"R² Score: {tuned_r2:.4f}")

# Create visualizations
create_visualizations(df_engineered, results, X_test, y_test)

# Save final predictions
final_results = pd.DataFrame({
    'Actual': y_test,
    'Predicted': results[best_model_name]['y_pred']
})
final_results.to_csv("dataset/predictions.csv", index=False)

print(f"\n✅ Analysis completed! Check screenshots folder for visualizations.")
print(f"📊 Best model: {best_model_name}")
print(f"📈 R² Score: {results[best_model_name]['r2']:.4f}")
