# --- 0) Imports
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.pipeline import Pipeline
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from sklearn.model_selection import KFold, cross_val_score
import joblib
import warnings
warnings.filterwarnings('ignore')

# --- 1) Load
df_a = pd.read_csv("dataset_a.csv")
df_b = pd.read_csv("dataset_b.csv")

# --- 2) Normalize key column names and types
rename_map = {
    'VIN': 'aircraft_vin', 'TailNumber': 'aircraft_vin', 'AircraftVIN': 'aircraft_vin',
    'LongevityHours': 'longevity_hours', 'RUL_Hours': 'longevity_hours',
    'TotalFlightHours': 'total_flight_hours', 'FlightHours': 'total_flight_hours',
    'EngineCycles': 'engine_cycle_count', 'EngineCycleCount': 'engine_cycle_count',
    'EnvType': 'operating_env', 'OperatingEnvironment': 'operating_env',
    'VibrationIndex': 'vibration_index',
    'CorrosionExposure': 'corrosion_exposure_level',
    'MaintenanceScore': 'maintenance_history_score',
    'PayloadAvg': 'payload_avg',
    'OilHydraulicScore': 'oil_hydraulic_condition_score',
    'DaysSinceMajorInspection': 'time_since_major_inspection_days',
    'Model': 'aircraft_model'
}
df_a = df_a.rename(columns={c: rename_map.get(c, c) for c in df_a.columns})
df_b = df_b.rename(columns={c: rename_map.get(c, c) for c in df_b.columns})

assert 'aircraft_vin' in df_a.columns and 'aircraft_vin' in df_b.columns, "Missing aircraft_vin join key."

# --- 3) Merge
df = pd.merge(df_a, df_b, on='aircraft_vin', how='outer', suffixes=('_a', '_b'))

# --- 4) Derive target if needed
if 'longevity_hours' not in df.columns:
    if {'design_service_life_hours', 'total_flight_hours'}.issubset(df.columns):
        df['longevity_hours'] = df['design_service_life_hours'] - df['total_flight_hours']
    else:
        raise ValueError("No 'longevity_hours' and insufficient fields to derive it.")

# --- 5) Feature selection
expected_cols = [
    'aircraft_vin', 'total_flight_hours', 'engine_cycle_count', 'operating_env',
    'vibration_index', 'corrosion_exposure_level', 'maintenance_history_score',
    'payload_avg', 'oil_hydraulic_condition_score', 'time_since_major_inspection_days',
    'aircraft_model', 'longevity_hours'
]

available = [c for c in expected_cols if c in df.columns]
df = df[available].copy()

# Basic cleaning
numeric_cols = [
    'total_flight_hours','engine_cycle_count','vibration_index',
    'corrosion_exposure_level','maintenance_history_score','payload_avg',
    'oil_hydraulic_condition_score','time_since_major_inspection_days','longevity_hours'
]
for c in numeric_cols:
    if c in df.columns:
        df[c] = pd.to_numeric(df[c], errors='coerce')

df = df.dropna(subset=['longevity_hours'])

# --- 6) Define grouping
group_cols = [c for c in ['aircraft_model', 'operating_env'] if c in df.columns]

# --- 7) Build preprocessing
cat_cols = [c for c in ['operating_env'] if c in df.columns]
num_cols = [c for c in numeric_cols if c in df.columns and c != 'longevity_hours']

pre = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(with_mean=True, with_std=True), num_cols),
        ('cat', OneHotEncoder(handle_unknown='ignore'), cat_cols)
    ],
    remainder='drop'
)

# --- 8) Comparison function
def compare_models(df, group_cols, model_configs):
    """
    Train multiple models and compare their performance.
    
    model_configs: dict of {model_name: model_instance}
    """
    all_results = []
    model_dir = Path("helicopter_models_comparison")
    model_dir.mkdir(exist_ok=True)
    
    for model_name, model in model_configs.items():
        print(f"\n{'='*60}")
        print(f"Training: {model_name}")
        print(f"{'='*60}")
        
        pipe = Pipeline([
            ('prep', pre),
            ('model', model)
        ])
        
        if group_cols:
            grouped = df.groupby(group_cols, dropna=False)
            for group_key, gdf in grouped:
                if gdf.shape[0] < 20:
                    continue
                
                X = gdf[num_cols + cat_cols]
                y = gdf['longevity_hours']
                
                # Cross-validation
                cv = KFold(n_splits=min(5, len(gdf)), shuffle=True, random_state=42)
                r2_scores = cross_val_score(pipe, X, y, cv=cv, scoring='r2')
                mae_scores = -cross_val_score(pipe, X, y, cv=cv, scoring='neg_mean_absolute_error')
                rmse_scores = np.sqrt(-cross_val_score(pipe, X, y, cv=cv, scoring='neg_mean_squared_error'))
                
                # Fit final model
                pipe.fit(X, y)
                y_pred = pipe.predict(X)
                
                # Save model
                group_str = "__".join([f"{col}={val}" for col, val in zip(group_cols, group_key if isinstance(group_key, tuple) else (group_key,))])
                fname = model_dir / f"{model_name.replace(' ', '_')}_{group_str}.joblib"
                joblib.dump({'model': pipe, 'features': num_cols + cat_cols, 'group': group_key}, fname)
                
                all_results.append({
                    'model': model_name,
                    'group_key': str(group_key),
                    'n_samples': gdf.shape[0],
                    'r2_mean': round(float(r2_scores.mean()), 4),
                    'r2_std': round(float(r2_scores.std()), 4),
                    'mae_mean': round(float(mae_scores.mean()), 2),
                    'mae_std': round(float(mae_scores.std()), 2),
                    'rmse_mean': round(float(rmse_scores.mean()), 2),
                    'rmse_std': round(float(rmse_scores.std()), 2),
                    'r2_train': round(float(r2_score(y, y_pred)), 4),
                    'model_path': str(fname)
                })
        else:
            # Global model
            X = df[num_cols + cat_cols]
            y = df['longevity_hours']
            
            cv = KFold(n_splits=min(5, len(df)), shuffle=True, random_state=42)
            r2_scores = cross_val_score(pipe, X, y, cv=cv, scoring='r2')
            mae_scores = -cross_val_score(pipe, X, y, cv=cv, scoring='neg_mean_absolute_error')
            rmse_scores = np.sqrt(-cross_val_score(pipe, X, y, cv=cv, scoring='neg_mean_squared_error'))
            
            pipe.fit(X, y)
            y_pred = pipe.predict(X)
            
            fname = model_dir / f"{model_name.replace(' ', '_')}_global.joblib"
            joblib.dump({'model': pipe, 'features': num_cols + cat_cols, 'group': 'global'}, fname)
            
            all_results.append({
                'model': model_name,
                'group_key': 'global',
                'n_samples': df.shape[0],
                'r2_mean': round(float(r2_scores.mean()), 4),
                'r2_std': round(float(r2_scores.std()), 4),
                'mae_mean': round(float(mae_scores.mean()), 2),
                'mae_std': round(float(mae_scores.std()), 2),
                'rmse_mean': round(float(rmse_scores.mean()), 2),
                'rmse_std': round(float(rmse_scores.std()), 2),
                'r2_train': round(float(r2_score(y, y_pred)), 4),
                'model_path': str(fname)
            })
    
    return pd.DataFrame(all_results)

# --- 9) Run comparison
print("\n" + "="*80)
print("COMPARING MODELS: Ridge Regression vs Linear Regression")
print("="*80)

model_configs = {
    'Ridge': Ridge(alpha=1.0, random_state=42),
    'Linear Regression': LinearRegression()
}

results_df = compare_models(df, group_cols, model_configs)

# --- 10) Display comparison results
print("\n" + "="*80)
print("DETAILED RESULTS")
print("="*80)
print(results_df.to_string(index=False))

# --- 11) Summary comparison
print("\n" + "="*80)
print("SUMMARY: AVERAGE PERFORMANCE ACROSS ALL GROUPS")
print("="*80)

summary = results_df.groupby('model').agg({
    'n_samples': 'sum',
    'r2_mean': 'mean',
    'mae_mean': 'mean',
    'rmse_mean': 'mean',
    'r2_train': 'mean'
}).round(4)

print(summary)

# --- 12) Winner determination
print("\n" + "="*80)
print("MODEL COMPARISON ANALYSIS")
print("="*80)

ridge_r2 = summary.loc['Ridge', 'r2_mean']
linear_r2 = summary.loc['Linear Regression', 'r2_mean']
ridge_mae = summary.loc['Ridge', 'mae_mean']
linear_mae = summary.loc['Linear Regression', 'mae_mean']

print(f"\nR² Score (higher is better):")
print(f"  Ridge:             {ridge_r2:.4f}")
print(f"  Linear Regression: {linear_r2:.4f}")
print(f"  Difference:        {abs(ridge_r2 - linear_r2):.4f}")

print(f"\nMAE (lower is better):")
print(f"  Ridge:             {ridge_mae:.2f} hours")
print(f"  Linear Regression: {linear_mae:.2f} hours")
print(f"  Difference:        {abs(ridge_mae - linear_mae):.2f} hours")

# Determine winner
if abs(ridge_r2 - linear_r2) < 0.01 and abs(ridge_mae - linear_mae) < 5:
    print("\n🤝 RESULT: Models perform similarly - choose Ridge for stability")
elif ridge_r2 > linear_r2 and ridge_mae < linear_mae:
    print("\n🏆 WINNER: Ridge Regression (better on both metrics)")
elif linear_r2 > ridge_r2 and linear_mae < ridge_mae:
    print("\n🏆 WINNER: Linear Regression (better on both metrics)")
else:
    print("\n⚖️  RESULT: Mixed results - Ridge wins on some metrics, Linear on others")

# Check for overfitting
print("\n" + "="*80)
print("OVERFITTING CHECK")
print("="*80)

for model_name in ['Ridge', 'Linear Regression']:
    model_data = results_df[results_df['model'] == model_name]
    avg_r2_cv = model_data['r2_mean'].mean()
    avg_r2_train = model_data['r2_train'].mean()
    gap = avg_r2_train - avg_r2_cv
    
    print(f"\n{model_name}:")
    print(f"  CV R² (on test folds):     {avg_r2_cv:.4f}")
    print(f"  Training R² (on all data): {avg_r2_train:.4f}")
    print(f"  Gap:                       {gap:.4f}")
    
    if gap > 0.1:
        print(f"  ⚠️  WARNING: Potential overfitting detected!")
    elif gap > 0.05:
        print(f"  ⚡ CAUTION: Slight overfitting")
    else:
        print(f"  ✓ Good generalization")

print("\n" + "="*80)
print("RECOMMENDATION")
print("="*80)
print("""
Consider these factors when choosing:

1. If Ridge performs better or similarly → Use Ridge
   - More stable with correlated features
   - Less prone to overfitting
   - Regularization helps with noisy data

2. If Linear Regression significantly outperforms Ridge → Use Linear Regression
   - Simpler, more interpretable
   - Faster training
   - No hyperparameter tuning needed

3. If you see high overfitting (large gap between train and CV scores):
   - Increase Ridge alpha parameter
   - Consider feature selection
   - Collect more training data
""")
