# hijack_prediction_pipeline.py

# Core: data loading/cleaning, feature engineering, modeling
import pandas as pd
import numpy as np

# Modeling & evaluation
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, RocCurveDisplay
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

#data visualisaton of top 20 features
import matplotlib.pyplot as plt


# 1) LOAD DATA
# -------------
properties = pd.read_csv("data/joburg_properties.csv")
crime = pd.read_csv("data/saps_crime_stats.csv")
census = pd.read_csv("data/stats_sa_census.csv")
labels = pd.read_csv("data/hijacked_buildings.csv")


# 2) BASIC CLEANING
# -----------------
# Properties: rename columns, check dtypes, drop obvious duplicates if any
properties.columns = [c.strip().lower() for c in properties.columns]
# Ensure expected columns exist
assert set(["building_id","latitude","longitude","year_built","property_value","zoning"]).issubset(properties.columns)

# Remove rows with missing critical values (minimal for demo; in practice, impute)
properties = properties.dropna(subset=["building_id","latitude","longitude","year_built","property_value","zoning"])

# Crime: cleanup columns and compute total crime per station
crime.columns = [c.strip().lower() for c in crime.columns]
# Ensure expected columns exist
assert set(["police_station","province","year","robbery","assault","burglary"]).issubset(crime.columns)

# Numeric coercion for safety
for col in ["robbery","assault","burglary","year"]:
    crime[col] = pd.to_numeric(crime[col], errors="coerce")
crime = crime.dropna(subset=["robbery","assault","burglary","year"])

# Add a total_crime column
crime["total_crime"] = crime[["robbery","assault","burglary"]].sum(axis=1)

# Census: cleanup columns, ensure numeric
census.columns = [c.strip().lower() for c in census.columns]
assert set(["ward_id","unemployment_rate","population_density","median_income"]).issubset(census.columns)

for col in ["ward_id","unemployment_rate","population_density","median_income"]:
    census[col] = pd.to_numeric(census[col], errors="coerce")
census = census.dropna(subset=["ward_id","unemployment_rate","population_density","median_income"])

# Labels: cleanup and ensure integer
labels.columns = [c.strip().lower() for c in labels.columns]
assert set(["building_id","hijacked"]).issubset(labels.columns)
labels["hijacked"] = labels["hijacked"].astype(int)

# 3) AGGREGATE CRIME PER AREA (province-year) AND MERGE
# -----------------------------------------------------
# Given lack of spatial keys, we use province-year aggregate. All rows appear to be Gauteng 2023.
crime_agg = (
    crime.groupby(["province","year"], as_index=False)
         .agg(
             total_crime=("total_crime","sum"),
             robbery_sum=("robbery","sum"),
             assault_sum=("assault","sum"),
             burglary_sum=("burglary","sum"),
             stations=("police_station","nunique")
         )
)

# For merge, choose 2023 Gauteng (matches provided data)
crime_agg_sel = crime_agg[(crime_agg["province"]=="Gauteng") & (crime_agg["year"]==2023)].copy()

# If multiple rows exist, take the single row (or aggregate again)
crime_agg_sel = crime_agg_sel.iloc[[0]]

# Cross-merge to attach province-year crime features to all properties
properties["province"] = "Gauteng"
properties["year"] = 2023
properties = properties.merge(crime_agg_sel, on=["province","year"], how="left")

# 4) CENSUS SUMMARY SIGNALS AND MERGE
# -----------------------------------
# Without ward-to-building linkage, attach macro socioeconomic signals as global features.
census_summary = pd.DataFrame({
    # Global averages across wards (proxy signals)
    "unemployment_rate_mean": [census["unemployment_rate"].mean()],
    "population_density_mean": [census["population_density"].mean()],
    "median_income_mean": [census["median_income"].mean()],
    # Dispersion can also be informative
    "unemployment_rate_std": [census["unemployment_rate"].std()],
    "population_density_std": [census["population_density"].std()],
    "median_income_std": [census["median_income"].std()],
    # Min/max for range context
    "unemployment_rate_min": [census["unemployment_rate"].min()],
    "unemployment_rate_max": [census["unemployment_rate"].max()],
    "population_density_min": [census["population_density"].min()],
    "population_density_max": [census["population_density"].max()],
    "median_income_min": [census["median_income"].min()],
    "median_income_max": [census["median_income"].max()],
})

# Cross-merge census summary signals to all properties
# (repeat the single-row census_summary across all rows)
properties = properties.join(pd.concat([census_summary]*len(properties), ignore_index=True))

# 5) JOIN LABELS
# --------------
data = properties.merge(labels, on="building_id", how="left")
# Remove rows without labels (if any)
data = data.dropna(subset=["hijacked"])
data["hijacked"] = data["hijacked"].astype(int)

# 6) FEATURE ENGINEERING
# ----------------------
# Examples:
# - Age of building
# - Log transform of property_value
# - One-hot encode zoning
# - Standardize latitude/longitude
# - Simple spatial binning for area_code (coarse spatial feature)
current_year = 2023
data["building_age"] = current_year - data["year_built"]
data["log_property_value"] = np.log1p(data["property_value"])

# Coarse spatial bins (helps model capture neighborhood-ish signals using lat/lon)
# Choose bin sizes that produce reasonable grouping (tunable)
lat_bin_size = 0.01
lon_bin_size = 0.01
data["lat_bin"] = (data["latitude"] / lat_bin_size).round().astype(int)
data["lon_bin"] = (data["longitude"] / lon_bin_size).round().astype(int)
data["area_code"] = data["lat_bin"].astype(str) + "_" + data["lon_bin"].astype(str)

# Prepare feature lists
numeric_features = [
    "latitude", "longitude", "building_age", "log_property_value",
    # crime aggregates
    "total_crime", "robbery_sum", "assault_sum", "burglary_sum", "stations",
    # macro census signals
    "unemployment_rate_mean", "population_density_mean", "median_income_mean",
    "unemployment_rate_std", "population_density_std", "median_income_std",
    "unemployment_rate_min", "unemployment_rate_max",
    "population_density_min", "population_density_max",
    "median_income_min", "median_income_max",
]

categorical_features = [
    "zoning",    # categorical zoning
    "area_code", # coarse spatial bin
]

# Drop rows with any missing required features (in practice, impute)
data = data.dropna(subset=numeric_features + categorical_features)

X = data[numeric_features + categorical_features]
y = data["hijacked"].values

# 7) TRAIN/TEST SPLIT
# -------------------
# Stratify to preserve class distribution
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)

# 8) PREPROCESSING + MODEL
# ------------------------
# - Standardize numeric features
# - One-hot encode categorical features
# - Use a robust classifier (RandomForest) and a linear baseline (LogisticRegression)
from sklearn.preprocessing import OneHotEncoder

preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), numeric_features),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical_features),
    ],
    remainder="drop"
)

# Random Forest pipeline (handles non-linearities, interactions)
rf_clf = Pipeline(steps=[
    ("preprocess", preprocessor),
    ("model", RandomForestClassifier(
        n_estimators=300,
        max_depth=None,
        class_weight="balanced",   # mitigate class imbalance
        random_state=42,
        n_jobs=-1
    ))
])

# Logistic Regression baseline (useful for interpretability)
lr_clf = Pipeline(steps=[
    ("preprocess", preprocessor),
    ("model", LogisticRegression(
        C=1.0,
        penalty="l2",
        solver="liblinear",
        class_weight="balanced",
        random_state=42
    ))
])

# 9) TRAIN MODELS
# ---------------
rf_clf.fit(X_train, y_train)
lr_clf.fit(X_train, y_train)

# 10) EVALUATION
# --------------
# Evaluate both models: classification report, confusion matrix, ROC-AUC
def evaluate_model(name, model, X_test, y_test):
    y_pred = model.predict(X_test)
    # Probability estimates needed for ROC-AUC
    if hasattr(model, "predict_proba"):
        y_proba = model.predict_proba(X_test)[:, 1]
    else:
        # For models without predict_proba, fall back to decision_function if available
        if hasattr(model, "decision_function"):
            # Map decision_function output to 0-1 via a logistic-ish transform (approx)
            scores = model.decision_function(X_test)
            y_proba = (scores - scores.min()) / (scores.max() - scores.min() + 1e-9)
        else:
            y_proba = None

    print(f"\n===== {name} Evaluation =====")
    print("Classification report:")
    print(classification_report(y_test, y_pred, digits=4))
    print("Confusion matrix:")
    print(confusion_matrix(y_test, y_pred))

    if y_proba is not None:
        auc = roc_auc_score(y_test, y_proba)
        print(f"ROC-AUC: {auc:.4f}")
    else:
        print("ROC-AUC: N/A (no probability scores available)")

# Evaluate both
evaluate_model("RandomForest", rf_clf, X_test, y_test)
evaluate_model("LogisticRegression", lr_clf, X_test, y_test)

# 11) FEATURE IMPORTANCES (RandomForest)
# --------------------------------------
# Extract feature importances for insight
# This is after preprocessing; we need to generate the transformed feature names
def get_feature_names(preprocessor, numeric_features, categorical_features):
    num_features = numeric_features
    # Get categorical feature names from encoder
    cat_encoder = preprocessor.named_transformers_["cat"]
    cat_feature_names = list(cat_encoder.get_feature_names_out(categorical_features))
    return num_features + cat_feature_names

rf_model = rf_clf.named_steps["model"]
feature_names = get_feature_names(rf_clf.named_steps["preprocess"], numeric_features, categorical_features)
importances = pd.Series(rf_model.feature_importances_, index=feature_names).sort_values(ascending=False)

print("\nTop 20 feature importances (RandomForest):")
print(importances.head(20))

# 12) PREDICTION EXAMPLE
# ----------------------
# Generate predicted probabilities on the test set (useful for ranking risk)
rf_test_proba = rf_clf.predict_proba(X_test)[:, 1]
risk_df = pd.DataFrame({
    "building_id": data.loc[X_test.index, "building_id"].values,
    "true_hijacked": y_test,
    "predicted_risk": rf_test_proba
}).sort_values("predicted_risk", ascending=False)

print("\nTop 10 highest-risk buildings in test set:")
print(risk_df.head(10))


#now to visualise the effect of the top 20 features importance
# with feature names as index and importance values as values

# Sort and select top 20
top_features = importances.sort_values(ascending=True).tail(20)

# Plot horizontal bar chart
plt.figure(figsize=(10, 6))
top_features.plot(kind="barh", color="black", edgecolor="black")

plt.title("Top 20 Feature Importances for Hijacking Risk Prediction", fontsize=14)
plt.xlabel("Importance", fontsize=12)
plt.ylabel("Feature", fontsize=12)
plt.tight_layout()
plt.show()
