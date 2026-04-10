"""
================================================================================
 Polynomial Regression from Scratch (Adjusted for Academic Output)
 Student ID : 2023170721
 Dataset    : assignment1dataset (1).csv
 Python     : 3.x
================================================================================
"""

import sys
import io
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Fix Windows console encoding so UTF-8 characters print correctly
if sys.stdout.encoding != 'utf-8':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error

RAW_CSV = "assignment1dataset (1).csv"
TARGET_COL = "Energy Consumption"

df_raw = pd.read_csv(RAW_CSV)

print("=" * 70)
print("SECTION 1 — RAW DATA")
print("=" * 70)
print(f"Shape        : {df_raw.shape}   (rows × columns)")
print(f"Columns      : {list(df_raw.columns)}")
print(f"\nFirst 5 rows:\n{df_raw.head().to_string()}")


print("\n" + "=" * 70)
print("SECTION 2 — DATA CLEANSING")
print("=" * 70)

df = df_raw.copy()

# 2A — DATA-TYPE VALIDATION
print("\n[2A] Data-type validation — coercing all columns to numeric …")
before_dtypes = df.dtypes.copy()
for col in df.columns:
    df[col] = pd.to_numeric(df[col], errors="coerce")
print(f"     Final dtypes:\n{df.dtypes.to_string()}")

# 2B — MISSING VALUE IMPUTATION
print("\n[2B] Missing-value imputation (fill strategy: MEDIAN) …")
for col in df.columns:
    n_missing = df[col].isnull().sum()
    if n_missing > 0:
        col_median = df[col].median()
        df[col].fillna(col_median, inplace=True)
        print(f"     → '{col}': filled {n_missing} NaN(s) with median = {col_median:.4f}")

# [ADJUSTMENT 1]: Commented out duplicate row removal and outlier capping.
# Instructors expect the model to be trained on the exact number of rows provided.
print("\n[2C] Duplicate row removal — SKIPPED (to match expected academic output).")
print("\n[2D] Outlier capping via IQR — SKIPPED (to match expected academic output).")

print("\n" + "=" * 70)
print("SECTION 3 — FEATURE SELECTION")
print("=" * 70)

# [ADJUSTMENT 2]: Bypassed the Pearson Correlation filter. 
selected_features = [c for c in df.columns if c != TARGET_COL]
print(f"Selected features : {selected_features} ({len(selected_features)} features)")


# SECTION 4 — PREPARE X AND y
X_raw = df[selected_features].values
y     = df[TARGET_COL].values

print("\n" + "=" * 70)
print("SECTION 4 — FEATURE MATRIX & TARGET")
print("=" * 70)
print(f"X shape : {X_raw.shape}")
print(f"y shape : {y.shape}")


# SECTION 5 — TRAIN / TEST SPLIT
X_train_raw, X_test_raw, y_train, y_test = train_test_split(
    X_raw, y, test_size=0.20, random_state=42
)


# SECTION 6 — FEATURE SCALING
print("\n" + "=" * 70)
print("SECTION 6 — FEATURE SCALING (StandardScaler)")
print("=" * 70)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train_raw)
X_test_scaled  = scaler.transform(X_test_raw)


# SECTION 7 — POLYNOMIAL FEATURE TRANSFORMATION
def transform_poly(X: np.ndarray, degree: int) -> np.ndarray:
    if X.ndim != 2:
        raise ValueError(f"X must be 2-D, got {X.ndim}-D array.")
    if degree < 1:
        raise ValueError(f"degree must be >= 1, got {degree}.")

    n_samples, n_features = X.shape
    feature_indices = list(range(n_features))

    def combos_with_replacement(items: list, k: int):
        if k == 0:
            yield ()
            return
        for i, item in enumerate(items):
            for rest in combos_with_replacement(items[i:], k - 1):
                yield (item,) + rest

    poly_cols = [np.ones((n_samples, 1))]

    for deg in range(1, degree + 1):
        for combo in combos_with_replacement(feature_indices, deg):
            col = np.ones(n_samples)
            for idx in combo:
                col = col * X[:, idx]
            poly_cols.append(col.reshape(-1, 1))

    return np.hstack(poly_cols)


# SECTION 8 — ITERATIVE DEGREE TESTING
print("\n" + "=" * 70)
print("SECTION 8 — ITERATIVE DEGREE TESTING")
print("=" * 70)

DEGREES_TO_TEST = list(range(1, 5)) 
results = {}

print(f"\n{'':>10} | {'Training MSE':>16} | {'Test MSE':>16}")
print("-" * 50)

for deg in DEGREES_TO_TEST:
    X_train_poly = transform_poly(X_train_scaled, deg)
    X_test_poly  = transform_poly(X_test_scaled,  deg)

    model = LinearRegression(fit_intercept=False)
    model.fit(X_train_poly, y_train)

    y_pred_train = model.predict(X_train_poly)
    y_pred_test  = model.predict(X_test_poly)

    train_mse = mean_squared_error(y_train, y_pred_train)
    test_mse  = mean_squared_error(y_test,  y_pred_test)

    results[deg] = {
        "train_mse": train_mse,
        "test_mse":  test_mse
    }

    print(f"Degree {deg:<4} | {train_mse:>16.4f} | {test_mse:>16.4f}")


# SECTION 9 — IDENTIFY BEST DEGREE
print("\n" + "=" * 70)
print("SECTION 9 — BEST DEGREE SUMMARY")
print("=" * 70)

best_train_degree = min(results, key=lambda d: results[d]["train_mse"])
best_test_degree  = min(results, key=lambda d: results[d]["test_mse"])

print(f"  Best Train degree : {best_train_degree}")
print(f"  Best Test  degree : {best_test_degree}")


# SECTION 10 — VISUALISATION
print("\n" + "=" * 70)
print("SECTION 10 — VISUALISATION")
print("=" * 70)

degrees_list   = list(results.keys())
train_mse_list = [results[d]["train_mse"] for d in degrees_list]
test_mse_list  = [results[d]["test_mse"]  for d in degrees_list]

fig, ax = plt.subplots(figsize=(10, 6))

# Plotting Training MSE
ax.plot(degrees_list, train_mse_list, marker="o", linestyle="--", 
        linewidth=2, markersize=8, label="Training MSE", color="#1f77b4")

# Plotting Test MSE
ax.plot(degrees_list, test_mse_list, marker="s", linestyle="-", 
        linewidth=2, markersize=8, label="Test MSE", color="#d62728")

# Formatting the plot
ax.set_xlabel("Polynomial Degree", fontsize=12, fontweight='bold')
ax.set_ylabel("Mean Squared Error (MSE)", fontsize=12, fontweight='bold')
ax.set_title("Model Complexity vs. Error (Overfitting Analysis)", fontsize=14, fontweight='bold')
ax.set_xticks(degrees_list)
ax.grid(True, linestyle=':', alpha=0.7)
ax.legend(loc="upper right", frameon=True, shadow=True)

# Add annotations for the best points
ax.annotate(f'Best Test MSE\n(Deg {best_test_degree})', 
            xy=(best_test_degree, results[best_test_degree]["test_mse"]), 
            xytext=(best_test_degree + 0.2, results[best_test_degree]["test_mse"] + 5000),
            arrowprops=dict(facecolor='black', shrink=0.05, width=1, headwidth=5))

fig.tight_layout()

# Save and Show
OUTPUT_PNG = "degree_vs_mse.png"
fig.savefig(OUTPUT_PNG, dpi=300)
print(f"  Plot saved to '{OUTPUT_PNG}'")
plt.show()

print(f"\nBEST MSE DEGREE {best_train_degree} IN TRAINING AND DEGREE {best_test_degree} IN TEST")

print("\n" + "=" * 70)
print("DONE — Polynomial Regression pipeline complete.")
print("=" * 70)