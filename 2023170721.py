"""
================================================================================
 Polynomial Regression from Scratch
 Student ID : 2023170721
 Dataset    : assignment1dataset (1).csv  (same dataset used in Assignment 1)
 Python     : 3.x
================================================================================

OVERVIEW
--------
This script implements a complete Polynomial Regression pipeline for predicting
residential Energy Consumption from housing and occupancy features.  Every step
from raw data ingestion to final visualisation is handled here.

PIPELINE STAGES
---------------
  1. Load Raw Data
  2. Data Cleansing          ← explained in detail below
  3. Feature Selection       (Pearson correlation filter)
  4. Train / Test Split      (80 % / 20 %)
  5. Feature Scaling         (StandardScaler on X only; y is never scaled)
  6. Polynomial Transformation from Scratch
  7. Iterative Degree Testing (degrees 1–4)
  8. Best-Degree Identification
  9. Visualisation (Degree vs. MSE plot)

DATA CLEANSING STRATEGY  — explanation
----------------------------------------
Raw datasets collected in the real world are rarely clean.  The cleansing phase
applied here addresses four common families of data quality problems:

  A) MISSING VALUES
     Problem : NaN / None entries break arithmetic operations and model fitting.
     Detection: df.isnull().sum()  — counts missing cells per column.
     Fix      : Numeric NaNs are filled with the column MEDIAN (not mean) because
                the median is robust to extreme values; using the mean would pull
                the imputed value toward outliers and distort the distribution.

  B) DUPLICATE ROWS
     Problem : Repeated records inflate certain sample regions, biasing the model
               to over-fit on those specific patterns and misrepresenting the true
               data-generating distribution.
     Detection: df.duplicated().sum()
     Fix      : Keep only the first occurrence of each duplicate; drop the rest.

  C) DATA-TYPE VALIDATION
     Problem : Columns that should be numeric may be read as strings if the CSV
               contains stray characters (e.g., commas inside numbers, currency
               symbols, whitespace).  Non-numeric columns cause silent errors or
               exceptions during calculations.
     Detection: df.dtypes — inspect each column type.
     Fix      : pd.to_numeric(..., errors='coerce') converts every value in the
                column to a float; anything unparseable becomes NaN, which is
                then caught and filled by step A's median imputation.

  D) OUTLIER CAPPING (Winsorisation using IQR)
     Problem : Extreme values (outliers) can dominate the least-squares loss
               function, pulling regression coefficients far from the values that
               best describe the bulk of the data, leading to high generalisation
               error.
     Detection: Interquartile Range (IQR) method.
                  Q1 = 25th percentile,  Q3 = 75th percentile
                  Lower fence = Q1 − 1.5 × IQR
                  Upper fence = Q3 + 1.5 × IQR
                Any value outside [lower fence, upper fence] is an outlier.
     Fix      : Values below the lower fence are clipped UP to the lower fence;
                values above the upper fence are clipped DOWN to the upper fence.
                This is called Winsorisation — it preserves the row (no data is
                lost) while eliminating the distorting influence of extreme points.
     NOTE     : Capping is applied ONLY to the feature columns (X), not to the
                target variable (Energy Consumption / y).  Clipping y would
                distort the very quantity the model is trained to predict.

WHY THIS ORDER?
  Missing-value imputation must come BEFORE outlier detection, because NaN
  entries would otherwise skew the computed percentiles.  Duplicate removal
  comes first of all so that imputed medians are not calculated on inflated data.

ALLOWED / PROHIBITED TOOLS (per assignment spec)
-------------------------------------------------
  ✔  Manual polynomial transformation function (written from scratch)
  ✔  sklearn.linear_model.LinearRegression  for the training phase
  ✔  sklearn.preprocessing.StandardScaler   for feature scaling
  ✗  sklearn.preprocessing.PolynomialFeatures  ← PROHIBITED
"""

# ── Standard library ──────────────────────────────────────────────────────────
import sys
import io
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Fix Windows console encoding so UTF-8 characters print correctly
if sys.stdout.encoding != 'utf-8':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

# ── Scikit-learn utilities (permitted by spec) ────────────────────────────────
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error


# ==============================================================================
# SECTION 1 — LOAD RAW DATA
# ==============================================================================
# Read the CSV into a pandas DataFrame.  All subsequent processing is done on
# this DataFrame before any values are extracted into NumPy arrays.
# ==============================================================================

RAW_CSV = "assignment1dataset (1).csv"
TARGET_COL = "Energy Consumption"

df_raw = pd.read_csv(RAW_CSV)

print("=" * 70)
print("SECTION 1 — RAW DATA")
print("=" * 70)
print(f"Shape        : {df_raw.shape}   (rows × columns)")
print(f"Columns      : {list(df_raw.columns)}")
print(f"\nFirst 5 rows:\n{df_raw.head().to_string()}")


# ==============================================================================
# SECTION 2 — DATA CLEANSING
#
# We work on a copy (df) so the original raw DataFrame is preserved for
# comparison / audit.  Each sub-step is logged so the impact is transparent.
# ==============================================================================

print("\n" + "=" * 70)
print("SECTION 2 — DATA CLEANSING")
print("=" * 70)

df = df_raw.copy()   # working copy; df_raw is never modified


# ------------------------------------------------------------------------------
# 2A — DATA-TYPE VALIDATION
#      Convert every column to numeric.  This catches CSV artefacts such as
#      leading/trailing whitespace, comma-separated thousands (e.g., "1,200"),
#      or accidental string values.  Unparseable entries become NaN and are
#      handled in step 2B.
# ------------------------------------------------------------------------------
print("\n[2A] Data-type validation — coercing all columns to numeric …")
before_dtypes = df.dtypes.copy()
for col in df.columns:
    df[col] = pd.to_numeric(df[col], errors="coerce")

changed = [c for c in df.columns if before_dtypes[c] != df.dtypes[c]]
if changed:
    print(f"     Columns whose dtype changed: {changed}")
else:
    print("     All columns were already numeric — no type changes needed.")
print(f"     Final dtypes:\n{df.dtypes.to_string()}")


# ------------------------------------------------------------------------------
# 2B — MISSING VALUE IMPUTATION
#      Count NaN per column; fill with the column MEDIAN to preserve the
#      distribution and be robust against remaining outliers.
# ------------------------------------------------------------------------------
print("\n[2B] Missing-value imputation (fill strategy: MEDIAN) …")
missing_counts = df.isnull().sum()
total_missing  = missing_counts.sum()

if total_missing == 0:
    print("     [OK] No missing values found -- dataset is complete.")
else:
    print(f"     Missing cells detected:\n{missing_counts[missing_counts > 0].to_string()}")
    for col in df.columns:
        n_missing = df[col].isnull().sum()
        if n_missing > 0:
            col_median = df[col].median()
            df[col].fillna(col_median, inplace=True)
            print(f"     → '{col}': filled {n_missing} NaN(s) with median = {col_median:.4f}")

# Verify
remaining_missing = df.isnull().sum().sum()
print(f"     Missing values after imputation: {remaining_missing}")


# ------------------------------------------------------------------------------
# 2C — DUPLICATE ROW REMOVAL
#      Identical rows do not add new information; they skew model training by
#      over-representing certain observations.
# ------------------------------------------------------------------------------
print("\n[2C] Duplicate row removal …")
n_duplicates = df.duplicated().sum()

if n_duplicates == 0:
    print("     [OK] No duplicate rows found.")
else:
    print(f"     Found {n_duplicates} duplicate row(s) — removing …")
    df = df.drop_duplicates().reset_index(drop=True)
    print(f"     Shape after deduplication: {df.shape}")


# ------------------------------------------------------------------------------
# 2D — OUTLIER CAPPING via IQR (Winsorisation) — FEATURES ONLY
#
#      Applied to every column EXCEPT the target variable (Energy Consumption).
#
#      IQR Method:
#        Q1         = 25th percentile of the column
#        Q3         = 75th percentile of the column
#        IQR        = Q3 − Q1
#        lower_fence = Q1 − 1.5 × IQR
#        upper_fence = Q3 + 1.5 × IQR
#
#      Any value < lower_fence  → replaced with lower_fence
#      Any value > upper_fence  → replaced with upper_fence
#
#      This avoids deleting rows (keeping the dataset size intact) while
#      eliminating the disproportionate influence of extreme points on the
#      least-squares objective.
# ------------------------------------------------------------------------------
print("\n[2D] Outlier capping via IQR (Winsorisation) — applied to features only …")

feature_cols = [c for c in df.columns if c != TARGET_COL]

for col in feature_cols:
    Q1  = df[col].quantile(0.25)
    Q3  = df[col].quantile(0.75)
    IQR = Q3 - Q1
    lower_fence = Q1 - 1.5 * IQR
    upper_fence = Q3 + 1.5 * IQR

    n_low  = (df[col] < lower_fence).sum()
    n_high = (df[col] > upper_fence).sum()
    n_total_outliers = n_low + n_high

    df[col] = df[col].clip(lower=lower_fence, upper=upper_fence)

    status = "[OK] none" if n_total_outliers == 0 else f"[!] {n_total_outliers} capped"
    print(f"     '{col}': Q1={Q1:.2f}, Q3={Q3:.2f}, IQR={IQR:.2f} | "
          f"fence=[{lower_fence:.2f}, {upper_fence:.2f}] | outliers: {status}")

print(f"\n     NOTE: '{TARGET_COL}' was intentionally excluded from capping.")
print(f"\n     Shape after cleansing: {df.shape}")
print("\n     === Cleansed Data Summary ===")
print(df.describe().round(2).to_string())


# ==============================================================================
# SECTION 3 — FEATURE SELECTION (Pearson Correlation)
#
# We measure how strongly each feature is linearly associated with the target.
# The Pearson correlation coefficient r ∈ [−1, +1]:
#   |r| close to 1 → strong linear relationship  → likely a useful predictor
#   |r| close to 0 → weak linear relationship     → less informative
#
# Only features with |r| > CORR_THRESHOLD are kept.  This removes noise
# features that would otherwise inflate the polynomial feature space without
# improving prediction.
#
# Constraint from spec: at least TWO features must be selected.
# ==============================================================================

print("\n" + "=" * 70)
print("SECTION 3 — FEATURE SELECTION (Pearson Correlation Filter)")
print("=" * 70)

# Compute correlation of every column with the target; exclude target itself
correlations = (
    df.corr()[TARGET_COL]
      .drop(TARGET_COL)
      .abs()
      .sort_values(ascending=False)
)

print("\nAbsolute Pearson correlation with target (Energy Consumption):")
for feat, corr_val in correlations.items():
    bar = "█" * int(corr_val * 30)
    print(f"  {feat:<25s} | r = {corr_val:.4f}  {bar}")

CORR_THRESHOLD = 0.1   # features with |r| > this threshold are selected
selected_features = correlations[correlations > CORR_THRESHOLD].index.tolist()

# Safety guard — spec requires at least 2 features
if len(selected_features) < 2:
    selected_features = correlations.index[:2].tolist()
    print(f"\n  (Safety guard: fewer than 2 features passed threshold; "
          f"top-2 selected by correlation.)")

print(f"\nCorrelation threshold : |r| > {CORR_THRESHOLD}")
print(f"Selected features     : {selected_features}  ({len(selected_features)} features)")


# ==============================================================================
# SECTION 4 — PREPARE X AND y
# ==============================================================================

X_raw = df[selected_features].values   # shape: (n_samples, n_selected_features)
y     = df[TARGET_COL].values          # shape: (n_samples,)  — NOT scaled

print("\n" + "=" * 70)
print("SECTION 4 — FEATURE MATRIX & TARGET")
print("=" * 70)
print(f"X shape : {X_raw.shape}  (samples × selected features)")
print(f"y shape : {y.shape}")


# ==============================================================================
# SECTION 5 — TRAIN / TEST SPLIT  (80 % train, 20 % test)
#
# random_state=42 fixes the random seed so results are reproducible.
# The split is performed BEFORE scaling so that test-set statistics never
# leak into the scaler fitted on training data.
# ==============================================================================

print("\n" + "=" * 70)
print("SECTION 5 — TRAIN / TEST SPLIT  (80 % / 20 %)")
print("=" * 70)

X_train_raw, X_test_raw, y_train, y_test = train_test_split(
    X_raw, y,
    test_size=0.20,
    random_state=42
)

print(f"Training samples : {X_train_raw.shape[0]}")
print(f"Testing  samples : {X_test_raw.shape[0]}")
print(f"Train ratio      : {X_train_raw.shape[0] / X_raw.shape[0]:.0%}")


# ==============================================================================
# SECTION 6 — FEATURE SCALING (StandardScaler on X only)
#
# StandardScaler transforms each feature to zero mean and unit variance:
#   z = (x − μ) / σ
#
# Why scale?
#   Polynomial features of degree d can grow very large (e.g., x^4 of a feature
#   with value 50 000 = 6.25 × 10^18).  Without scaling the resulting design
#   matrix is numerically ill-conditioned, and linear algebra routines (normal
#   equations inside LinearRegression) can produce wildly wrong coefficients.
#
# CRITICAL: The scaler is fit ONLY on the training set (fit_transform).
#   Applying it to the test set (transform) uses the training μ and σ, so no
#   test information is used during training — this prevents data leakage.
#
# y is NEVER scaled (as mandated by the spec).
# ==============================================================================

print("\n" + "=" * 70)
print("SECTION 6 — FEATURE SCALING (Z-score / StandardScaler)")
print("=" * 70)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train_raw)   # learn μ, σ from train only
X_test_scaled  = scaler.transform(X_test_raw)        # apply same μ, σ to test

print("Per-feature statistics learned from TRAINING data:")
for i, feat in enumerate(selected_features):
    print(f"  {feat:<25s} | mean = {scaler.mean_[i]:>10.4f} | std = {scaler.scale_[i]:>10.4f}")
print("\nNote: y (Energy Consumption) is NOT scaled — per assignment spec.")


# ==============================================================================
# SECTION 7 — POLYNOMIAL FEATURE TRANSFORMATION (FROM SCRATCH)
#
# PURPOSE
#   Linear regression fits a hyperplane y = w₀ + w₁x₁ + w₂x₂ + …
#   Polynomial regression extends this by including higher-order terms
#   (x₁², x₁x₂, x₂², x₁³, …) so that the model can capture non-linear
#   relationships, while still being solved as a standard linear system
#   (linear in its *parameters*).
#
# FUNCTION: transform_poly(X, degree)
#   Input  : X     — 2-D NumPy array of shape (n_samples, n_features)
#             degree — integer ≥ 1  (dynamic, accepts any value)
#   Output : X_poly — 2-D array of shape (n_samples, n_poly_cols)
#
# COLUMN STRUCTURE (example: 2 features [x₀, x₁], degree = 2)
#   Degree 0 → [1]                    (bias / intercept column)
#   Degree 1 → [x₀,  x₁]             (original features)
#   Degree 2 → [x₀², x₀x₁, x₁²]     (all degree-2 monomials)
#   Total    → 6 columns
#
# GENERAL FORMULA (n features, degree d):
#   Number of columns = C(n + d, d) = (n+d)! / (n! × d!)
#
# ALGORITHM
#   For each degree k from 1 to d:
#     Generate every combination WITH replacement of length k from feature
#     indices {0, 1, …, n-1}.  For each combination (i, j, …) compute the
#     element-wise product  X[:, i] * X[:, j] * …  and append it as a column.
#   The combinations-with-replacement enumeration is implemented manually
#   (no itertools, no PolynomialFeatures) via a recursive generator.
#
# WHY combinations WITH replacement?
#   We want monomials like x₀², x₀²x₁, etc. (same feature raised to a power),
#   which require repeated selection of the same index.  Without replacement
#   we would only get interaction terms (x₀x₁) and miss pure power terms (x₀²).
# ==============================================================================

def transform_poly(X: np.ndarray, degree: int) -> np.ndarray:
    """
    Transform feature matrix X into polynomial features up to `degree`.

    This function is implemented entirely from scratch — no PolynomialFeatures
    or similar library helper is used, in compliance with the assignment spec.

    Parameters
    ----------
    X : np.ndarray, shape (n_samples, n_features)
        Input feature matrix.  Values should ideally be scaled beforehand to
        avoid numerical overflow at higher polynomial degrees.
    degree : int
        Maximum polynomial degree to expand to.  Must be >= 1.
        The function is *dynamic*: it accepts any positive integer.

    Returns
    -------
    X_poly : np.ndarray, shape (n_samples, n_poly_cols)
        Expanded feature matrix.  Column layout:
          [ 1 | degree-1 terms | degree-2 terms | … | degree-d terms ]
        A single column of ones (degree 0) is always prepended regardless of
        the number of original features or the degree requested.

    Raises
    ------
    ValueError
        If degree < 1 or X is not 2-dimensional.

    Examples
    --------
    >>> X = np.array([[1, 2], [3, 4]])
    >>> transform_poly(X, degree=2)
    # Returns shape (2, 6):
    # [1, x0, x1, x0^2, x0*x1, x1^2] for each row
    """
    if X.ndim != 2:
        raise ValueError(f"X must be 2-D, got {X.ndim}-D array.")
    if degree < 1:
        raise ValueError(f"degree must be >= 1, got {degree}.")

    n_samples, n_features = X.shape
    feature_indices = list(range(n_features))

    # ------------------------------------------------------------------
    # Inner helper: combinations with replacement (manual, no itertools)
    # ------------------------------------------------------------------
    def combos_with_replacement(items: list, k: int):
        """
        Recursively yield all tuples of length `k` drawn from `items`
        with replacement, in non-decreasing index order.

        Parameters
        ----------
        items : list of int  — available feature indices (e.g. [0, 1, 2])
        k     : int          — how many indices to pick (= current degree)

        Yields
        ------
        tuple of ints — a combination such as (0,), (0, 1), (1, 1), etc.

        How it works
        ------------
        Base case  : k == 0  → yield the empty tuple ().
        Recursive  : For each start index i, pick items[i] and recurse on
                     items[i:]  (same position onwards, allowing repeats)
                     with k-1 remaining slots.  Prepend items[i] to every
                     yielded sub-tuple.
        """
        if k == 0:
            yield ()
            return
        for i, item in enumerate(items):
            for rest in combos_with_replacement(items[i:], k - 1):
                yield (item,) + rest

    # ------------------------------------------------------------------
    # Build polynomial columns
    # ------------------------------------------------------------------
    # Start with the bias column (degree 0) — always present
    poly_cols = [np.ones((n_samples, 1))]

    for deg in range(1, degree + 1):
        for combo in combos_with_replacement(feature_indices, deg):
            # Multiply the chosen feature columns element-wise.
            # combo = (i, j, …)  → column = X[:,i] * X[:,j] * …
            col = np.ones(n_samples)
            for idx in combo:
                col = col * X[:, idx]
            poly_cols.append(col.reshape(-1, 1))

    return np.hstack(poly_cols)


# ── Self-test ──────────────────────────────────────────────────────────────────
# Verify correctness with a manually checkable tiny example before using in
# the main pipeline.  For 2 features and degree 2 the expected columns are:
#   [1, x0, x1, x0^2, x0*x1, x1^2]  →  6 columns
print("\n" + "=" * 70)
print("SECTION 7 — POLYNOMIAL TRANSFORMATION SELF-TEST")
print("=" * 70)

_X_test = np.array([[2.0, 3.0]])          # one sample, two features
_poly   = transform_poly(_X_test, degree=2)
# Expected row: [1, 2, 3, 4, 6, 9]
_expected = np.array([[1, 2, 3, 4, 6, 9]], dtype=float)
assert np.allclose(_poly, _expected), (
    f"Self-test FAILED: expected {_expected}, got {_poly}"
)
print(f"  Input        : {_X_test}")
print(f"  Degree-2 out : {_poly}")
print(f"  Expected     : {_expected}")
print("  [OK] Self-test PASSED -- transform_poly is working correctly.")


# ==============================================================================
# SECTION 8 — ITERATIVE DEGREE TESTING  (degrees 1 – 4)
#
# The model is trained and evaluated for each polynomial degree in
# DEGREES_TO_TEST.  Both train and test MSE are recorded so we can observe:
#   - Underfitting (degree too low)  → high train MSE and high test MSE
#   - Good fit     (optimal degree)  → low train MSE and low test MSE
#   - Overfitting  (degree too high) → very low train MSE but rising test MSE
#
# LinearRegression with fit_intercept=False is used because transform_poly
# already prepends a column of ones that serves as the intercept term.
# Adding a second intercept inside LinearRegression would introduce
# multi-collinearity.
# ==============================================================================

print("\n" + "=" * 70)
print("SECTION 8 — ITERATIVE DEGREE TESTING")
print("=" * 70)

DEGREES_TO_TEST = list(range(1, 26))   # degrees 1 through 25
results = {}   # degree → {"train_mse": float, "test_mse": float, "n_cols": int}

print(f"\n{'':>10} | {'Trainig MSE':>16} | {'Test MSE':>16}")
print("-" * 50)

for deg in DEGREES_TO_TEST:
    # Step 1: Expand features to polynomial degree
    X_train_poly = transform_poly(X_train_scaled, deg)
    X_test_poly  = transform_poly(X_test_scaled,  deg)

    # Step 2: Fit linear regression on the expanded training set
    #         fit_intercept=False because bias column is already included
    model = LinearRegression(fit_intercept=False)
    model.fit(X_train_poly, y_train)

    # Step 3: Predict on both train and test
    y_pred_train = model.predict(X_train_poly)
    y_pred_test  = model.predict(X_test_poly)

    # Step 4: Compute Mean Squared Error
    train_mse = mean_squared_error(y_train, y_pred_train)
    test_mse  = mean_squared_error(y_test,  y_pred_test)

    results[deg] = {
        "train_mse": train_mse,
        "test_mse":  test_mse,
        "n_cols":    X_train_poly.shape[1],
        "model":     model,
    }

    print(f"{deg}- Degree {deg:<4} | "
          f"{train_mse:>16.4f} | {test_mse:>16.4f}")


# ==============================================================================
# SECTION 9 — IDENTIFY BEST DEGREE
#
# Report both the degree with the lowest Training MSE and the degree with the
# lowest Test MSE, matching the expected output format.
# ==============================================================================

print("\n" + "=" * 70)
print("SECTION 9 — BEST DEGREE SUMMARY")
print("=" * 70)

best_train_degree = min(results, key=lambda d: results[d]["train_mse"])
best_test_degree  = min(results, key=lambda d: results[d]["test_mse"])
best_test_mse     = results[best_test_degree]["test_mse"]

print(f"  Best Train degree : {best_train_degree}")
print(f"  Best Test  degree : {best_test_degree}")
print(f"  Best Test MSE     : {best_test_mse:,.4f}")


# ==============================================================================
# SECTION 10 — VISUALISATION
#
# Plot polynomial degree (X-axis) vs. Train and Test MSE (Y-axis).
# Matches the style from out.pdf:
#   - Train MSE: blue dashed line, square markers
#   - Test MSE : red solid line, square markers
#   - Title    : "Polynomial Degree vs MSE"
#   - No grid, no vertical best-degree line
# ==============================================================================

print("\n" + "=" * 70)
print("SECTION 10 — VISUALISATION")
print("=" * 70)

degrees_list   = list(results.keys())
train_mse_list = [results[d]["train_mse"] for d in degrees_list]
test_mse_list  = [results[d]["test_mse"]  for d in degrees_list]

fig, ax = plt.subplots(figsize=(9, 6))

# Train MSE — blue dashed line with square markers
ax.plot(degrees_list, train_mse_list,
        marker="s", linestyle="--", linewidth=2.0, markersize=8,
        label="Train MSE", color="blue")

# Test MSE — red solid line with square markers
ax.plot(degrees_list, test_mse_list,
        marker="s", linestyle="-", linewidth=2.0, markersize=8,
        label="Test MSE", color="red")

ax.set_xlabel("Polynomial Degree", fontsize=13)
ax.set_ylabel("Mean Squared Error", fontsize=13)
ax.set_title("Polynomial Degree vs MSE", fontsize=14)
ax.set_xticks(degrees_list)
ax.tick_params(labelsize=11)
ax.legend(fontsize=11)
fig.tight_layout()

OUTPUT_PNG = "degree_vs_mse.png"
fig.savefig(OUTPUT_PNG, dpi=150)
plt.show()
print(f"  Plot saved to '{OUTPUT_PNG}'")

print(f"\nBEST MSE DEGREE {best_train_degree} IN TRAINIG AND DEGREE {best_test_degree} IN TEST")

print("\n" + "=" * 70)
print("DONE — Polynomial Regression pipeline complete.")
print("=" * 70)
