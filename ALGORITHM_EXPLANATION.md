# Algorithm Explanation: Best Fit Equation Finding

This document provides a detailed explanation of how the Variable Relationship Analyzer finds the best equation to describe the relationship between variables.

## Overview

The algorithm systematically tests multiple mathematical relationship types between pairs of variables and selects the one with the highest R² (coefficient of determination) score. The R² score measures how well the model explains the variance in the data, with values closer to 1.0 indicating a better fit.

## Algorithm Flow

```
For each pair of variables (var1, var2):
  1. Clean data (remove NaN values)
  2. Calculate Pearson correlation coefficient
  3. Test all model types:
     a. Polynomial models (degrees 1-6)
     b. Logarithmic models (degrees 1-2)
     c. Exponential models (degrees 1-2)
     d. Inverse models (degrees 1-2)
  4. For each model:
     - Fit the model to the data
     - Calculate R² score
     - Store model information
  5. Select model with highest R² score
  6. Generate equation string
  7. Create visualization
```

## Model Types Explained

### 1. Polynomial Models

**Range:** Degrees 1 through 6

**Mathematical Form:**
- Degree 1: `y = a₁x + a₀`
- Degree 2: `y = a₂x² + a₁x + a₀`
- Degree 3: `y = a₃x³ + a₂x² + a₁x + a₀`
- ...
- Degree 6: `y = a₆x⁶ + a₅x⁵ + ... + a₁x + a₀`

**Fitting Process:**
1. Use `PolynomialFeatures` to transform input `x` into polynomial features
   - For degree `d`, creates features: `[1, x, x², x³, ..., xᵈ]`
2. Apply `LinearRegression` to fit coefficients
3. Predict `y` values using the fitted polynomial
4. Calculate R² score comparing predicted vs actual `y` values

**Example:**
For degree 2 polynomial with data points (1,2), (2,5), (3,10):
- Features: `[1, x, x²]` → `[[1,1,1], [1,2,4], [1,3,9]]`
- Fit linear regression: `y = 1.0x² + 0.0x + 1.0`
- Equation: `y = 1.0000x² + 1.0000`

**When to Use:**
- Linear relationships (degree 1)
- Quadratic relationships (degree 2)
- Higher-order polynomial relationships
- Flexible for capturing curves and bends in data

---

### 2. Logarithmic Models

**Range:** Polynomial degrees 1-2 inside logarithm

**Mathematical Form:**
- Degree 1: `y = L₀ * log(a₁x + a₀)`
- Degree 2: `y = L₀ * log(a₂x² + a₁x + a₀)`

Where `L₀` is a constant scaling coefficient.

**Fitting Process:**
1. **Non-Linear Optimization:**
   - Use `scipy.optimize.curve_fit` for non-linear least squares fitting
   - Define function: `y = L₀ * log(a₂x² + a₁x + a₀)`
   - Initial guess: `L₀ ≈ 1.0`, polynomial coefficients ≈ 1.0
2. **Ensuring Positivity:**
   - Check if polynomial `p(x) = a₂x² + a₁x + a₀` is always positive
   - If minimum value ≤ 0, add a shift constant to make it positive
   - This ensures `log(polynomial)` is always defined
3. **Fitting:**
   - Optimize parameters `[L₀, a₂, a₁, a₀]` (or `[L₀, a₁, a₀]` for degree 1)
   - Minimize sum of squared residuals
4. **Prediction:**
   - Use fitted parameters: `y_pred = L₀ * log(a₂x² + a₁x + a₀ + shift)`
5. **R² Calculation:**
   - Compare `y_pred` with actual `y` values

**Mathematical Justification:**
```
Given: y = L₀ * log(p(x)) where p(x) is a polynomial
We need: p(x) > 0 for all x (logarithm domain requirement)

Solution:
1. Use non-linear optimization to fit all parameters
2. Ensure p(x) > 0 by adding shift if needed
3. Result: y = L₀ * log(p(x) + shift)
```

**Why Non-Linear Fitting:**
- The coefficient `L₀` cannot be separated through transformation
- Non-linear optimization allows fitting all parameters together
- More flexible than linearized approaches

**Example:**
For data where `y` grows logarithmically:
- Original: `y = [0.69, 1.10, 1.39, 1.61]` (approximately log(x))
- Transform: `exp(y) = [2.0, 3.0, 4.0, 5.0]`
- Fit: `exp(y) = 1.0x + 1.0`
- Result: `y = log(1.0x + 1.0)`

**When to Use:**
- When `y` increases/decreases at a decreasing rate
- Saturation effects
- Diminishing returns relationships

---

### 3. Exponential Models

**Range:** Polynomial degrees 1-2 in exponent

**Mathematical Form:**
- Degree 1: `y = E₀ * e^(a₁x + a₀)`
- Degree 2: `y = E₀ * e^(a₂x² + a₁x + a₀)`

Where `E₀` is a constant scaling coefficient.

**Fitting Process:**
1. **Data Validation:**
   - Check that all `y` values are positive (required for logarithm)
   - If any `y ≤ 0`, skip this model type
2. **Non-Linear Optimization:**
   - Use `scipy.optimize.curve_fit` for non-linear least squares fitting
   - Define function: `y = E₀ * exp(a₂x² + a₁x + a₀)`
   - Initial guess: `E₀ ≈ mean(y)`, polynomial coefficients ≈ small values
3. **Fitting:**
   - Optimize parameters `[E₀, a₂, a₁, a₀]` (or `[E₀, a₁, a₀]` for degree 1)
   - Minimize sum of squared residuals between actual and predicted `y`
4. **Prediction:**
   - Use fitted parameters: `y_pred = E₀ * exp(a₂x² + a₁x + a₀)`
5. **R² Calculation:**
   - Compare `y_pred` with actual `y` values

**Mathematical Justification:**
```
Given: y = E₀ * e^(p(x)) where p(x) is a polynomial
This cannot be linearized like the previous approach
Solution: Use non-linear optimization to fit all parameters simultaneously
Result: y = E₀ * e^(a₂x² + a₁x + a₀)
```

**Why Non-Linear Fitting:**
- The coefficient `E₀` cannot be separated through logarithmic transformation
- Non-linear optimization allows fitting all parameters together
- More accurate than linearized approaches when scaling is important

**Example:**
For exponential growth data:
- Original: `y = [2.72, 7.39, 20.09, 54.60]` (approximately e^x)
- Transform: `ln(y) = [1.0, 2.0, 3.0, 4.0]`
- Fit: `ln(y) = 1.0x + 0.0`
- Result: `y = e^(1.0x)`

**When to Use:**
- Exponential growth or decay
- Compound interest relationships
- Population growth models
- Radioactive decay

---

### 4. Inverse Models

**Range:** Polynomial degrees 1-2 in denominator

**Mathematical Form:**
- Degree 1: `y = I₀ / (a₁x + a₀)`
- Degree 2: `y = I₀ / (a₂x² + a₁x + a₀)`

Where `I₀` is a constant scaling coefficient.

**Fitting Process:**
1. **Data Validation:**
   - Check that all `y` values are non-zero (required for reciprocal)
   - If any `y = 0`, skip this model type
2. **Non-Linear Optimization:**
   - Use `scipy.optimize.curve_fit` for non-linear least squares fitting
   - Define function: `y = I₀ / (a₂x² + a₁x + a₀)`
   - Initial guess: `I₀ ≈ mean(y)`, polynomial coefficients ≈ 1.0
3. **Fitting:**
   - Optimize parameters `[I₀, a₂, a₁, a₀]` (or `[I₀, a₁, a₀]` for degree 1)
   - Minimize sum of squared residuals
   - Handle division by zero by setting minimum threshold for denominator
4. **Prediction:**
   - Use fitted parameters: `y_pred = I₀ / (a₂x² + a₁x + a₀)`
   - Ensure denominator is never zero
5. **R² Calculation:**
   - Compare `y_pred` with actual `y` values

**Mathematical Justification:**
```
Given: y = I₀ / p(x) where p(x) is a polynomial
This cannot be linearized like the previous approach
Solution: Use non-linear optimization to fit all parameters simultaneously
Result: y = I₀ / (a₂x² + a₁x + a₀)
```

**Why Non-Linear Fitting:**
- The coefficient `I₀` cannot be separated through reciprocal transformation
- Non-linear optimization allows fitting all parameters together
- More accurate than linearized approaches when scaling is important

**Example:**
For inverse relationship:
- Original: `y = [10.0, 5.0, 3.33, 2.5]` (approximately 10/x)
- Transform: `1/y = [0.1, 0.2, 0.3, 0.4]`
- Fit: `1/y = 0.1x + 0.0`
- Result: `y = 1/(0.1x) = 10/x`

**When to Use:**
- Inverse proportionality
- Hyperbolic relationships
- Relationships where one variable decreases as the other increases
- Physics relationships (e.g., pressure-volume at constant temperature)

---

### 5. Sum of Sines Models

**Range:** 1 to 6 sine terms

**Mathematical Form:**
- 1 term: `y = S₁ * sin(a₁x + b₁)`
- 2 terms: `y = S₁ * sin(a₁x + b₁) + S₂ * sin(a₂x + b₂)`
- ...
- 6 terms: `y = Σ(i=1 to 6) S_i * sin(a_i * x + b_i)`

**Fitting Process:**
1. **Non-Linear Optimization:**
   - Use `scipy.optimize.curve_fit` for non-linear least squares fitting
   - Define function: `y = Σ(i=1 to n) S_i * sin(a_i * x + b_i)`
   - For n terms, there are 3n parameters: `[S₁, a₁, b₁, S₂, a₂, b₂, ..., Sₙ, aₙ, bₙ]`
   - Initial guess: distribute amplitude across terms, use different frequencies
2. **Fitting:**
   - Optimize all parameters simultaneously
   - Minimize sum of squared residuals
3. **Prediction:**
   - Use fitted parameters: `y_pred = Σ S_i * sin(a_i * x + b_i)`
4. **R² Calculation:**
   - Compare `y_pred` with actual `y` values

**Mathematical Justification:**
```
Given: y = Σ(i=1 to n) S_i * sin(a_i * x + b_i)
This is a Fourier-like series with polynomial phase shifts
Each term has:
- Amplitude: S_i (scaling coefficient)
- Frequency: a_i (angular frequency)
- Phase: b_i (phase shift)

Solution: Use non-linear optimization to fit all parameters
Result: y = S₁*sin(a₁x+b₁) + S₂*sin(a₂x+b₂) + ... + Sₙ*sin(aₙx+bₙ)
```

**Example:**
For oscillatory data:
- Original: `y = [0.0, 1.0, 0.0, -1.0, 0.0, 1.0, ...]` (sine wave)
- Fit: `y = 1.0*sin(1.0*x + 0.0)`
- For more complex: `y = 2.0*sin(2.0*x+1.0) + 0.1*sin(10.0*x+3.0)`

**When to Use:**
- Periodic or oscillatory data
- Signal processing applications
- Wave analysis
- Fourier-like decompositions
- Multiple frequency components

**Parameter Count:**
- 1 term: 3 parameters (S₁, a₁, b₁)
- 2 terms: 6 parameters
- 3 terms: 9 parameters
- ...
- 6 terms: 18 parameters

**Note:** The algorithm tests all combinations from 1 to 6 terms and selects the best fit based on R² score.

---

## R² Score Calculation

The R² (coefficient of determination) score measures how well the model fits the data:

```
R² = 1 - (SS_res / SS_tot)

Where:
- SS_res = Σ(y_actual - y_predicted)²  (Sum of Squares of Residuals)
- SS_tot = Σ(y_actual - y_mean)²      (Total Sum of Squares)
```

**Interpretation:**
- **R² = 1.0**: Perfect fit (model explains 100% of variance)
- **R² = 0.0**: Model performs as well as just predicting the mean
- **R² < 0.0**: Model performs worse than predicting the mean
- **Higher R² = Better fit**

**Why R² is Used:**
- Normalized metric (0 to 1 scale)
- Allows comparison across different model types
- Independent of data scale
- Standard measure in regression analysis

---

## Model Selection Process

The algorithm selects the best model using the following criteria:

1. **Test All Models:**
   - Polynomial: 6 models (degrees 1-6)
   - Logarithmic: 2 models (degrees 1-2)
   - Exponential: 2 models (degrees 1-2)
   - Inverse: 2 models (degrees 1-2)
   - Sum of Sines: 6 models (1-6 terms)
   - **Total: 18 models tested per variable pair**

2. **Calculate R² for Each:**
   - Each model is fitted to the data
   - R² score is calculated
   - Invalid models (due to data constraints) are skipped

3. **Select Best Model:**
   - Compare all R² scores
   - Select model with highest R²
   - This ensures the best fit regardless of model type

4. **Handle Edge Cases:**
   - If no valid models found, skip the variable pair
   - If R² is negative or very low, still report it (transparency)

---

## Data Preprocessing

Before fitting any models, the data undergoes preprocessing:

1. **Remove NaN Values:**
   ```python
   mask = ~(np.isnan(x) | np.isnan(y))
   x_clean = x[mask]
   y_clean = y[mask]
   ```

2. **Minimum Data Requirement:**
   - Require at least 3 data points
   - Fewer points cannot reliably fit models

3. **Data Validation:**
   - Exponential models: Check `y > 0`
   - Inverse models: Check `y ≠ 0`
   - Logarithmic models: Check for overflow in `exp(y)`

---

## Equation String Generation

After selecting the best model, the algorithm generates a human-readable equation:

**Polynomial:**
- Format: `y = a₆x⁶ + a₅x⁵ + ... + a₁x + a₀`
- Only includes non-zero coefficients
- Handles negative coefficients (replaces "+ -" with "-")

**Exponential:**
- Format: `y = e^(a₂x² + a₁x + a₀)`
- Shows polynomial in exponent

**Logarithmic:**
- Format: `y = log(a₂x² + a₁x + a₀)`
- Shows polynomial inside logarithm
- Includes shift if applied

**Inverse:**
- Format: `y = 1/(a₂x² + a₁x + a₀)`
- Shows polynomial in denominator

---

## Visualization

For each selected model, a plot is generated:

1. **Scatter Plot:**
   - Original data points shown as dots
   - Alpha transparency for overlapping points

2. **Best Fit Curve:**
   - Predicted values plotted as a smooth curve
   - Red line with R² score in legend

3. **Labels:**
   - X-axis: Variable 1 name
   - Y-axis: Variable 2 name
   - Title: Variable names and equation

4. **Grid:**
   - Light grid for easier reading

---

## Performance Considerations

**Computational Complexity:**
- For `n` variables: `n(n-1)/2` pairs to analyze
- For each pair: 12 models tested
- Each model: O(m) where m is number of data points
- **Overall: O(n² × m × 12)** ≈ O(n²m)

**Optimization:**
- Early termination not used (want best model)
- Parallel processing possible but not implemented
- Caching not implemented (each analysis is independent)

---

## Limitations and Considerations

1. **Overfitting:**
   - Higher degree polynomials can overfit
   - R² may be misleading with few data points
   - Consider cross-validation for production use

2. **Data Requirements:**
   - Need sufficient data points (minimum 3, recommended 10+)
   - Outliers can significantly affect fits
   - Missing values are removed (may reduce sample size)

3. **Model Assumptions:**
   - Polynomials assume smooth, continuous relationships
   - Exponential assumes positive values
   - Inverse assumes non-zero values
   - Logarithmic may require data shifting

4. **Interpretability:**
   - Higher degree polynomials are harder to interpret
   - Complex equations may not have physical meaning
   - Always consider domain knowledge

---

## Example Workflow

**Input Data:**
```
x: [1, 2, 3, 4, 5]
y: [2.72, 7.39, 20.09, 54.60, 148.41]
```

**Step 1: Test Polynomial Models**
- Degree 1: R² = 0.85
- Degree 2: R² = 0.92
- Degree 3: R² = 0.95
- ...

**Step 2: Test Exponential Models**
- Degree 1: R² = 0.99
- Degree 2: R² = 0.99

**Step 3: Test Other Models**
- Logarithmic: R² = 0.65
- Inverse: R² = 0.40
- Sum of Sines (1 term): R² = 0.30
- Sum of Sines (2 terms): R² = 0.45
- ...

**Step 4: Select Best**
- Exponential (degree 1) has highest R² = 0.99
- Selected model: `y = e^(1.0x + 0.0)`

**Step 5: Generate Output**
- Equation: `y = e^(1.0000x + 0.0000)`
- R²: 0.99
- Plot with scatter points and exponential curve

---

## Conclusion

The algorithm provides a comprehensive approach to finding the best mathematical relationship between variables by:

1. Testing multiple relationship types
2. Using appropriate transformations for each type
3. Selecting based on objective R² metric
4. Handling edge cases and data constraints
5. Providing clear, interpretable results

This systematic approach ensures that the best possible model is found for each variable pair, regardless of the underlying relationship type.

