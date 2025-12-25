# Variable Relationship Analyzer

A Flask web application that analyzes relationships between variables in CSV files using statistical analysis and visualization.

## Features

- Upload CSV files via file dialog or paste data directly
- **Dark/Light mode toggle** - Switch between themes with persistent preference
- Automatic correlation analysis between all variable pairs
- Advanced best fit equation calculation:
  - Polynomials up to 6th degree
  - Logarithmic relationships: y = L₀ * log(polynomial up to 2)
  - Exponential relationships: y = E₀ * e^(polynomial up to 2)
  - Inverse relationships: y = I₀ / (polynomial up to 2)
  - Sum of sines: y = Σ(i=1 to 6) S_i * sin(a_i * x + b_i)
  - All models include constant scaling coefficients for better fit accuracy
- Automatically selects the best model based on R² score
- **Export all tested models** - Download a detailed report of all tested models sorted by R² score
- Interactive visualizations with scatter plots and trend lines
- Statistical metrics: correlation coefficient, p-value, R² score, model type

## Features in Detail

### Model Export
Each relationship analysis includes an "Export All Models" button that generates a comprehensive text report containing:
- All tested models ranked by R² score (highest to lowest)
- Model type, degree, R² score, coefficient values, and equations
- Summary statistics including correlation and p-value
- Best model identification

### Model Types
The application tests multiple relationship types:
- **Polynomial**: Up to 6th degree polynomials
- **Exponential**: `y = E₀ * e^(polynomial)` with scaling coefficient
- **Logarithmic**: `y = L₀ * log(polynomial)` with scaling coefficient
- **Inverse**: `y = I₀ / (polynomial)` with scaling coefficient
- **Sum of Sines**: `y = Σ(i=1 to n) S_i * sin(a_i * x + b_i)` where n can be up to 6 terms
  - Example: `y = 2.0*sin(2.0*x+1.0) + 0.1*sin(10.0*x+3.0)`

## Documentation

For a detailed explanation of how the algorithm finds the best equation, see [ALGORITHM_EXPLANATION.md](ALGORITHM_EXPLANATION.md). This document covers:
- Complete algorithm flow
- Mathematical details of each model type
- R² score calculation
- Model selection process
- Examples and use cases

## Installation

### Windows
Run the setup script:
```bash
setup.bat
```

### Linux/Mac
Run the setup script:
```bash
chmod +x setup.sh
./setup.sh
```

### Manual Setup
1. Create virtual environment:
```bash
python -m venv .venv
```

2. Activate virtual environment:
   - Windows: `.venv\Scripts\activate`
   - Linux/Mac: `source .venv/bin/activate`

3. Install dependencies:
```bash
pip install -r requirements.txt
```

## Running the Application

Make sure your virtual environment is activated, then:
```bash
python app.py
```

Then open your browser and navigate to `http://localhost:5000`

## Example CSV Files

The `data/` directory contains sample CSV files:
- `linear_relationship.csv` - Simple linear relationship
- `quadratic_relationship.csv` - Quadratic relationship
- `cubic_relationship.csv` - Cubic relationship
- `exponential_relationship.csv` - Exponential relationship (y ∝ e^x)
- `inverse_relationship.csv` - Inverse relationship (y ∝ 1/x)
- `sum_sines_relationship.csv` - Sum of sine functions (oscillatory data)
- `normal_distribution.csv` - Normal distribution data (bell curve)
- `multiple_variables.csv` - Multiple variables (volume, pressure, temperature)

## CSV Format

Your CSV file should have:
- A header row with variable names
- At least 2 columns (variables)
- Numeric data in each column

Example:
```
var x,var y
3,5
8,7
12,9
```

