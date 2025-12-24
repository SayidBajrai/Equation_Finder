from flask import Flask, render_template, request, jsonify
import pandas as pd
import numpy as np
import json
import io
from scipy import stats
from scipy.optimize import curve_fit
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
import base64
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

app = Flask(__name__)

def fit_polynomial(x, y, degree):
    """Fit polynomial model and return model, features, r2, and equation"""
    try:
        poly_features = PolynomialFeatures(degree=degree)
        x_poly = poly_features.fit_transform(x.reshape(-1, 1))
        model = LinearRegression()
        model.fit(x_poly, y)
        y_pred = model.predict(x_poly)
        r2 = r2_score(y, y_pred)
        
        coefficients = model.coef_
        intercept = model.intercept_
        
        # Generate equation string
        terms = []
        for i in range(degree, 0, -1):
            coef = coefficients[i]
            if abs(coef) > 1e-10:
                if i == 1:
                    terms.append(f"{coef:.4f}x")
                else:
                    terms.append(f"{coef:.4f}x^{i}")
        
        if abs(intercept) > 1e-10:
            terms.append(f"{intercept:.4f}")
        
        equation = "y = " + " + ".join(terms).replace("+ -", "- ")
        
        return {
            'model': model,
            'poly_features': poly_features,
            'r2': r2,
            'equation': equation,
            'model_type': 'polynomial',
            'degree': degree
        }
    except:
        return None

def fit_logarithmic(x, y, degree):
    """Fit y = L₀ * log(polynomial up to 2) using non-linear optimization"""
    try:
        # Define the function to fit: y = L₀ * log(a₂x² + a₁x + a₀)
        # We need to ensure the polynomial is always positive
        if degree == 1:
            def log_func(x_data, L0, a1, a0):
                poly = a1 * x_data + a0
                # Ensure polynomial is positive by adding a shift
                min_poly = np.min(poly)
                if min_poly <= 0:
                    shift = abs(min_poly) + 1e-6
                    poly = poly + shift
                    a0 = a0 + shift
                return L0 * np.log(np.maximum(poly, 1e-10))
            p0 = [1.0, 1.0, 1.0]  # Initial guess
        else:  # degree == 2
            def log_func(x_data, L0, a2, a1, a0):
                poly = a2 * x_data**2 + a1 * x_data + a0
                # Ensure polynomial is always positive
                min_poly = np.min(poly)
                if min_poly <= 0:
                    shift = abs(min_poly) + 1e-6
                    poly = poly + shift
                    a0 = a0 + shift
                return L0 * np.log(np.maximum(poly, 1e-10))
            p0 = [1.0, 0.1, 1.0, 1.0]  # Initial guess
        
        # Fit using curve_fit
        popt, _ = curve_fit(log_func, x, y, p0=p0, maxfev=5000)
        
        # Recalculate with final parameters to ensure polynomial is positive
        if degree == 1:
            a1, a0 = popt[1], popt[2]
            poly = a1 * x + a0
            min_poly = np.min(poly)
            if min_poly <= 0:
                shift = abs(min_poly) + 1e-6
                a0 = a0 + shift
                popt[2] = a0
        else:
            a2, a1, a0 = popt[1], popt[2], popt[3]
            poly = a2 * x**2 + a1 * x + a0
            min_poly = np.min(poly)
            if min_poly <= 0:
                shift = abs(min_poly) + 1e-6
                a0 = a0 + shift
                popt[3] = a0
        
        # Predict and calculate R²
        y_pred = log_func(x, *popt)
        r2 = r2_score(y, y_pred)
        
        L0 = popt[0]
        
        # Generate equation string
        if degree == 1:
            a1, a0 = popt[1], popt[2]
            equation = f"y = {L0:.4f} * log({a1:.4f}x + {a0:.4f})"
        else:
            a2, a1, a0 = popt[1], popt[2], popt[3]
            equation = f"y = {L0:.4f} * log({a2:.4f}x² + {a1:.4f}x + {a0:.4f})"
        
        return {
            'model': log_func,
            'params': popt,
            'r2': r2,
            'equation': equation,
            'model_type': 'logarithmic',
            'degree': degree,
            'transform': 'log_with_coeff',
            'L0': L0
        }
    except:
        return None

def fit_exponential(x, y, degree):
    """Fit y = E₀ * e^(polynomial up to 2) using non-linear optimization"""
    try:
        # Check if all y values are positive
        if np.any(y <= 0):
            return None
        
        # Define the function to fit: y = E₀ * exp(a₂x² + a₁x + a₀)
        if degree == 1:
            def exp_func(x_data, E0, a1, a0):
                return E0 * np.exp(a1 * x_data + a0)
            p0 = [np.mean(y), 0.1, 0.0]  # Initial guess
        else:  # degree == 2
            def exp_func(x_data, E0, a2, a1, a0):
                return E0 * np.exp(a2 * x_data**2 + a1 * x_data + a0)
            p0 = [np.mean(y), 0.01, 0.1, 0.0]  # Initial guess
        
        # Fit using curve_fit
        popt, _ = curve_fit(exp_func, x, y, p0=p0, maxfev=5000)
        
        # Predict and calculate R²
        y_pred = exp_func(x, *popt)
        r2 = r2_score(y, y_pred)
        
        E0 = popt[0]
        
        # Generate equation string
        if degree == 1:
            a1, a0 = popt[1], popt[2]
            equation = f"y = {E0:.4f} * e^({a1:.4f}x + {a0:.4f})"
        else:
            a2, a1, a0 = popt[1], popt[2], popt[3]
            equation = f"y = {E0:.4f} * e^({a2:.4f}x² + {a1:.4f}x + {a0:.4f})"
        
        return {
            'model': exp_func,
            'params': popt,
            'r2': r2,
            'equation': equation,
            'model_type': 'exponential',
            'degree': degree,
            'transform': 'exp_with_coeff',
            'E0': E0
        }
    except:
        return None

def fit_inverse(x, y, degree):
    """Fit y = I₀ / (polynomial up to 2) using non-linear optimization"""
    try:
        # Check if all y values are non-zero
        if np.any(y == 0):
            return None
        
        # Define the function to fit: y = I₀ / (a₂x² + a₁x + a₀)
        if degree == 1:
            def inv_func(x_data, I0, a1, a0):
                denom = a1 * x_data + a0
                # Avoid division by zero
                denom = np.where(np.abs(denom) < 1e-10, np.sign(denom) * 1e-10, denom)
                return I0 / denom
            p0 = [np.mean(y), 1.0, 1.0]  # Initial guess
        else:  # degree == 2
            def inv_func(x_data, I0, a2, a1, a0):
                denom = a2 * x_data**2 + a1 * x_data + a0
                # Avoid division by zero
                denom = np.where(np.abs(denom) < 1e-10, np.sign(denom) * 1e-10, denom)
                return I0 / denom
            p0 = [np.mean(y), 0.1, 1.0, 1.0]  # Initial guess
        
        # Fit using curve_fit
        popt, _ = curve_fit(inv_func, x, y, p0=p0, maxfev=5000)
        
        # Predict and calculate R²
        y_pred = inv_func(x, *popt)
        r2 = r2_score(y, y_pred)
        
        I0 = popt[0]
        
        # Generate equation string
        if degree == 1:
            a1, a0 = popt[1], popt[2]
            equation = f"y = {I0:.4f} / ({a1:.4f}x + {a0:.4f})"
        else:
            a2, a1, a0 = popt[1], popt[2], popt[3]
            equation = f"y = {I0:.4f} / ({a2:.4f}x² + {a1:.4f}x + {a0:.4f})"
        
        return {
            'model': inv_func,
            'params': popt,
            'r2': r2,
            'equation': equation,
            'model_type': 'inverse',
            'degree': degree,
            'transform': 'inv_with_coeff',
            'I0': I0
        }
    except:
        return None

def predict_model(x, model_info):
    """Predict y values based on model type"""
    model = model_info['model']
    model_type = model_info['model_type']
    transform = model_info.get('transform', None)
    
    if model_type == 'polynomial':
        poly_features = model_info['poly_features']
        x_poly = poly_features.transform(x.reshape(-1, 1))
        return model.predict(x_poly)
    elif model_type == 'exponential':
        if transform == 'exp_with_coeff':
            # New model with coefficient: y = E₀ * e^(polynomial)
            params = model_info['params']
            return model(x, *params)
        elif transform == 'log_y' or transform == 'ln_y':
            # Old model without coefficient (backward compatibility)
            poly_features = model_info['poly_features']
            x_poly = poly_features.transform(x.reshape(-1, 1))
            log_pred = model.predict(x_poly)
            return np.exp(log_pred)
    elif model_type == 'logarithmic':
        if transform == 'log_with_coeff':
            # New model with coefficient: y = L₀ * log(polynomial)
            params = model_info['params']
            return model(x, *params)
        elif transform == 'log_poly':
            # Old model without coefficient (backward compatibility)
            poly_features = model_info['poly_features']
            x_poly = poly_features.transform(x.reshape(-1, 1))
            poly_pred = model.predict(x_poly)
            shift = model_info.get('shift', 0)
            poly_pred = poly_pred + shift
            poly_pred = np.maximum(poly_pred, 1e-10)  # Ensure positive
            return np.log(poly_pred)
    elif model_type == 'inverse':
        if transform == 'inv_with_coeff':
            # New model with coefficient: y = I₀ / (polynomial)
            params = model_info['params']
            return model(x, *params)
        elif transform == 'inv_y':
            # Old model without coefficient (backward compatibility)
            poly_features = model_info['poly_features']
            x_poly = poly_features.transform(x.reshape(-1, 1))
            inv_pred = model.predict(x_poly)
            # Avoid division by zero
            inv_pred = np.where(np.abs(inv_pred) < 1e-10, np.sign(inv_pred) * 1e-10, inv_pred)
            return 1.0 / inv_pred
    
    # Fallback for polynomial
    poly_features = model_info.get('poly_features')
    if poly_features:
        x_poly = poly_features.transform(x.reshape(-1, 1))
        return model.predict(x_poly)
    return model(x, *model_info.get('params', []))

def analyze_relationships(df):
    """Analyze relationships between all pairs of variables"""
    results = []
    columns = df.columns.tolist()
    
    for i in range(len(columns)):
        for j in range(i + 1, len(columns)):
            var1 = columns[i]
            var2 = columns[j]
            
            x = df[var1].values
            y = df[var2].values
            
            # Remove NaN values
            mask = ~(np.isnan(x) | np.isnan(y))
            x_clean = x[mask]
            y_clean = y[mask]
            
            if len(x_clean) < 3:
                continue
            
            # Calculate correlation
            correlation, p_value = stats.pearsonr(x_clean, y_clean)
            
            # Try all model types and collect all results
            all_models = []
            best_r2 = -np.inf
            best_model_info = None
            
            # Test polynomials up to 6th degree
            for degree in range(1, 7):
                result = fit_polynomial(x_clean, y_clean, degree)
                if result:
                    all_models.append({
                        'model_type': result['model_type'],
                        'degree': result.get('degree', None),
                        'equation': result['equation'],
                        'r2_score': result['r2'],
                        'coefficient': None
                    })
                    if result['r2'] > best_r2:
                        best_r2 = result['r2']
                        best_model_info = result
            
            # Test logarithmic relationships: y ∝ log(polynomial up to 2)
            for degree in range(1, 3):
                result = fit_logarithmic(x_clean, y_clean, degree)
                if result:
                    all_models.append({
                        'model_type': result['model_type'],
                        'degree': result.get('degree', None),
                        'equation': result['equation'],
                        'r2_score': result['r2'],
                        'coefficient': result.get('L0', None)
                    })
                    if result['r2'] > best_r2:
                        best_r2 = result['r2']
                        best_model_info = result
            
            # Test exponential relationships: y ∝ e^(polynomial up to 2)
            for degree in range(1, 3):
                result = fit_exponential(x_clean, y_clean, degree)
                if result:
                    all_models.append({
                        'model_type': result['model_type'],
                        'degree': result.get('degree', None),
                        'equation': result['equation'],
                        'r2_score': result['r2'],
                        'coefficient': result.get('E0', None)
                    })
                    if result['r2'] > best_r2:
                        best_r2 = result['r2']
                        best_model_info = result
            
            # Test inverse relationships: y ∝ k/(polynomial up to 2)
            for degree in range(1, 3):
                result = fit_inverse(x_clean, y_clean, degree)
                if result:
                    all_models.append({
                        'model_type': result['model_type'],
                        'degree': result.get('degree', None),
                        'equation': result['equation'],
                        'r2_score': result['r2'],
                        'coefficient': result.get('I0', None)
                    })
                    if result['r2'] > best_r2:
                        best_r2 = result['r2']
                        best_model_info = result
            
            if best_model_info is None:
                continue
            
            # Sort all models by R² score (highest first)
            all_models.sort(key=lambda x: x['r2_score'], reverse=True)
            
            # Create plot
            plot_data = create_plot(x_clean, y_clean, best_model_info, var1, var2, best_model_info['equation'], best_r2)
            
            results.append({
                'var1': var1,
                'var2': var2,
                'correlation': float(correlation),
                'p_value': float(p_value),
                'r2_score': float(best_r2),
                'model_type': best_model_info['model_type'],
                'degree': best_model_info.get('degree', None),
                'equation': best_model_info['equation'],
                'plot': plot_data,
                'all_models': all_models  # Include all tested models
            })
    
    return results

def create_plot(x, y, model_info, var1, var2, equation, r2):
    """Create a scatter plot with best fit line"""
    plt.figure(figsize=(10, 6))
    
    # Scatter plot
    plt.scatter(x, y, alpha=0.6, s=50)
    
    # Best fit line
    x_sorted = np.sort(x)
    y_pred = predict_model(x_sorted, model_info)
    
    # Filter out invalid predictions (inf, nan)
    valid_mask = np.isfinite(y_pred) & (y_pred > -1e10) & (y_pred < 1e10)
    if np.any(valid_mask):
        x_plot = x_sorted[valid_mask]
        y_plot = y_pred[valid_mask]
        plt.plot(x_plot, y_plot, 'r-', linewidth=2, label=f'Best Fit (R² = {r2:.4f})')
    
    plt.xlabel(var1, fontsize=12)
    plt.ylabel(var2, fontsize=12)
    plt.title(f'{var1} vs {var2}\n{equation}', fontsize=14)
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Save to base64 string
    img_buffer = io.BytesIO()
    plt.savefig(img_buffer, format='png', dpi=100, bbox_inches='tight')
    img_buffer.seek(0)
    img_base64 = base64.b64encode(img_buffer.read()).decode()
    plt.close()
    
    return img_base64

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/analyze', methods=['POST'])
def analyze():
    try:
        data = request.json
        csv_data = data.get('csv_data', '')
        
        if not csv_data:
            return jsonify({'error': 'No CSV data provided'}), 400
        
        # Parse CSV
        df = pd.read_csv(io.StringIO(csv_data))
        
        if df.shape[1] < 2:
            return jsonify({'error': 'CSV must contain at least 2 columns'}), 400
        
        # Analyze relationships
        results = analyze_relationships(df)
        
        if not results:
            return jsonify({'error': 'Could not analyze relationships'}), 400
        
        return jsonify({
            'success': True,
            'results': results,
            'columns': df.columns.tolist(),
            'row_count': len(df)
        })
    
    except Exception as e:
        return jsonify({'error': str(e)}), 400

@app.route('/export_models', methods=['POST'])
def export_models():
    """Generate a text file with all tested models for a specific relationship"""
    try:
        data = request.json
        var1 = data.get('var1', '')
        var2 = data.get('var2', '')
        all_models = data.get('all_models', [])
        correlation = data.get('correlation', 0)
        p_value = data.get('p_value', 0)
        
        if not all_models:
            return jsonify({'error': 'No models data provided'}), 400
        
        # Generate text file content
        content = f"Variable Relationship Analysis Report\n"
        content += f"{'='*80}\n\n"
        content += f"Variables: {var1} vs {var2}\n"
        content += f"Pearson Correlation: {correlation:.6f}\n"
        content += f"P-value: {p_value:.6f}\n"
        content += f"Total Models Tested: {len(all_models)}\n\n"
        content += f"{'='*80}\n"
        content += f"All Tested Models (Sorted by R² Score - Highest to Lowest)\n"
        content += f"{'='*80}\n\n"
        
        # Table header
        content += f"{'Rank':<6} {'Model Type':<15} {'Degree':<8} {'R² Score':<12} {'Coefficient':<15} {'Equation':<200}\n"
        content += f"{'-'*6} {'-'*15} {'-'*8} {'-'*12} {'-'*15} {'-'*19}\n"
        
        # Table rows
        for rank, model in enumerate(all_models, 1):
            model_type = model.get('model_type', 'N/A')
            degree = str(model.get('degree', 'N/A')) if model.get('degree') is not None else 'N/A'
            r2 = model.get('r2_score', 0)
            coeff = f"{model.get('coefficient', 0):.6f}" if model.get('coefficient') is not None else 'N/A'
            equation = model.get('equation', 'N/A')
            
            # Truncate equation if too long
            if len(equation) > 200:
                equation = equation[:195] + "..."
            
            content += f"{rank:<6} {model_type:<15} {degree:<8} {r2:<12.6f} {coeff:<15} {equation:<200}\n"
        
        content += f"\n{'='*80}\n"
        content += f"Best Model: {all_models[0]['model_type']} (R² = {all_models[0]['r2_score']:.6f})\n"
        content += f"Equation: {all_models[0]['equation']}\n"
        content += f"{'='*80}\n"
        
        return jsonify({
            'success': True,
            'content': content,
            'filename': f'models_{var1}_vs_{var2}.txt'
        })
    
    except Exception as e:
        return jsonify({'error': str(e)}), 400

if __name__ == '__main__':
    app.run(debug=True)

