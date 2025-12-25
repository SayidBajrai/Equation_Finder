from flask import Flask, render_template, request, jsonify
import pandas as pd
import numpy as np
import json
import io
from scipy import stats
from scipy.optimize import curve_fit
from scipy.optimize import OptimizeWarning
import warnings
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
import base64
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

app = Flask(__name__)

def fit_polynomial(x, y, degree):
    """
    Fit a polynomial model to the data using linear regression.
    
    Fits a polynomial of specified degree to the relationship between x and y.
    Uses sklearn's PolynomialFeatures and LinearRegression for fitting.
    
    Parameters:
    -----------
    x : numpy.ndarray
        Input variable values (1D array). Must be numeric and finite.
        Shape: (n_samples,)
    
    y : numpy.ndarray
        Output variable values (1D array). Must be numeric and finite.
        Shape: (n_samples,) - must match length of x
    
    degree : int
        Degree of the polynomial to fit. Must be >= 1.
        Examples: 1 = linear, 2 = quadratic, 3 = cubic, etc.
        Maximum recommended: 6 (to avoid overfitting)
    
    Returns:
    --------
    dict or None
        If successful, returns a dictionary with the following keys:
        
        - 'model' : sklearn.linear_model.LinearRegression
            Fitted linear regression model (trained on polynomial features)
        
        - 'poly_features' : sklearn.preprocessing.PolynomialFeatures
            Polynomial feature transformer (used to transform x to polynomial features)
        
        - 'r2' : float
            R² (coefficient of determination) score. Range: (-∞, 1.0]
            Higher values indicate better fit. 1.0 = perfect fit.
        
        - 'equation' : str
            Human-readable equation string in format: "y = aₙxⁿ + ... + a₁x + a₀"
            Example: "y = 2.5000x² + 1.2000x + 0.5000"
        
        - 'model_type' : str
            Always 'polynomial' for this function
        
        - 'degree' : int
            The polynomial degree that was fitted (same as input parameter)
        
        Returns None if:
        - Fitting fails (e.g., insufficient data, numerical errors)
        - Invalid input parameters
        - All coefficients are effectively zero
    
    Raises:
    -------
    No exceptions are raised. All errors are caught and return None.
    
    Notes:
    ------
    - Uses least squares linear regression on polynomial features
    - Automatically handles polynomial feature generation (x, x², x³, etc.)
    - Only includes non-zero coefficients in the equation string
    - Coefficients with absolute value < 1e-10 are considered zero
    
    Examples:
    --------
    >>> x = np.array([1, 2, 3, 4, 5])
    >>> y = np.array([2, 5, 10, 17, 26])  # y ≈ x² + 1
    >>> result = fit_polynomial(x, y, degree=2)
    >>> print(result['equation'])
    y = 1.0000x² + 0.0000x + 1.0000
    >>> print(f"R² = {result['r2']:.4f}")
    R² = 1.0000
    """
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
    """
    Fit a logarithmic model: y = L₀ * log(polynomial) using non-linear optimization.
    
    Fits a model where y is proportional to the logarithm of a polynomial of x.
    Uses scipy.optimize.curve_fit for non-linear least squares fitting.
    Automatically ensures the polynomial argument is always positive for valid logarithm.
    
    Parameters:
    -----------
    x : numpy.ndarray
        Input variable values (1D array). Must be numeric and finite.
        Shape: (n_samples,)
    
    y : numpy.ndarray
        Output variable values (1D array). Must be numeric and finite.
        Shape: (n_samples,) - must match length of x
        No restrictions on sign (can be positive or negative)
    
    degree : int
        Degree of polynomial inside the logarithm. Must be 1 or 2.
        - degree=1: y = L₀ * log(a₁x + a₀)
        - degree=2: y = L₀ * log(a₂x² + a₁x + a₀)
    
    Returns:
    --------
    dict or None
        If successful, returns a dictionary with the following keys:
        
        - 'model' : callable
            Fitted function that takes x_data and returns predicted y values.
            Signature: model(x_data, *params) -> y_pred
        
        - 'params' : numpy.ndarray
            Optimized parameters array. Structure depends on degree:
            - degree=1: [L₀, a₁, a₀] (3 parameters)
            - degree=2: [L₀, a₂, a₁, a₀] (4 parameters)
        
        - 'r2' : float
            R² (coefficient of determination) score. Range: (-∞, 1.0]
            Higher values indicate better fit.
        
        - 'equation' : str
            Human-readable equation string.
            Example: "y = 2.5000 * log(1.2000x + 0.5000)"
        
        - 'model_type' : str
            Always 'logarithmic' for this function
        
        - 'degree' : int
            The polynomial degree used (1 or 2)
        
        - 'transform' : str
            Always 'log_with_coeff' for this function
        
        - 'L0' : float
            The scaling coefficient L₀ extracted from params[0]
        
        Returns None if:
        - Optimization fails to converge
        - Insufficient data points
        - Numerical errors during fitting
        - All fitted terms are effectively zero
    
    Raises:
    -------
    No exceptions are raised. All errors are caught and return None.
    
    Notes:
    ------
    - Uses non-linear optimization (Levenberg-Marquardt algorithm)
    - Automatically shifts polynomial to ensure it's always positive
    - Maximum function evaluations: 5000
    - Initial guess: L₀=1.0, polynomial coefficients ≈ 1.0
    
    Examples:
    --------
    >>> x = np.array([1, 2, 3, 4, 5])
    >>> y = np.array([0.693, 1.099, 1.386, 1.609, 1.792])  # y ≈ log(x)
    >>> result = fit_logarithmic(x, y, degree=1)
    >>> print(result['equation'])
    y = 1.0000 * log(1.0000x + 0.0000)
    """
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
    """
    Fit an exponential model: y = E₀ * e^(polynomial) using non-linear optimization.
    
    Fits a model where y is proportional to the exponential of a polynomial of x.
    Uses scipy.optimize.curve_fit for non-linear least squares fitting.
    Requires all y values to be positive (logarithm domain requirement).
    
    Parameters:
    -----------
    x : numpy.ndarray
        Input variable values (1D array). Must be numeric and finite.
        Shape: (n_samples,)
    
    y : numpy.ndarray
        Output variable values (1D array). Must be numeric, finite, and POSITIVE.
        Shape: (n_samples,) - must match length of x
        All values must satisfy: y > 0 (required for logarithm transformation)
        Returns None if any y <= 0
    
    degree : int
        Degree of polynomial in the exponent. Must be 1 or 2.
        - degree=1: y = E₀ * e^(a₁x + a₀)
        - degree=2: y = E₀ * e^(a₂x² + a₁x + a₀)
    
    Returns:
    --------
    dict or None
        If successful, returns a dictionary with the following keys:
        
        - 'model' : callable
            Fitted function that takes x_data and returns predicted y values.
            Signature: model(x_data, *params) -> y_pred
        
        - 'params' : numpy.ndarray
            Optimized parameters array. Structure depends on degree:
            - degree=1: [E₀, a₁, a₀] (3 parameters)
            - degree=2: [E₀, a₂, a₁, a₀] (4 parameters)
        
        - 'r2' : float
            R² (coefficient of determination) score. Range: (-∞, 1.0]
            Higher values indicate better fit.
        
        - 'equation' : str
            Human-readable equation string.
            Example: "y = 2.5000 * e^(1.2000x + 0.5000)"
        
        - 'model_type' : str
            Always 'exponential' for this function
        
        - 'degree' : int
            The polynomial degree used (1 or 2)
        
        - 'transform' : str
            Always 'exp_with_coeff' for this function
        
        - 'E0' : float
            The scaling coefficient E₀ extracted from params[0]
        
        Returns None if:
        - Any y values are <= 0
        - Optimization fails to converge
        - Insufficient data points
        - Numerical errors during fitting
    
    Raises:
    -------
    No exceptions are raised. All errors are caught and return None.
    
    Notes:
    ------
    - Uses non-linear optimization (Levenberg-Marquardt algorithm)
    - Maximum function evaluations: 5000
    - Initial guess: E₀ ≈ mean(y), polynomial coefficients ≈ small values
    - Equivalent to fitting ln(y) to polynomial, but with explicit E₀ coefficient
    
    Examples:
    --------
    >>> x = np.array([0, 1, 2, 3, 4])
    >>> y = np.array([1, 2.718, 7.389, 20.086, 54.598])  # y ≈ e^x
    >>> result = fit_exponential(x, y, degree=1)
    >>> print(result['equation'])
    y = 1.0000 * e^(1.0000x + 0.0000)
    """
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
    """
    Fit an inverse model: y = I₀ / (polynomial) using non-linear optimization.
    
    Fits a model where y is inversely proportional to a polynomial of x.
    Uses scipy.optimize.curve_fit for non-linear least squares fitting.
    Requires all y values to be non-zero (to avoid division issues).
    
    Parameters:
    -----------
    x : numpy.ndarray
        Input variable values (1D array). Must be numeric and finite.
        Shape: (n_samples,)
    
    y : numpy.ndarray
        Output variable values (1D array). Must be numeric, finite, and NON-ZERO.
        Shape: (n_samples,) - must match length of x
        All values must satisfy: y ≠ 0 (required for reciprocal transformation)
        Returns None if any y == 0
    
    degree : int
        Degree of polynomial in the denominator. Must be 1 or 2.
        - degree=1: y = I₀ / (a₁x + a₀)
        - degree=2: y = I₀ / (a₂x² + a₁x + a₀)
    
    Returns:
    --------
    dict or None
        If successful, returns a dictionary with the following keys:
        
        - 'model' : callable
            Fitted function that takes x_data and returns predicted y values.
            Signature: model(x_data, *params) -> y_pred
            Handles division by zero by setting minimum threshold for denominator
        
        - 'params' : numpy.ndarray
            Optimized parameters array. Structure depends on degree:
            - degree=1: [I₀, a₁, a₀] (3 parameters)
            - degree=2: [I₀, a₂, a₁, a₀] (4 parameters)
        
        - 'r2' : float
            R² (coefficient of determination) score. Range: (-∞, 1.0]
            Higher values indicate better fit.
        
        - 'equation' : str
            Human-readable equation string.
            Example: "y = 10.0000 / (1.0000x + 0.5000)"
        
        - 'model_type' : str
            Always 'inverse' for this function
        
        - 'degree' : int
            The polynomial degree used (1 or 2)
        
        - 'transform' : str
            Always 'inv_with_coeff' for this function
        
        - 'I0' : float
            The scaling coefficient I₀ extracted from params[0]
        
        Returns None if:
        - Any y values are zero
        - Optimization fails to converge
        - Insufficient data points
        - Numerical errors during fitting
        - Denominator becomes zero for all x values
    
    Raises:
    -------
    No exceptions are raised. All errors are caught and return None.
    
    Notes:
    ------
    - Uses non-linear optimization (Levenberg-Marquardt algorithm)
    - Maximum function evaluations: 5000
    - Initial guess: I₀ ≈ mean(y), polynomial coefficients ≈ 1.0
    - Automatically handles division by zero by setting minimum threshold (1e-10)
    - Equivalent to fitting 1/y to polynomial, but with explicit I₀ coefficient
    
    Examples:
    --------
    >>> x = np.array([1, 2, 3, 4, 5])
    >>> y = np.array([10, 5, 3.33, 2.5, 2])  # y ≈ 10/x
    >>> result = fit_inverse(x, y, degree=1)
    >>> print(result['equation'])
    y = 10.0000 / (1.0000x + 0.0000)
    """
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

def fit_sum_sines(x, y, n_terms):
    """
    Fit a sum of sine functions: y = Σ(i=1 to n) S_i * sin(a_i * x + b_i) using non-linear optimization.
    
    Fits a model that is a sum of multiple sine terms, each with its own amplitude, frequency, and phase.
    Uses scipy.optimize.curve_fit for non-linear least squares fitting.
    Useful for periodic, oscillatory, or multi-frequency data.
    
    Parameters:
    -----------
    x : numpy.ndarray
        Input variable values (1D array). Must be numeric and finite.
        Shape: (n_samples,)
    
    y : numpy.ndarray
        Output variable values (1D array). Must be numeric and finite.
        Shape: (n_samples,) - must match length of x
        No restrictions on sign (can be positive or negative)
    
    n_terms : int
        Number of sine terms in the sum. Must be between 1 and 6 (inclusive).
        Each term has 3 parameters: amplitude (S_i), frequency (a_i), and phase (b_i).
        Total parameters: 3 * n_terms
        - n_terms=1: y = S₁ * sin(a₁x + b₁) (3 parameters)
        - n_terms=2: y = S₁ * sin(a₁x + b₁) + S₂ * sin(a₂x + b₂) (6 parameters)
        - n_terms=3: 9 parameters
        - n_terms=4: 12 parameters
        - n_terms=5: 15 parameters
        - n_terms=6: 18 parameters
    
    Returns:
    --------
    dict or None
        If successful, returns a dictionary with the following keys:
        
        - 'model' : callable
            Fitted function that takes x_data and returns predicted y values.
            Signature: model(x_data, *params) -> y_pred
        
        - 'params' : numpy.ndarray
            Optimized parameters array. Structure: [S₁, a₁, b₁, S₂, a₂, b₂, ..., Sₙ, aₙ, bₙ]
            Length: 3 * n_terms
            - S_i: amplitude (scaling coefficient) for term i
            - a_i: angular frequency for term i
            - b_i: phase shift for term i
        
        - 'r2' : float
            R² (coefficient of determination) score. Range: (-∞, 1.0]
            Higher values indicate better fit.
        
        - 'equation' : str
            Human-readable equation string.
            Example: "y = 2.0000*sin(1.5000*x+0.5000) + 0.5000*sin(3.0000*x+1.2000)"
        
        - 'model_type' : str
            Always 'sum_sines' for this function
        
        - 'n_terms' : int
            The number of sine terms used (same as input parameter)
        
        - 'transform' : str
            Always 'sum_sines' for this function
        
        Returns None if:
        - Insufficient data points (requires at least 3 * n_terms data points)
        - Optimization fails to converge (common for n_terms >= 4)
        - Numerical errors during fitting
        - All fitted terms are effectively zero (amplitude < 1e-6)
        - Invalid predictions (inf, nan)
        - Invalid R² score (nan or inf)
    
    Raises:
    -------
    No exceptions are raised. All errors are caught and return None.
    
    Notes:
    ------
    - Uses non-linear optimization (Levenberg-Marquardt algorithm)
    - Maximum function evaluations: 10000 (n_terms < 4) or 20000 (n_terms >= 4)
    - Initial guess uses FFT to estimate dominant frequencies (if n_terms > 1 and len(x) > 10)
    - Falls back to simpler initial guess if FFT-based guess fails
    - More terms = harder optimization (more likely to fail)
    - Requires at least 3 * n_terms data points for reliable fitting
    
    Examples:
    --------
    >>> x = np.linspace(0, 10, 100)
    >>> y = 2*np.sin(2*x) + 0.5*np.sin(5*x)  # Two sine waves
    >>> result = fit_sum_sines(x, y, n_terms=2)
    >>> print(result['equation'])
    y = 2.0000*sin(2.0000*x+0.0000) + 0.5000*sin(5.0000*x+0.0000)
    """
    try:
        # Check minimum data points requirement
        # Need at least 3*n_terms data points for n_terms sine terms (3 params per term)
        if len(x) < 3 * n_terms:
            return None
        
        # Define the function to fit: sum of n sine terms
        # Each term: S_i * sin(a_i * x + b_i)
        # Parameters: [S1, a1, b1, S2, a2, b2, ..., Sn, an, bn]
        def sum_sin_func(x_data, *params):
            result = np.zeros_like(x_data)
            for i in range(n_terms):
                S_i = params[i * 3]
                a_i = params[i * 3 + 1]
                b_i = params[i * 3 + 2]
                result += S_i * np.sin(a_i * x_data + b_i)
            return result
        
        # Improved initial guess: use FFT to estimate frequencies
        # For higher terms, use better initial guesses
        p0 = []
        mean_amp = np.std(y) / n_terms if n_terms > 0 else 1.0
        
        # Try to estimate dominant frequencies using FFT for better initial guess
        if len(x) > 10 and n_terms > 1:
            # Use FFT to find dominant frequencies
            fft_vals = np.fft.rfft(y)
            fft_freq = np.fft.rfftfreq(len(y), d=(x[1] - x[0]) if len(x) > 1 else 1.0)
            # Get top frequencies
            top_indices = np.argsort(np.abs(fft_vals))[-n_terms:][::-1]
            top_freqs = np.abs(fft_freq[top_indices]) * 2 * np.pi  # Convert to angular frequency
            
            for i in range(n_terms):
                if i < len(top_freqs):
                    freq = max(0.1, top_freqs[i])  # Ensure positive frequency
                else:
                    freq = 1.0 + i
                p0.extend([mean_amp * (1 + 0.1 * i), freq, 0.0])
        else:
            # Simple initial guess
            for i in range(n_terms):
                p0.extend([mean_amp * (1 + 0.1 * i), 1.0 + i, 0.0])
        
        # Fit using curve_fit with increased iterations and better tolerance
        # For more terms, increase maxfev
        max_iterations = 20000 if n_terms >= 4 else 10000
        
        try:
            popt, _ = curve_fit(sum_sin_func, x, y, p0=p0, maxfev=max_iterations, 
                              method='lm', ftol=1e-8, xtol=1e-8)
        except (RuntimeError, ValueError, OptimizeWarning) as e:
            # If optimization fails, try with simpler initial guess
            p0_simple = []
            for i in range(n_terms):
                p0_simple.extend([mean_amp, 1.0 + 0.5 * i, 0.0])
            try:
                popt, _ = curve_fit(sum_sin_func, x, y, p0=p0_simple, maxfev=max_iterations,
                                  method='lm', ftol=1e-6, xtol=1e-6)
            except:
                return None
        
        # Predict and calculate R²
        y_pred = sum_sin_func(x, *popt)
        
        # Check for invalid predictions
        if np.any(~np.isfinite(y_pred)):
            return None
        
        r2 = r2_score(y, y_pred)
        
        # Check if R² is reasonable (not NaN or infinite)
        if not np.isfinite(r2):
            return None
        
        # Generate equation string
        terms = []
        for i in range(n_terms):
            S_i = popt[i * 3]
            a_i = popt[i * 3 + 1]
            b_i = popt[i * 3 + 2]
            if abs(S_i) > 1e-6:  # Only include significant terms
                if abs(b_i) < 1e-6:
                    terms.append(f"{S_i:.4f}*sin({a_i:.4f}*x)")
                else:
                    sign = "+" if b_i >= 0 else ""
                    terms.append(f"{S_i:.4f}*sin({a_i:.4f}*x{sign}{b_i:.4f})")
        
        if not terms:
            return None
        
        equation = "y = " + " + ".join(terms)
        
        return {
            'model': sum_sin_func,
            'params': popt,
            'r2': r2,
            'equation': equation,
            'model_type': 'sum_sines',
            'n_terms': n_terms,
            'transform': 'sum_sines'
        }
    except Exception as e:
        # Silently fail - optimization is difficult for high-order models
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
    elif model_type == 'sum_sines':
        if transform == 'sum_sines':
            # Sum of sines: y = Σ S_i * sin(a_i * x + b_i)
            params = model_info['params']
            return model(x, *params)
    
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
            
            # Test sum of sines: y = Σ(i=1 to n) S_i * sin(a_i * x + b_i) where n up to 6
            for n_terms in range(1, 7):
                result = fit_sum_sines(x_clean, y_clean, n_terms)
                if result:
                    all_models.append({
                        'model_type': result['model_type'],
                        'degree': result.get('n_terms', None),
                        'equation': result['equation'],
                        'r2_score': result['r2'],
                        'coefficient': None  # Multiple coefficients, not a single one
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
    
    # Best fit line with high resolution (100 points)
    x_min, x_max = np.min(x), np.max(x)
    x_smooth = np.linspace(x_min, x_max, 100)  # 100 points for smooth curve
    y_pred = predict_model(x_smooth, model_info)
    
    # Filter out invalid predictions (inf, nan)
    valid_mask = np.isfinite(y_pred) & (y_pred > -1e10) & (y_pred < 1e10)
    if np.any(valid_mask):
        x_plot = x_smooth[valid_mask]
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

