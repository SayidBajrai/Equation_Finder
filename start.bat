@echo off
echo Starting Variable Relationship Analyzer...
echo.

REM Check if virtual environment exists
if not exist ".venv\Scripts\activate.bat" (
    echo Virtual environment not found!
    echo Please run setup.bat first to create the virtual environment.
    pause
    exit /b 1
)

REM Activate virtual environment
echo Activating virtual environment...
call .venv\Scripts\activate.bat

echo.
echo Starting Flask application...
echo Open your browser and navigate to: http://localhost:5000
echo Press Ctrl+C to stop the server
echo.

REM Start Flask application
python app.py

