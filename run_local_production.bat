@echo off
echo ==============================================
echo  SymtoMed - AI Medicine Recommendation System
echo  Setting up local production environment...
echo ==============================================
echo.
echo Installing dependencies from requirements.txt...
pip install -r requirements.txt
echo.
echo Starting SymtoMed local production server on http://localhost:5000...
echo (Press Ctrl+C to stop the server)
echo.
python -m waitress --port=5000 wsgi:app
pause
