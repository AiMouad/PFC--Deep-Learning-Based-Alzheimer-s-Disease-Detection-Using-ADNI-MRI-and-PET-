@echo off
echo ==========================================
echo  AlzNet PFC — Presentation App Server
echo ==========================================
echo.
echo Starting local server at http://localhost:8000
echo Open your browser and go to: http://localhost:8000
echo.
echo Press Ctrl+C to stop the server.
echo.
cd /d "%~dp0"
python -m http.server 8000
pause
