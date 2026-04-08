@echo off
echo Training Arabic Emotion Classifier...
cd /d "%~dp0"
set PYTHONIOENCODING=utf-8
venv\Scripts\python -m ml.train
echo.
echo Training complete. Models saved to models/
pause
