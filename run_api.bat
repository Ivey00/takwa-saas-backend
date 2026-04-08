@echo off
echo Starting Takwa API...
cd /d "%~dp0"
venv\Scripts\uvicorn main:app --host 0.0.0.0 --port 8000 --reload
