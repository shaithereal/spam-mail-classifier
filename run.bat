@echo off
cd /d "%~dp0"
if exist ".venv\ready" goto model
echo First run: setting up. This takes a few minutes and needs internet.
py -m venv .venv
if errorlevel 1 goto failed
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 goto failed
echo ok> ".venv\ready"
:model
if exist "model\spam_model.joblib" goto start
echo Training the model. This happens once and takes a few minutes.
".venv\Scripts\python.exe" train.py
if errorlevel 1 goto failed
:start
echo Starting. Keep this window open. Close it to stop the app.
start "" /min cmd /c "timeout /t 6 /nobreak >nul & start http://127.0.0.1:5000"
".venv\Scripts\python.exe" app.py
pause
exit /b
:failed
echo.
echo Setup failed. Read the error above, then run this file again.
pause
