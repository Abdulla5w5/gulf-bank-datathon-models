@echo off
setlocal
set "CREDIT_PYTHON=%USERPROFILE%\cpe439\.venv\Scripts\python.exe"
if not exist "%CREDIT_PYTHON%" set "CREDIT_PYTHON=python"
if "%~1"=="" (
    echo Drag the new portfolio ZIP or its folder onto Score Credit.cmd.
    pause
    exit /b 1
)
set "CREDIT_SCORER=%USERPROFILE%\Downloads\datahon\tools\ds_scoring.pyw"
if exist "%CREDIT_SCORER%" (
    "%CREDIT_PYTHON%" "%~dp0score_portfolio.py" "%~1" --scorer "%CREDIT_SCORER%"
) else (
    "%CREDIT_PYTHON%" "%~dp0score_portfolio.py" "%~1"
)
if errorlevel 1 (
    echo Scoring failed. Check the message above before using any previous output.
    pause
    exit /b 1
)
pause
