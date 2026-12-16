@echo off
chcp 65001 >nul
title AMPRADE Launcher
setlocal enabledelayedexpansion

cd /d "%~dp0"

if not exist logs mkdir logs
set "LOG=logs\launcher.log"
echo [%date% %time%] launcher starting > "%LOG%"

echo.
echo  AMPRADE Launcher
echo  ----------------
echo  Working dir: %cd%
echo  Log file   : %LOG%
echo.

echo [1/6] Checking Python...
where python >nul 2>&1
if errorlevel 1 goto no_python
for /f "tokens=*" %%V in ('python --version 2^>^&1') do echo   OK: %%V

echo [2/6] Checking Node.js...
where node >nul 2>&1
if errorlevel 1 goto no_node
for /f "tokens=*" %%V in ('node --version 2^>^&1') do echo   OK: node %%V

echo [3/6] Preparing Python virtual environment...
if exist .venv\Scripts\activate.bat goto venv_exists

echo   .venv not found or broken. Recreating...
if exist .venv rmdir /s /q .venv
python -m venv .venv >> "%LOG%" 2>&1

:venv_exists
if not exist .venv\Scripts\activate.bat goto venv_fail
echo   OK: Virtual environment ready.

echo [4/6] Installing backend dependencies...
call .venv\Scripts\activate.bat
echo   Updating pip...
python -m pip install --upgrade pip >> "%LOG%" 2>&1
echo   Installing requirements (this may take a while)...
python -m pip install -r requirements.txt >> "%LOG%" 2>&1
if errorlevel 1 goto backend_dep_fail
echo   OK: Backend dependencies ready.

echo [5/6] Installing frontend dependencies...
if exist frontend\node_modules goto frontend_exists
echo   First time install - this may take a minute...
pushd frontend
call npm install >> "..\%LOG%" 2>&1
popd
:frontend_exists
echo   OK: Frontend dependencies ready.

echo [6/6] Launching backend and frontend...

REM free port 8000
for /f "tokens=5" %%P in ('netstat -aon ^| findstr ":8000 " ^| findstr LISTENING 2^>nul') do taskkill /F /PID %%P >nul 2>&1

start "AMPRADE Backend" cmd /k "title AMPRADE Backend && cd /d %~dp0 && call .venv\Scripts\activate.bat && python -m uvicorn api.server:app --host 127.0.0.1 --port 8000"

start "AMPRADE Frontend" cmd /k "title AMPRADE Frontend && cd /d %~dp0\frontend && npm run dev"

echo.
echo Waiting for backend to start...
timeout /t 5 /nobreak >nul

echo.
echo  AMPRADE is running!
echo  - Dashboard: http://localhost:5173
echo  - API Docs:  http://localhost:8000/docs
echo.
start "" http://localhost:5173
goto end

:no_python
echo   [ERROR] python not found on PATH.
goto end

:no_node
echo   [ERROR] node not found on PATH.
goto end

:venv_fail
echo   [ERROR] .venv creation failed or incomplete. See "%LOG%".
goto end

:backend_dep_fail
echo   [ERROR] Backend dependency installation failed. See "%LOG%".
goto end

:end
echo.
echo Press any key to exit this launcher window.
pause >nul
exit /b 0
