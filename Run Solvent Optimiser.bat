@echo off
rem Double-click launcher for Windows. Everything it installs lives inside this folder
rem (.runtime for the tools and Python, .venv for the packages), so nothing system-wide is touched.
setlocal
cd /d "%~dp0"

set "RUNTIME=%~dp0.runtime"
set "UV_CACHE_DIR=%RUNTIME%\cache"
set "UV_PYTHON_INSTALL_DIR=%RUNTIME%\python"
set "UV_PYTHON_PREFERENCE=only-managed"
set "UV_PYTHON=3.13"

if exist "%RUNTIME%\uv.exe" goto run

echo First run: downloading the tools this app needs. This needs internet and can take a few minutes.
if /i "%PROCESSOR_ARCHITECTURE%"=="ARM64" (set "TARGET=aarch64-pc-windows-msvc") else (set "TARGET=x86_64-pc-windows-msvc")
if not exist "%RUNTIME%" mkdir "%RUNTIME%"
powershell -NoProfile -ExecutionPolicy Bypass -Command "$ProgressPreference='SilentlyContinue'; [Net.ServicePointManager]::SecurityProtocol=[Net.SecurityProtocolType]::Tls12; Invoke-WebRequest -Uri 'https://github.com/astral-sh/uv/releases/latest/download/uv-%TARGET%.zip' -OutFile '%RUNTIME%\uv.zip'; Expand-Archive -Path '%RUNTIME%\uv.zip' -DestinationPath '%RUNTIME%' -Force; Remove-Item '%RUNTIME%\uv.zip'"
if not exist "%RUNTIME%\uv.exe" goto download_failed

:run
echo Starting Solvent Optimiser. Your browser will open shortly.
echo Keep this window open while you use the app. Close it to stop the app.
"%RUNTIME%\uv.exe" run --frozen --no-dev streamlit run streamlit_app.py
if errorlevel 1 goto failed
goto end

:download_failed
echo.
echo Download failed. Check your internet connection and try again.
pause
exit /b 1

:failed
echo.
echo Something went wrong. See the messages above.
pause
exit /b 1

:end
