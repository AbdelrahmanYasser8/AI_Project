@echo off
rem Puts a "Student Analysis" icon on the desktop and opens the app.
rem The first run after cloning from GitHub also downloads what the app needs, into this folder.
rem Run it again if this folder is moved or requirements.txt changes.
setlocal
cd /d "%~dp0"
if not exist "app\main.cjs" goto notextracted
set "VERSION=45.6.1"
set "SHA256=e7677a96d51a3c6f4eb6b3d9fc68600f50720e31b9d9ce2f5afab1bbe091348d"
set "DIST=app\node_modules\electron\dist"

rem --- Python libraries (the zip copy already has its own Python in app\python) ---
if exist "app\python\python.exe" goto window
fc /b requirements.txt .venv\installed.txt >nul 2>&1 && goto window
set "PY="
for %%P in ("py -3" "python") do if not defined PY (
  %%~P -c "import sys; sys.exit(sys.version_info < (3, 12))" >nul 2>&1 && set "PY=%%~P"
)
if not defined PY goto nopython
echo Installing the Python libraries. This happens once and takes a few minutes.
%PY% -m venv .venv || goto failed
.venv\Scripts\python.exe -m pip install --disable-pip-version-check -r requirements.txt || goto failed
copy /y requirements.txt .venv\installed.txt >nul

rem --- Electron, which draws the app's window ---
:window
if exist "%DIST%\electron.exe" goto open
echo Downloading the app window. This happens once, about 150 MB.
curl.exe -fL -o app\electron.zip "https://github.com/electron/electron/releases/download/v%VERSION%/electron-v%VERSION%-win32-x64.zip" || goto failed
certutil -hashfile app\electron.zip SHA256 | findstr /i "%SHA256%" >nul || goto failed
if exist app\electron-new rmdir /s /q app\electron-new
mkdir app\electron-new
"%SystemRoot%\System32\tar.exe" -xf app\electron.zip -C app\electron-new || goto failed
if not exist "app\node_modules\electron" mkdir "app\node_modules\electron"
if exist "%DIST%" rmdir /s /q "%DIST%"
move app\electron-new "%DIST%" >nul || goto failed
del app\electron.zip

:open
start "" "%~dp0%DIST%\electron.exe" "%~dp0app" --desktop-icon
exit /b 0

:notextracted
echo Some files are missing.
echo If you opened this from inside a zip: right-click the zip, choose "Extract All",
echo then run this file again from the extracted folder.
pause
exit /b 1

:nopython
echo Python 3.12 or newer was not found.
echo Install it from https://www.python.org/downloads/ and run this file again.
pause
exit /b 1

:failed
echo.
echo Something went wrong (see above). Check the internet connection and run this file again.
pause
exit /b 1
