@echo off
rem LLM Training Studio: setup for Windows. Double-click for the menu, or name what you want: setup.bat app | web | install | build | shortcuts
rem It prepares what is needed the first time. The GitHub release is built with: setup.bat build
setlocal
cd /d "%~dp0"
set "DO=%~1"
if defined DO goto :go
echo.
echo   LLM Training Studio
echo.
echo     1. Start app
echo     2. Start web
echo     3. Install or repair
echo     4. Build .exe
echo     5. Add to Start menu and desktop
echo.
choice /c 12345Q /n /m "  Pick a number, or Q to quit: "
if errorlevel 6 exit /b 0
if errorlevel 5 set "DO=shortcuts" & goto :go
if errorlevel 4 set "DO=build" & goto :go
if errorlevel 3 set "DO=install" & goto :go
if errorlevel 2 set "DO=web" & goto :go
if errorlevel 1 set "DO=app" & goto :go
:go
call :dispatch %2
set RC=%errorlevel%
rem a double-clicked window must not vanish before the problem can be read
if not "%RC%"=="0" if "%~1"=="" if not defined CI (
    echo.
    echo Something did not work. The messages above say why.
    pause
)
exit /b %RC%

:dispatch
set "DO=%DO:-=_%"
if /i "%DO%"=="app" goto :do_app
if /i "%DO%"=="web" goto :do_web
if /i "%DO%"=="install" goto :do_install
if /i "%DO%"=="build" goto :do_build
if /i "%DO%"=="shortcuts" goto :do_shortcuts
echo Use: setup.bat app | web | install | build | shortcuts
exit /b 2

:do_app
call "start_app.bat"
exit /b %errorlevel%

:do_web
call "start_web.bat"
exit /b %errorlevel%

:do_install
call install.bat
exit /b %errorlevel%

:do_build
call :build %1
set RC=%errorlevel%
exit /b %RC%

:do_shortcuts
goto :shortcuts

:shortcuts
if not exist "dist\LLM-Training-Studio.exe" call :build
if not exist "dist\LLM-Training-Studio.exe" exit /b 1
set "TARGET=%~dp0dist\LLM-Training-Studio.exe"
set "ARGS="
powershell -NoProfile -Command "$w = New-Object -ComObject WScript.Shell; $to = if ($env:SETUP_SHORTCUT_DIR) { $env:SETUP_SHORTCUT_DIR } else { $null }; foreach ($p in 'Programs','Desktop') { $f = if ($to) { $to } else { [Environment]::GetFolderPath($p) }; $l = $w.CreateShortcut((Join-Path $f 'LLM Training Studio.lnk')); $l.TargetPath = $env:TARGET; $l.Arguments = $env:ARGS; $l.WorkingDirectory = (Get-Location).Path; $l.IconLocation = (Join-Path (Get-Location).Path 'icon.ico'); $l.Save() }; 'Shortcuts added: Start menu and desktop'"
if not defined CI pause
exit /b 0

rem ---- build the program ----
:build
cd /d "%~dp0"

rem -- Microsoft's C++ build tools supply the runtime DLLs packed with the program; offered when missing --
set "VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
set "VSDIR="
if exist "%VSWHERE%" for /f "usebackq delims=" %%i in (`"%VSWHERE%" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set "VSDIR=%%i"
if not defined VSDIR if not defined CI (
    echo Microsoft's C++ build tools are needed to build the .exe.
    choice /m "Install them now with winget, about 2 GB"
    if not errorlevel 2 winget install -e --id Microsoft.VisualStudio.2022.BuildTools --accept-package-agreements --accept-source-agreements --override "--wait --passive --add Microsoft.VisualStudio.Workload.VCTools --includeRecommended"
)
rem -- uv: if it is missing, offer to install it with winget --
where uv >nul 2>&1
if errorlevel 1 if not defined CI (
    echo uv was not found - see https://docs.astral.sh/uv/
    choice /m "Install uv now with winget"
    if not errorlevel 2 winget install -e --id astral-sh.uv --accept-package-agreements --accept-source-agreements
    set "PATH=%LOCALAPPDATA%\Microsoft\WinGet\Links;%PATH%"
)

uv run --no-project --python 3.12 build_standalone.py %1
set "RC=%errorlevel%"
if not defined CI pause
exit /b %RC%
exit /b %errorlevel%
