@echo off
rem Builds block_quality.cpp into the "out" folder next to this script, using the latest Visual Studio.
setlocal
set "VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
if not exist "%VSWHERE%" (
    echo vswhere.exe not found in "%ProgramFiles(x86)%\Microsoft Visual Studio\Installer"
    exit /b 1
)
set "VSROOT="
for /f "usebackq delims=" %%i in (`"%VSWHERE%" -latest -property installationPath`) do set "VSROOT=%%i"
if not defined VSROOT (
    echo No Visual Studio installation found
    exit /b 1
)
call "%VSROOT%\VC\Auxiliary\Build\vcvars64.bat" >nul
if not exist "%~dp0out" mkdir "%~dp0out"
cl /nologo /O2 /fp:fast /EHsc /std:c++20 /W3 /Fo"%~dp0out\\" /Fe"%~dp0out\block_quality.exe" "%~dp0block_quality.cpp"
exit /b %errorlevel%
