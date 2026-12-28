@echo off
setlocal EnableExtensions DisableDelayedExpansion
pushd "%~dp0" || exit /b 1
set "PYTHONHOME="
set "PYTHONPATH="
if exist "main.py" (
    set "APP=main.py"
    set "PY=.venv-modernization\Scripts\python.exe"
    set "LIB=%CD%\.venv-modernization\Lib\site-packages"
    set "BIN=%CD%\.local\ffmpeg"
) else (
    set "APP=_internal\DeepFaceLive\main.py"
    set "PY=_internal\python\python.exe"
    set "LIB=%CD%\_internal\python\Lib\site-packages"
    set "BIN=%CD%\_internal\ffmpeg"
)
if not exist "%PY%" (
    if exist "main.py" (
        echo Python was not found. See docs\INSTALLATION.md for setup.
    ) else (
        echo Python was not found. Extract the complete portable archive and try again.
    )
    popd
    pause
    exit /b 1
)
set "PATH=%BIN%;%LIB%\torch\lib;%LIB%\PyQt6\Qt6\bin;%PATH%"
set "QT_QPA_PLATFORM_PLUGIN_PATH=%LIB%\PyQt6\Qt6\plugins\platforms"
"%PY%" -B -s "%APP%" run DeepFaceLive --launcher --userdata-dir "%CD%\userdata" %*
set "RESULT=%ERRORLEVEL%"
popd
if not "%RESULT%"=="0" pause
exit /b %RESULT%
