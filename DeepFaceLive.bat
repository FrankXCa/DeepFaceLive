@echo off
setlocal EnableExtensions DisableDelayedExpansion
pushd "%~dp0" || exit /b 1
set "PYTHONHOME="
set "PYTHONPATH="
if not exist "main.py" goto portable
set "APP=main.py"
set "BIN=%CD%\.cache\ffmpeg"
set "PY=.venv-modernization\Scripts\python.exe"
set "LIB=%CD%\.venv-modernization\Lib\site-packages"
if exist "%PY%" goto run

set "PY=.runtime\python\python.exe"
set "LIB=%CD%\.runtime\python\Lib\site-packages"
if exist "%PY%" if exist ".runtime\python\setup-complete" (
    if exist "%BIN%\ffmpeg.exe" if exist "%BIN%\ffprobe.exe" goto run
    set "SETUP_ARGS=-VideoToolsOnly"
    goto setup
)
echo DeepFaceLive - First setup
echo Download Python, PyTorch and video tools into this folder.
echo   1  NVIDIA GPU ^(CUDA + TensorRT for DFM, several GB^)
echo   2  CPU only
echo   0  Exit without downloading
"%SystemRoot%\System32\choice.exe" /C 120 /N /M "Choose a runtime [1, 2, 0]: "
if errorlevel 4 goto failed
if errorlevel 3 goto cancel
if not errorlevel 1 goto cancel
if errorlevel 2 (set "SETUP_ARGS=-Device CPU") else (set "SETUP_ARGS=-Device NVIDIA")
:setup
"%SystemRoot%\System32\WindowsPowerShell\v1.0\powershell.exe" -NoLogo -NoProfile -ExecutionPolicy Bypass -File "tools\setup_windows.ps1" %SETUP_ARGS%
if errorlevel 1 goto failed
goto run

:portable
set "APP=_internal\DeepFaceLive\main.py"
set "PY=_internal\python\python.exe"
set "LIB=%CD%\_internal\python\Lib\site-packages"
set "BIN=%CD%\_internal\ffmpeg"
if exist "%PY%" goto run
echo Python was not found. Extract the complete portable archive and try again.
:failed
popd
pause
exit /b 1
:cancel
popd
exit /b 0

:run
set "PATH=%BIN%;%LIB%\torch\lib;%LIB%\PyQt6\Qt6\bin;%PATH%"
set "QT_QPA_PLATFORM_PLUGIN_PATH=%LIB%\PyQt6\Qt6\plugins\platforms"
"%PY%" -B -s "%APP%" run DeepFaceLive --launcher --userdata-dir "%CD%\userdata" %*
set "RESULT=%ERRORLEVEL%"
popd
if not "%RESULT%"=="0" pause
exit /b %RESULT%
