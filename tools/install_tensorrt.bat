@echo off
setlocal EnableExtensions DisableDelayedExpansion
pushd "%~dp0.." || exit /b 1
set "PY=.venv-modernization\Scripts\python.exe"
if not exist "%PY%" set "PY=.runtime\python\python.exe"
if not exist "%PY%" goto setup
"%PY%" -I -B -c "import sys, torch; sys.exit(0 if torch.version.cuda and torch.version.cuda.startswith('13.') and torch.cuda.is_available() else 1)"
if errorlevel 1 goto setup

echo Install optional TensorRT FP32 support for DFM models.
echo Close DeepFaceLive first. Several GB of free space are required.
choice /C YN /M "Download and install NVIDIA TensorRT"
if errorlevel 2 goto cancel
if not errorlevel 1 goto cancel
set "TEMP=%CD%\.cache"
if not exist "%TEMP%\" mkdir "%TEMP%" || goto failed
set "TMP=%TEMP%"
set "TMPDIR=%TEMP%"
"%PY%" -I -B -X utf8 -m pip --isolated install --disable-pip-version-check --no-cache-dir --no-deps --no-compile -r requirements-tensorrt.txt
if errorlevel 1 goto failed
echo Installed. Start DeepFaceLive and select TensorRT FP32 in Face swap (DFM).
pause
:cancel
popd
exit /b 0

:setup
echo Start DeepFaceLive.bat with the NVIDIA CUDA 13 runtime first.
:failed
popd
pause
exit /b 1
