@echo off
setlocal EnableExtensions DisableDelayedExpansion
pushd "%~dp0.." || exit /b 1
set "PY=.venv-modernization\Scripts\python.exe"
if not exist "%PY%" set "PY=.runtime\python\python.exe"
if not exist "%PY%" goto setup
echo Install optional TensorRT FP32 support for DFM models.
echo Several GB of free space are required.
choice /C YN /M "Download and install NVIDIA TensorRT"
if errorlevel 2 goto cancel
if not errorlevel 1 goto cancel
"%PY%" -I -B -X utf8 modelhub\tensorrt_setup.py
if errorlevel 1 goto failed
echo Ready. In Face swap (DFM), open Engine and select Change to TensorRT.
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
