# Populate a Python 3.13 venv. A fresh install needs the local CUDA wheel
# linked in requirements-modernization.txt.
param(
    [string]$VenvPy = "$PSScriptRoot\..\.venv-modernization\Scripts\python.exe",
    [string]$GlobalPy = 'python',
    [string]$Requirements = "$PSScriptRoot\..\requirements-modernization.txt",
    [string]$TorchWheel
)
$ErrorActionPreference = 'Stop'

if (-not (Test-Path -LiteralPath $VenvPy -PathType Leaf)) {
    throw 'Create the virtual environment first with python -m venv .venv-modernization'
}
& $VenvPy -c "import sys; sys.exit(sys.prefix == sys.base_prefix or sys.version_info[:2] != (3, 13))"
if ($LASTEXITCODE) { throw 'Use a Python 3.13 virtual environment.' }

$checkTorch = "import importlib.metadata as m, sys; sys.exit(m.version('torch') != '2.14.0+cu130')"
if ($TorchWheel) {
    $TorchWheel = (Get-Item -LiteralPath $TorchWheel).FullName
} else {
    & $VenvPy -c $checkTorch 2>$null
    if ($LASTEXITCODE) { throw 'Supply -TorchWheel with the pinned CUDA wheel for a fresh install.' }
}

& $VenvPy -m pip --version
if ($LASTEXITCODE) {
    & $VenvPy -m ensurepip --default-pip
    if ($LASTEXITCODE) {
        & $GlobalPy -m pip --python $VenvPy install --disable-pip-version-check pip
        if ($LASTEXITCODE) { throw 'Failed to bootstrap pip.' }
    }
}

& $VenvPy -m pip install --disable-pip-version-check -r $Requirements
if ($LASTEXITCODE) { throw 'Dependency installation failed.' }
if ($TorchWheel) {
    & $VenvPy -m pip install --disable-pip-version-check --no-deps $TorchWheel
    if ($LASTEXITCODE) { throw 'Torch installation failed.' }
}
& $VenvPy -c $checkTorch
if ($LASTEXITCODE) { throw 'Torch does not match the pinned CUDA build.' }
& $VenvPy -m pip check
if ($LASTEXITCODE) { throw 'Inconsistent dependency set.' }
& $VenvPy -c "import torch, onnx; print('Torch', torch.__version__, 'ONNX', onnx.__version__)"
if ($LASTEXITCODE) { throw 'Torch or the ONNX parser failed to load.' }
if (Select-String -LiteralPath $Requirements -Pattern '^onnxruntime' -Quiet) {
    & $VenvPy -c "import onnxruntime; print('ORT', onnxruntime.__version__)"
    if ($LASTEXITCODE) { throw 'ONNX Runtime failed to load.' }
}
