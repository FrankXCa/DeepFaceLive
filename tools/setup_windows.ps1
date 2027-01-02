# First run for Windows source checkouts. All files stay in this checkout.
param(
    [Parameter(Mandatory, ParameterSetName='Install')][ValidateSet('NVIDIA', 'CPU')][string]$Device,
    [Parameter(Mandatory, ParameterSetName='Video')][switch]$VideoToolsOnly
)
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath "$PSScriptRoot\.."
$runtimeDir = Join-Path $PWD '.runtime'
$cacheDir = Join-Path $PWD '.cache'
$python = Join-Path $runtimeDir 'python\python.exe'
$ready = Join-Path $runtimeDir 'python\setup-complete'
$bin = Join-Path $cacheDir 'ffmpeg'

function Get-SetupArchive($url, $path, $sha256) {
    & "$env:SystemRoot\System32\curl.exe" --fail --location --retry 3 --progress-bar --output $path $url
    if ($LASTEXITCODE) { throw "Download failed: $url" }
    $hash = [Security.Cryptography.SHA256]::Create()
    $file = [IO.File]::OpenRead($path)
    try { $actual = [BitConverter]::ToString($hash.ComputeHash($file)).Replace('-', '') }
    finally { $file.Dispose(); $hash.Dispose() }
    if ($actual -ne $sha256) {
        throw "Download verification failed: $url"
    }
}

function Install-VideoTools {
    $names = 'ffmpeg.exe', 'ffprobe.exe'
    $missing = $names | Where-Object { !(Test-Path -LiteralPath "$bin\$_") }
    if (!$missing) { return }
    Write-Host 'Downloading FFmpeg and FFprobe...'
    $archive = "$work\video.zip"
    Get-SetupArchive 'https://github.com/GyanD/codexffmpeg/releases/download/9.1/ffmpeg-9.1-essentials_build.zip' $archive 'b9bbbb3acece000cbeec994f856649354e52c773807841e78908374b24d658fd'
    [void][IO.Directory]::CreateDirectory($bin)
    Add-Type -AssemblyName System.IO.Compression.FileSystem
    $zip = [IO.Compression.ZipFile]::OpenRead($archive)
    try {
        foreach ($name in $missing) {
            $entry = $zip.GetEntry("ffmpeg-9.1-essentials_build/bin/$name")
            [IO.Compression.ZipFileExtensions]::ExtractToFile($entry, "$work\$name")
            [IO.File]::Move("$work\$name", "$bin\$name")
        }
        $license = $zip.GetEntry('ffmpeg-9.1-essentials_build/LICENSE')
        [IO.Compression.ZipFileExtensions]::ExtractToFile($license, "$bin\LICENSE-ffmpeg.txt", $true)
    } finally { $zip.Dispose() }
}

$work = Join-Path $cacheDir ('setup-' + [guid]::NewGuid().ToString('N'))
[void][IO.Directory]::CreateDirectory($work)
$previousEnv = $env:TMPDIR, $env:TEMP, $env:TMP, $env:TORCHINDUCTOR_CACHE_DIR
try {
    # Keep pip's temporary downloads and unpacked wheels in the setup folder.
    $env:TMPDIR = $env:TEMP = $env:TMP = $work
    $env:TORCHINDUCTOR_CACHE_DIR = Join-Path $cacheDir 'torchinductor'
    if ($VideoToolsOnly) {
        Install-VideoTools
        return
    }
    if (!(Test-Path -LiteralPath $python)) {
        Write-Host 'Downloading Python 3.13 for Windows x64...'
        $archive = "$work\python.tar.gz"
        Get-SetupArchive 'https://github.com/astral-sh/python-build-standalone/releases/download/20261215/cpython-3.13.18%2B20261215-x86_64-pc-windows-msvc-install_only_stripped.tar.gz' $archive '8eeb270d51cc9cd544cb6c314719f170b251859b61016ec7915494d016ef5932'
        & "$env:SystemRoot\System32\tar.exe" -xzf $archive -C $work
        if ($LASTEXITCODE) { throw 'Could not extract Python.' }
        [void][IO.Directory]::CreateDirectory($runtimeDir)
        [IO.Directory]::Move("$work\python", "$runtimeDir\python")
    }
    if (Test-Path -LiteralPath $ready) { Remove-Item -LiteralPath $ready }

    Write-Host "Installing PyTorch ($Device) and application dependencies..."
    if ($Device -eq 'NVIDIA') {
        $torch = 'https://download-r2.pytorch.org/whl/cu130/torch-2.14.0%2Bcu130-cp313-cp313-win_amd64.whl#sha256=a980c9af25fbe3f5d8cf3880dd66628bcb45ad5aaf82ee380fd04f35d5e2e96b'
        $ort = 'onnxruntime-gpu==1.30.0'
    } else {
        $torch = 'https://download-r2.pytorch.org/whl/cpu/torch-2.14.0%2Bcpu-cp313-cp313-win_amd64.whl#sha256=f2ffdacd95d7090a8bdfa8426f5d1557625874b19a96ba23a41f640d4a0c9c28'
        $ort = 'onnxruntime==1.30.0'
    }
    & $python -I -m pip --isolated install --disable-pip-version-check --only-binary=:all: --no-compile --no-cache-dir --no-warn-script-location -r requirements-torch.txt $torch $ort flatbuffers==25.12.19
    if ($LASTEXITCODE) { throw 'Package installation failed.' }
    & $python -I -m pip check
    if ($LASTEXITCODE) { throw 'Inconsistent dependencies.' }
    & $python -I -c "import torch, onnx, onnxruntime, cv2, PyQt6.QtWidgets; print('PyTorch', torch.__version__)"
    if ($LASTEXITCODE) { throw 'Could not load the runtime.' }
    Install-VideoTools
    & $python -B -s main.py dev merge_large_files
    if ($LASTEXITCODE) { throw 'Model assembly failed.' }
    Set-Content -LiteralPath $ready -Value $Device -Encoding ASCII
    # Optional acceleration must not block the first launch or offline restarts.
    if ($Device -eq 'NVIDIA') {
        & $python -I -B -X utf8 modelhub\tensorrt_setup.py
        if ($LASTEXITCODE) {
            Write-Warning 'PyTorch is ready. Use Convert to TensorRT in Face swap (DFM) to retry TensorRT setup.'
        }
    }
    Write-Host 'Setup complete. Starting DeepFaceLive...'
} finally {
    $env:TMPDIR, $env:TEMP, $env:TMP, $env:TORCHINDUCTOR_CACHE_DIR = $previousEnv
    Remove-Item -LiteralPath $work -Recurse -Force
}
