$ErrorActionPreference = 'Stop'
Set-Location (Split-Path -Parent $PSScriptRoot)

if (-not (Test-Path -LiteralPath 'models\local\joint.joblib')) {
    Write-Error 'Model file is missing. Update the project from GitHub and try again.'
    exit 1
}

$venvPython = Join-Path (Get-Location) '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $venvPython)) {
    $basePython = $null
    $installedByBootstrap = $false
    if (Get-Command py -ErrorAction SilentlyContinue) {
        foreach ($version in @('3.12', '3.13')) {
            $available = $false
            try {
                & py "-$version" --version 2>$null | Out-Null
                $available = ($LASTEXITCODE -eq 0)
            } catch {
                # Windows PowerShell treats the launcher's error output as an exception.
            }
            if ($available) {
                $basePython = $version
                break
            }
        }
    }

    if (-not $basePython) {
        # A first run can set up Python without an existing interpreter or winget.
        $installer = Join-Path $env:TEMP 'python-3.12.10-amd64.exe'
        Write-Host 'Downloading Python 3.12 from python.org for this user...'
        Invoke-WebRequest -Uri 'https://www.python.org/ftp/python/3.12.10/python-3.12.10-amd64.exe' -OutFile $installer -TimeoutSec 180
        $signature = Get-AuthenticodeSignature -LiteralPath $installer
        if ($signature.Status -ne 'Valid' -or $signature.SignerCertificate.Subject -notmatch 'Python Software Foundation') {
            throw 'The downloaded Python installer signature could not be verified.'
        }
        $install = Start-Process -FilePath $installer -ArgumentList @('/quiet', 'InstallAllUsers=0', 'PrependPath=0', 'Include_launcher=1', 'Include_pip=1') -Wait -PassThru -WindowStyle Hidden
        if ($install.ExitCode -ne 0) { throw "Python installation failed with code $($install.ExitCode)." }
        $basePython = '3.12'
        $installedByBootstrap = $true
    }

    Write-Host "Creating a Python $basePython environment..."
    if ($installedByBootstrap) {
        $installedPython = Join-Path $env:LOCALAPPDATA 'Programs\Python\Python312\python.exe'
        & $installedPython -m venv .venv
    } else {
        & py "-$basePython" -m venv .venv
    }
    if ($LASTEXITCODE -ne 0) { throw 'Could not create the Python environment.' }
}

$versionOk = & $venvPython -c 'import sys; print(sys.version_info[:2] in ((3, 12), (3, 13)))'
if ($LASTEXITCODE -ne 0 -or $versionOk.Trim() -ne 'True') {
    throw 'The existing .venv uses an unsupported Python version. Rename that folder and run go.cmd again.'
}

$stamp = Join-Path (Get-Location) '.venv\requirements.sha256'
$requiredHash = (Get-FileHash -LiteralPath 'requirements.txt' -Algorithm SHA256).Hash
$installedHash = if (Test-Path -LiteralPath $stamp) { (Get-Content -LiteralPath $stamp -Raw).Trim() } else { '' }
if ($installedHash -ne $requiredHash) {
    Write-Host 'Installing dependencies. The first run may take several minutes and needs internet access...'
    & $venvPython -m pip install --disable-pip-version-check --timeout 60 --retries 5 -r requirements.txt
    if ($LASTEXITCODE -ne 0) { throw 'Dependency installation failed. Check the connection and run go.cmd again.' }
    Set-Content -LiteralPath $stamp -Value $requiredHash -NoNewline
}
Write-Host 'Environment ready. Starting the app...'
