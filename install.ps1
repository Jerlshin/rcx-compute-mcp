<#
.SYNOPSIS
  Install, update or remove rcx on Windows from this checkout. Safe to re-run; it never reads or writes credentials.
.DESCRIPTION
  .\install.ps1               private environment + locked dependencies + config template + commands + agent skills
  .\install.ps1 -NoLink       skip the commands on PATH and the agent skills (same as $env:RCX_NO_LINK = 1)
  .\install.ps1 -Uninstall    remove the commands on PATH, rcx's own agent skills and the scheduled task.
                              Configuration, ledger, runs and stored credentials are kept.
  Needs: Windows 10/11 x64, uv (https://docs.astral.sh/uv/), git. No administrator rights.
  If scripts are blocked: powershell -ExecutionPolicy Bypass -File .\install.ps1
#>
[CmdletBinding()]
param([switch]$NoLink, [switch]$Uninstall)

$ErrorActionPreference = 'Stop'
$root = $PSScriptRoot
$python = Join-Path $root 'venv\Scripts\python.exe'
$bin = Join-Path $root 'bin'
$userBin = Join-Path $env:USERPROFILE '.local\bin'
$utf8 = New-Object System.Text.UTF8Encoding($false)
if ($env:RCX_NO_LINK) { $NoLink = $true }

function Invoke-Checked {
    param([string]$Exe, [string[]]$Arguments)
    & $Exe @Arguments
    if ($LASTEXITCODE -ne 0) { throw "install: '$Exe $($Arguments -join ' ')' failed (exit $LASTEXITCODE)" }
}

if ($env:OS -ne 'Windows_NT') { throw 'install: this script is for Windows; use ./install.sh on macOS and Linux' }

if ($Uninstall) {
    if (-not (Test-Path -LiteralPath $python)) { throw "install: nothing is installed in $root" }
    & $python -X utf8 -I -m rcx reaper uninstall
    & $python -X utf8 -I -m rcx skills uninstall
    Invoke-Checked $python @('-X', 'utf8', '-I', '-m', 'rcx.platform.launchers', 'uninstall', $bin, $userBin)
    Write-Host "install: commands, skills and scheduled task removed."
    Write-Host "install: kept: $root (config.toml, state, runs) and the credentials in Windows Credential Manager."
    Write-Host "install: 'rcx auth logout ACCOUNT' before -Uninstall removes an account's credentials."
    return
}

if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
    throw 'install: uv is required: winget install --id astral-sh.uv  (or https://docs.astral.sh/uv/)'
}
if (-not (Get-Command git -ErrorAction SilentlyContinue)) {
    Write-Warning 'install: git was not found; rcx needs it to package repositories (winget install --id Git.Git)'
}

Push-Location -LiteralPath $root
try {
    # 1. private virtual environment with the locked dependencies (no system Python packages)
    if (-not (Test-Path -LiteralPath $python)) {
        Invoke-Checked uv @('venv', '--quiet', '--python', '3.12', 'venv')
    }
    Invoke-Checked uv @('pip', 'sync', '--quiet', '--python', $python, 'requirements.lock')
    $site = & $python -X utf8 -I -c "import sysconfig; print(sysconfig.get_paths()['purelib'])"
    [IO.File]::WriteAllText((Join-Path $root 'venv\Lib\site-packages\research_compute.pth'),
        (Join-Path $root 'src') + "`n", $utf8)
    if (-not $site) { throw 'install: the private Python does not start' }

    # 2. local configuration (never tracked by git)
    if (-not (Test-Path -LiteralPath 'config.toml')) {
        Copy-Item -LiteralPath 'config.example.toml' -Destination 'config.toml'
        Write-Host 'install: created config.toml from config.example.toml: set accounts.*.email before first use'
    }
    New-Item -ItemType Directory -Force -Path 'state', 'runs' | Out-Null
    # Only this user and SYSTEM may open them.
    Invoke-Checked $python @('-X', 'utf8', '-I', '-c',
        "from rcx import paths; from rcx.platform import host; paths.ensure_dirs(); host.restrict(paths.ROOT / 'config.toml')")

    # 3. commands: bin\rcx.exe and the guarded bin\colab.exe, copied to a PATH folder (files that are not ours stay)
    $launchers = @('-X', 'utf8', '-I', '-m', 'rcx.platform.launchers', 'install', $bin)
    if (-not $NoLink) { $launchers += $userBin }
    Invoke-Checked $python $launchers
    if ($NoLink) {
        Invoke-Checked $python @('-X', 'utf8', '-I', '-c', 'from rcx import skills; skills.refresh_official()')
    } else {
        # 4. agent skills (copies with an ownership record; folders listed in config.toml [agents])
        Invoke-Checked $python @('-X', 'utf8', '-I', '-m', 'rcx', 'skills', 'install')
        $onPath = ($env:PATH -split ';' | ForEach-Object { $_.TrimEnd('\') }) -contains $userBin
        if (-not $onPath) {
            Write-Warning "install: $userBin is not on PATH. Add it in 'Edit environment variables for your account', or run $bin\rcx.exe"
        }
    }
    Invoke-Checked (Join-Path $bin 'rcx.exe') @('--version')
} finally {
    Pop-Location
}
Write-Host @'
install: done. Next (docs/WINDOWS.md):
  1. edit config.toml: accounts.primary.email (and accounts.secondary.email, or delete that table)
  2. rcx auth login primary            # Colab CLI sign-in, one browser consent per account
  3. rcx drive setup primary --client-json FILE ; rcx drive login primary    # storage without Drive for desktop
  4. rcx storage init ; rcx doctor
'@
