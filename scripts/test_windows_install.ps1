# Installs a copy of this checkout into a folder with spaces and non-ASCII characters, with its own user profile, and
# checks install, update, the commands, MCP and uninstall. Needs no account; changes nothing outside a temporary folder.
$ErrorActionPreference = 'Stop'
$source = Split-Path -Parent $PSScriptRoot
$umlaut = [char]0xFC
$base = Join-Path ([IO.Path]::GetTempPath()) "rcx inst$umlaut & test $PID"
$root = Join-Path $base 'research compute'
$fakeHome = Join-Path $base 'home'
$saved = @{ USERPROFILE = $env:USERPROFILE; RCX_NO_GUI = $env:RCX_NO_GUI; PATH = $env:PATH }

function Assert-True { param($Condition, [string]$Message) if (-not $Condition) { throw "FAILED: $Message" }; Write-Host "ok   $Message" }

try {
    New-Item -ItemType Directory -Force -Path $root, "$fakeHome\.local\bin", "$fakeHome\.claude" | Out-Null
    Push-Location -LiteralPath $source
    $files = & git -c core.quotepath=off ls-files --cached --others --exclude-standard
    Pop-Location
    foreach ($f in $files) {
        $to = Join-Path $root $f
        New-Item -ItemType Directory -Force -Path (Split-Path -Parent $to) | Out-Null
        Copy-Item -LiteralPath (Join-Path $source $f) -Destination $to
    }
    $env:USERPROFILE = $fakeHome
    $env:RCX_NO_GUI = '1'
    $env:PATH = "$fakeHome\.local\bin;$env:PATH"
    Set-Content -LiteralPath "$fakeHome\.local\bin\colab.cmd" -Value '@echo somebody else' -Encoding ascii

    & "$root\install.ps1" -NoLink
    Assert-True (Test-Path -LiteralPath "$root\bin\rcx.exe") 'launcher created'
    Assert-True (-not (Test-Path -LiteralPath "$fakeHome\.local\bin\rcx.exe")) '-NoLink touches nothing on PATH'
    # rcx resolves "~" to the real profile whatever USERPROFILE says, so point the skills at the test profile.
    $cfg = [IO.File]::ReadAllText("$root\config.toml")
    $cfg = $cfg -replace '"~/\.claude/skills"', "'$fakeHome\.claude\skills'" -replace '"~/\.agents/skills".*', '' `
                -replace '"~/\.gemini/config/skills".*', ''
    [IO.File]::WriteAllText("$root\config.toml", $cfg, (New-Object Text.UTF8Encoding($false)))
    & "$root\install.ps1"
    Assert-True (Test-Path -LiteralPath "$fakeHome\.claude\skills\research-compute\SKILL.md") 'agent skill copied'
    Assert-True ((& rcx --version) -match '^rcx ') 'rcx runs from PATH'
    Assert-True (-not (Test-Path -LiteralPath "$fakeHome\.local\bin\colab.exe")) "somebody else's colab command is left alone"
    Remove-Item -LiteralPath "$fakeHome\.local\bin\colab.cmd"
    Add-Content -LiteralPath "$root\config.toml" -Value '# my edit' -Encoding ascii
    & "$root\install.ps1"
    Assert-True ((Get-Content -LiteralPath "$root\config.toml" -Tail 1) -eq '# my edit') 'update keeps config.toml'
    Assert-True (Test-Path -LiteralPath "$fakeHome\.local\bin\colab.exe") 'guarded colab on PATH'

    $init = '{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2024-11-05","capabilities":{}}}'
    $reply = $init | & rcx mcp serve
    Assert-True (@($reply).Count -eq 1 -and ($reply | ConvertFrom-Json).result.serverInfo.name) 'MCP answers with one clean JSON line'

    $prevPref = $ErrorActionPreference; $ErrorActionPreference = 'Continue'
    & colab new -s x --gpu T4 2>$null | Out-Null
    $code = $LASTEXITCODE
    $ErrorActionPreference = $prevPref
    Assert-True ($code -ne 0) 'colab without a verified account is refused by the guard'

    $acl = Get-Acl -LiteralPath "$root\state"
    $who = @($acl.Access | ForEach-Object { $_.IdentityReference.Translate([Security.Principal.SecurityIdentifier]).Value })
    $me = [Security.Principal.WindowsIdentity]::GetCurrent().User.Value
    Assert-True (-not (@($who | Where-Object { $_ -ne $me -and $_ -ne 'S-1-5-18' }).Count)) 'state is private to this user'

    & "$root\install.ps1" -Uninstall
    Assert-True (-not (Test-Path -LiteralPath "$fakeHome\.local\bin\rcx.exe")) 'uninstall removes the command'
    Assert-True (-not (Test-Path -LiteralPath "$fakeHome\.claude\skills\research-compute")) 'uninstall removes the skill'
    Assert-True (Test-Path -LiteralPath "$root\config.toml") 'uninstall keeps the configuration'
} finally {
    foreach ($k in $saved.Keys) { Set-Item -Path "Env:$k" -Value $saved[$k] }
    Remove-Item -LiteralPath $base -Recurse -Force -ErrorAction SilentlyContinue
}
