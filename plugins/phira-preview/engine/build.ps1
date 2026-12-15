#requires -Version 5.1
<#
Builds the headless Phira/prpr renderer and installs the optimized executable
into engine/bin.  Prerequisites: Rust (cargo) on PATH.  The first build needs
network access for the Cargo dependencies pinned in Cargo.lock; later builds
are offline.
#>
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
Push-Location $root
try {
    cargo build --release --locked -p phira-preview-engine --manifest-path (Join-Path $root 'Cargo.toml')
    if ($LASTEXITCODE -ne 0) { throw "cargo build failed with exit code $LASTEXITCODE" }
    New-Item -ItemType Directory -Force (Join-Path $root 'bin') | Out-Null
    Copy-Item -Force (Join-Path $root 'target\release\phira-preview-engine.exe') (Join-Path $root 'bin\phira-preview-engine.exe')
    Get-Item (Join-Path $root 'bin\phira-preview-engine.exe') | Select-Object Length, FullName
} finally {
    Pop-Location
}
