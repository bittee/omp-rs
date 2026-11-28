param(
    [Parameter(Mandatory = $true)]
    [string]$Crate,
    [string]$SandboxId = "bx_zu5k3kvn",
    [string]$ExtraCargoArgs = ""
)

$ErrorActionPreference = "Stop"
$boat = Join-Path $HOME ".ascii\bin\boat.exe"
$root = "C:\Users\pc\.gemini\antigravity\scratch\omp-rs"
$tmp = Join-Path $env:TEMP "omp_verify_$Crate"
if (Test-Path $tmp) { Remove-Item -Recurse -Force $tmp }
New-Item -ItemType Directory -Force -Path $tmp | Out-Null

$tarPath = Join-Path $tmp "$Crate.tar.gz"
tar.exe -czf $tarPath --exclude="target" -C $root .

& $boat scp $tarPath "${SandboxId}:work_${Crate}.tar.gz" | Out-Null

$scriptPath = Join-Path $tmp "run_${Crate}.sh"
$sh = @"
#!/usr/bin/env bash
set -euo pipefail
export PATH="/usr/local/cargo/bin:`$HOME/.cargo/bin:`$PATH"
export CARGO_TARGET_DIR="/home/user/target-ws"
WORK="/home/user/work-$Crate"
rm -rf "`$WORK" && mkdir -p "`$WORK"
tar -xzf "/home/user/work_${Crate}.tar.gz" -C "`$WORK"
cd "`$WORK"
flock /tmp/cargo-ws.lock bash -lc "cargo fmt -p $Crate -- --check && cargo clippy -p $Crate --all-targets -- -D warnings && cargo test -p $Crate $ExtraCargoArgs"
"@ -replace "`r`n", "`n"
[System.IO.File]::WriteAllText($scriptPath, $sh, (New-Object System.Text.UTF8Encoding($false)))
& $boat scp $scriptPath "${SandboxId}:run_${Crate}.sh" | Out-Null

& $boat exec $SandboxId --timeout 300 -- bash "run_${Crate}.sh"
Remove-Item -Recurse -Force $tmp -ErrorAction SilentlyContinue
