# Snapshot source so a bad build can be rolled back.
# Copies src/, Cargo.toml, Cargo.lock, and .cursor/rules/ into
# backup/builds/<yyyyMMdd-HHmmss>/. Keeps the newest 20 snapshots.
# Restore: copy that snapshot's src\ back over the project src\.

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
if (-not (Test-Path -LiteralPath (Join-Path $root 'Cargo.toml'))) {
    throw "Cargo.toml not found next to scripts\ (root: $root)"
}

$stamp = Get-Date -Format 'yyyyMMdd-HHmmss'
$dest = Join-Path $root "backup\builds\$stamp"
New-Item -ItemType Directory -Path $dest -Force | Out-Null

Copy-Item -LiteralPath (Join-Path $root 'src') -Destination (Join-Path $dest 'src') -Recurse -Force
foreach ($name in @('Cargo.toml', 'Cargo.lock')) {
    $path = Join-Path $root $name
    if (Test-Path -LiteralPath $path) {
        Copy-Item -LiteralPath $path -Destination (Join-Path $dest $name) -Force
    }
}
$rules = Join-Path $root '.cursor\rules'
if (Test-Path -LiteralPath $rules) {
    $rulesDest = Join-Path $dest '.cursor\rules'
    New-Item -ItemType Directory -Path (Split-Path -Parent $rulesDest) -Force | Out-Null
    Copy-Item -LiteralPath $rules -Destination $rulesDest -Recurse -Force
}

$builds = Join-Path $root 'backup\builds'
$old = Get-ChildItem -LiteralPath $builds -Directory | Sort-Object Name -Descending | Select-Object -Skip 20
foreach ($dir in $old) {
    Remove-Item -LiteralPath $dir.FullName -Recurse -Force
}

Write-Output $dest
