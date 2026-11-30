# Starts the title with the settings this fork is played with (README.md, "How to run it").
#   scripts\play.ps1 -Exe <path of your own copy's executable>
# -Safe         without the newer, faster ways (the first thing to try when something is wrong)
# -RayTracing   the title's own ray-traced indirect light: lit interiors, about a third slower
# -Build        target\diag (the default, the build all measurements are of) or target\release
# -More         other settings: -More @{VEXPORT_PANEL='1'}
# Run it from a normal window, not as administrator: the driver then keeps its shader cache elsewhere.
param(
    [Parameter(Mandatory)][string]$Exe,
    [switch]$Safe,
    [switch]$RayTracing,
    [ValidateSet('diag', 'release')][string]$Build = 'diag',
    [hashtable]$More = @{}
)
$settings = @{
    VEXPORT_TEXTURE_NO_WAIT = '1'; VEXPORT_RELAY = '2'; VEXPORT_WIDE_BACK = '1'; VEXPORT_CARD_REHASH_RUNS = '1'
    VEXPORT_JOIN_COPIES = '1'; VEXPORT_INDIRECT_WINDOW = '1'; VEXPORT_RELAY_COPY = '1'; VEXPORT_CARD_STEPS = '2'
    VEXPORT_INDIRECT_BATCH = '2'; VEXPORT_MAP_THREADS = '1'; VEXPORT_TITLE_PRIORITIES = '0'; VEXPORT_CARD_AWAKE = '1'
    VEXPORT_SHOW_AFTER = '1'; VEXPORT_AMBIENT = '0.8'; VEXPORT_D3D12_DRED = 'light'; VEXPORT_SKIP_PIPELINES = 'none'
}
if ($Safe) {
    $settings.VEXPORT_UNDER_WIDE = '0'; $settings.VEXPORT_LAND_ECHO = '0'
} else {
    $settings.VEXPORT_THIN = '1'; $settings.VEXPORT_JOIN_PARTS = '8'; $settings.VEXPORT_UPLOAD_AHEAD = '1'
}
if ($RayTracing) { $settings.VEXPORT_BVH_BUILDER = '1' }
foreach ($k in $More.Keys) { $settings[$k] = $More[$k] }

$vexport = Join-Path $PSScriptRoot "..\target\$Build\vexport.exe"
if (-not (Test-Path $vexport)) { Write-Host "No $vexport. Build it first (README.md)."; return }
if (-not (Test-Path $Exe)) { Write-Host "No $Exe."; return }
# (Other settings left over in this window go; where your files are stays.)
$paths = 'VEXPORT_CONFIG', 'VEXPORT_GAME_DIR', 'VEXPORT_CACHE_DIR', 'VEXPORT_DATA_DIR'
Get-ChildItem Env:VEXPORT_* | Where-Object { $_.Name -notin $paths } | ForEach-Object { Remove-Item "Env:$($_.Name)" }
foreach ($k in $settings.Keys) { Set-Item "Env:$k" $settings[$k] }
$Exe = (Resolve-Path $Exe).Path
Push-Location (Join-Path $PSScriptRoot '..')   # vexport.toml is looked for here
try { & $vexport run $Exe --execute } finally { Pop-Location }
