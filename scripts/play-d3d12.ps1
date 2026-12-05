# Starts the title on Vexport's D3D12 runtime (d3d12/, from trustno1-coder/VIctory-NVIDIA) on Windows.
# The Vulkan renderer stays scripts\play.ps1; Linux uses scripts\play-linux.sh (docs/linux.md).
#
#   powershell -ExecutionPolicy Bypass -File scripts\play-d3d12.ps1 -Game <folder with game_scarlett_master.exe>
#
# By default the game runs as on an Xbox Series X with a 2560x1440 output and its own dynamic resolution and temporal
# upscaler: it renders between 1080 and 1440 lines by how long its frames take (-Lowest 1080); -SeriesS runs the
# lighter Series S profile instead, where the game renders its own 720p picture and DLSS takes it to 1080p.
# -Resolution holds one rendered height instead (Series X: 1080 or 1440), -Lowest sets the lowest one. DLSS and DLSS
# frame generation need a few of NVIDIA's own files that no repository may carry: d3d12\Get-NVIDIA-DLSS.cmd fetches
# them from NVIDIA's GitHub once (about 70 MB). Without them the picture is stretched to the screen instead.
# In the game: F1 = settings (frame generation, frame-rate cap, DLSS preset ...), F3 = the numbers panel.
#
# -SmoothMotion  starts vexport_sm.exe, the copy NVIDIA's Smooth Motion profile is set for (scripts\smooth-motion.ps1
#                -State on sets it): the driver shows twice the frames the game renders (RTX 40 and 50). Not the
#                default: the one start made that way on 2026-11-27 ended 2.4 s in with the title's own breakpoint
#                (0x80000003 in its main loop), and the next start without it ran. Not looked into yet.
# -NoDlss        the picture is stretched instead of going through DLSS
# -Dlss          DLSS makes the output, on Series X too: quality (rendered at 1440 lines of the 2160), balanced
#                (1296), performance (1080) or ultra (720). Leave -Resolution out with it.
# -FrameGen      DLSS frame generation: 2 shows twice the frames rendered (up to 6 where the card does more). On
#                Series X it needs the DLSS upscale and turns -Dlss quality on unless a mode is given. Without it, on
#                RTX 40 and 50 cards with NVIDIA's files there, d3d12\scripts\play-nvidia.ps1 turns 2x on by itself
#                on the title's own upscaler, held to 28 shown frames a second.
# -NoFrameGen    no DLSS frame generation at all, the frames the game renders only
# -MotionBlur    the game's own motion blur (left out by default: at this frame rate it smears in blocks on turns)
# -FsrFrameGen   AMD's FSR 3 frame generation instead (2x), for cards without DLSS frame generation (RTX 20 and 30):
#                needs AMD's two signed FidelityFX DLLs in d3d12\amd-sdk\FidelityFX\bin
# -Aspect        the window's shape: 21:9, 32:9, 16:9, W:H or auto (the screen's). The game still draws 16:9, shown
#                centred with black bars (-PresentScale fit, the default with -Aspect) or stretched (stretch).
# -Resolution    the older path: the game renders at this height and the title's own upscaler does the rest
# -Output        the size of the picture the game makes: 1080 (1920x1080), 1440 (2560x1440, the default) or 2160
#                (3840x2160). Pick your screen's: on a 1080p screen the 1440p picture was made and then shrunk into
#                the window. -Resolution and -Lowest then count against this height (1080 by default: the full 1080
#                lines at -Output 1080). Series X only. 1080 is new (2026-11-30) and not yet tried in the game.
# -Lowest        the lowest height of the title's own dynamic resolution (1080 by default on Series X): it renders
#                between this and 1440 lines. Same save, RTX 4060 Ti (2026-11-29): 57.0 and 59.6 ms a frame (median,
#                two series) against 66.0 and 67.9 at -Resolution 1440; the frames sat at 1080 there.
# -RayTracing    the title's real ray tracing (slower; shaders build for minutes the first time), with frame
#                generation off and textures at 2048 at most (play-nvidia.ps1)
# -Capture       F9 in the game saves that frame and the pictures it drew
# -NoPrecompile  start at once: by default every shader is translated and the pipelines earlier runs drew with are
#                made before the title starts (minutes the first time, seconds after)
# -InPlaceHeap   the card reads the game's 174 MB graphics heap where it lies instead of a copy (see play-nvidia.ps1)
# -WarmAll       (the default since 2026-12-01) before the start, every pipeline the title has ever created is made,
#                those earlier runs drew with first: about 25 minutes the first time, only new ones after
# -WarmUsed      only the pipelines earlier runs drew with: a faster first start, compiling in the game after
# -WarmOnly      only precompile, then stop without starting the game
# -Log           the runtime's log goes to a file under %LOCALAPPDATA%\Vexport\logs
# -SkipFileCheck start without checking the game folder against game\xbox-1.0.2.1.json first (by default a
#                missing or wrong-sized DLL of the package stops the start, with its name)
# -DryRun        prints the settings this start would run with and stops: nothing is built or started
# -PcGlyphs      a folder of your own pictures for the keyboard-and-mouse button prompts instead of the built-in key
#                caps (docs/prompt_glyphs.md; both prompt movies are built before the start when missing)
# -LowMemory     less of the PC's memory for copies of the game's memory, at a possible cost in fps (not measured in
#                the game yet): GPU read-only memory read in place instead of copied (VEXPORT_TITLE_ONE_COPY=1; the
#                card then reads it over PCIe), rebuildable copies dropped while RAM is short (VEXPORT_DROP_REBUILDABLE),
#                freed copies not held for minutes while RAM is free (VEXPORT_KEEP_FREED=0) and fewer spare view
#                buffers kept (VEXPORT_EXACT_SPARE_MB=64). -More overrides any of them.
#
# Builds d3d12/ when it is missing (d3d12\scripts\build-nvidia.ps1: the diag profile, with DLSS when NVIDIA's files
# are there), keeps the caches and saves under -Data, and hands everything else to d3d12\scripts\play-nvidia.ps1:
# -SeriesX, -Quality, -Adapter and -More pass through. Nothing goes online.
param(
    [switch]$NoMemoryCheck,
    [Parameter(Mandatory = $true)][string]$Game,
    [string]$Data = (Join-Path $env:LOCALAPPDATA "Vexport\d3d12"),
    [switch]$SeriesX,
    [switch]$SeriesS,
    [switch]$Quality,
    [ValidateSet('', '2160', '1440', '1080', '720', '540', '480')][string]$Resolution = '',
    [ValidateSet('', '1440', '1080', '720', '540', '480')][string]$Lowest = '',
    [ValidateSet('', '1080', '1440', '2160')][string]$Output = '',
    [ValidateSet('', 'quality', 'balanced', 'performance', 'ultra')][string]$Dlss = '',
    [ValidateSet(0, 2, 3, 4, 5, 6)][int]$FrameGen = 0,
    [switch]$NoFrameGen,
    [switch]$MotionBlur,
    [switch]$FsrFrameGen,
    [string]$Aspect = '',
    [ValidateSet('', 'fit', 'stretch')][string]$PresentScale = '',
    [string]$Adapter = '',
    [hashtable]$More = @{},
    [switch]$Rebuild,
    [switch]$SmoothMotion,
    [switch]$NoSmoothMotion,
    [switch]$NoDlss,
    [switch]$RayTracing,
    [switch]$Capture,
    [switch]$NoPrecompile,
    [switch]$SkipFileCheck,
    [switch]$WarmAll,
    [switch]$WarmUsed,
    [switch]$WarmOnly,
    [switch]$InPlaceHeap,
    [switch]$Log,
    [switch]$DryRun,
    [switch]$LowMemory,
    [string]$PcGlyphs = ''
)

$ErrorActionPreference = "Stop"
$repo = Split-Path -Parent $PSScriptRoot
$runtime = Join-Path $repo "d3d12"
$exe = Join-Path $runtime "target\diag\vexport.exe"
$title = Join-Path $Game "game_scarlett_master.exe"
if (-not (Test-Path $title)) { throw "missing: $title" }
# Vexport (2026-12-01): the copy is checked against the package's file list (game\xbox-1.0.2.1.json, names and
# sizes only, no hashing) before anything starts. A tester's copy without amd_fidelityfx_upscaler_xbox.dll crashed
# 84 s in (session play-1201-003800): the title loads that DLL itself when it upscales through FidelityFX, was told
# it does not exist, and later wrote through the null it got (0xc0000005, write 0x0). A missing or wrong-sized DLL
# stops the start here with its name; other such files are named and the start goes on. -SkipFileCheck leaves it out.
if (-not $SkipFileCheck) {
    $manifestPath = Join-Path $repo "game\xbox-1.0.2.1.json"
    if (Test-Path $manifestPath) {
        $listed = (Get-Content $manifestPath -Raw | ConvertFrom-Json).files
        $absent = @(); $short = @()
        foreach ($entry in $listed.PSObject.Properties) {
            $path = Join-Path $Game $entry.Name
            if (-not (Test-Path -LiteralPath $path -PathType Leaf)) { $absent += $entry.Name }
            elseif ((Get-Item -LiteralPath $path).Length -ne [int64]$entry.Value.size) { $short += $entry.Name }
        }
        if ($absent.Count -or $short.Count) {
            Write-Host "Your game folder does not match the 1.0.2.1 package ($Game):" -ForegroundColor Yellow
            foreach ($n in $absent) { Write-Host "  missing:        $n" -ForegroundColor Yellow }
            foreach ($n in $short) { Write-Host "  different size: $n" -ForegroundColor Yellow }
        }
        $deadly = @(@($absent) + @($short) | Where-Object { $_ -match '\.dll$' })
        if ($deadly.Count) {
            Write-Host "The game cannot run without those DLLs (it crashes when it loads one: 0xc0000005, a write to 0x0)." -ForegroundColor Red
            Write-Host "Copy the complete game folder again, then start again. (-SkipFileCheck starts anyway.)" -ForegroundColor Red
            return
        }
    }
}
# Vexport (2026-12-01): the same tester's PC had 16 GB of RAM, 30 MB of it free before the crash.
$ramGB = [math]::Round((Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory / 1GB)
if ($ramGB -lt 24) {
    Write-Host "This PC has $ramGB GB of RAM. The game uses 12 GB and more: with less than 32 GB expect heavy stutter and" -ForegroundColor Yellow
    Write-Host "crashes when the world loads. Close every other program first (browsers, Discord, launchers)." -ForegroundColor Yellow
}
# Vexport (2026-12-03): driving in the open world the game holds about 21 GB of RAM (session play-1203-115914); on a
# 32 GB PC everything else must stay under about 4 GB to keep memory use under 80 %. The programs that hold the most
# are listed before the start (closing them is the user's call: nothing is closed here). -NoMemoryCheck: not listed.
if (-not $NoMemoryCheck) {
    $os = Get-CimInstance Win32_OperatingSystem
    $totalGB = $os.TotalVisibleMemorySize / 1MB
    $own = @('powershell', 'pwsh', 'conhost', 'WindowsTerminal', 'vexport', 'cargo', 'rustc',
        'svchost', 'MsMpEng', 'System', 'Registry', 'Memory Compression', 'dwm', 'explorer', 'csrss', 'lsass', 'wininit',
        'services', 'smss', 'fontdrvhost', 'SearchHost', 'StartMenuExperienceHost', 'ShellExperienceHost', 'audiodg')
    $heavy = Get-Process | Where-Object { $own -notcontains $_.ProcessName } | Group-Object ProcessName |
        ForEach-Object { [pscustomobject]@{ Name = $_.Name; GB = ($_.Group | Measure-Object WorkingSet64 -Sum).Sum / 1GB } } |
        Where-Object { $_.GB -ge 0.4 } | Sort-Object GB -Descending
    $usedGB = $totalGB - $os.FreePhysicalMemory / 1MB
    $peakGB = $usedGB + 21
    if ($peakGB -gt 0.8 * $totalGB -and $heavy) {
        $pct = [math]::Round(100 * [math]::Min($peakGB, $totalGB) / $totalGB)
        Write-Host ("Memory: {0:N1} of {1:N1} GB already in use. With the game in the open world (about 21 GB) that is about {2} %." -f $usedGB, $totalGB, $pct) -ForegroundColor Yellow
        Write-Host "To stay under 80 %, close some of these first:" -ForegroundColor Yellow
        foreach ($p in $heavy) { Write-Host ("  {0,-28} {1,5:N1} GB" -f $p.Name, $p.GB) -ForegroundColor Yellow }
        $free = ($heavy | Measure-Object GB -Sum).Sum
        Write-Host ("Closing all of them frees about {0:N1} GB. Starting in 10 s (Ctrl+C to stop and close them first)." -f $free) -ForegroundColor Yellow
        if (-not $DryRun) { Start-Sleep -Seconds 10 }
    }
}
if (-not $DryRun -and ($Rebuild -or -not (Test-Path $exe))) {
    & (Join-Path $runtime "scripts\build-nvidia.ps1")
    if ($LASTEXITCODE -ne 0) { throw "cargo build failed ($LASTEXITCODE)" }
}
# A shader cache of its own: one filled before the renderer changed (cache\) does not fit its pipelines.
# Vexport (renamed from Leonida, 2026-11-29): the caches, saves and logs kept under %LOCALAPPDATA%\Leonida move to
# %LOCALAPPDATA%\Vexport once, when the new folder is not there yet. The pipelines made ahead are made again on the
# next precompile (warm-done.txt set aside): the driver keeps its compiled pipelines by the program's name, which
# changed with it.
$oldRoot = Join-Path $env:LOCALAPPDATA 'Leonida'
$newRoot = Join-Path $env:LOCALAPPDATA 'Vexport'
if (-not $PSBoundParameters.ContainsKey('Data') -and -not $DryRun -and (Test-Path $oldRoot) -and -not (Test-Path $newRoot)) {
    Move-Item -LiteralPath $oldRoot -Destination $newRoot
    Write-Host "Moved $oldRoot to $newRoot (caches, saves, logs)."
    $done = Join-Path $newRoot 'd3d12\cache-2\pipelines\warm-done.txt'
    if (Test-Path $done) { Rename-Item -LiteralPath $done -NewName 'warm-done.leonida.txt' }
}
New-Item -ItemType Directory -Force (Join-Path $Data "cache-2"), (Join-Path $Data "data") | Out-Null
$env:VEXPORT_GAME_DIR = (Resolve-Path $Game).Path
$env:VEXPORT_CACHE_DIR = Join-Path $Data "cache-2"
$env:VEXPORT_DATA_DIR = Join-Path $Data "data"

# Leonida: Smooth Motion only with -SmoothMotion (it was the default for one start, which the title did not
# survive; -NoSmoothMotion is kept and means the same as leaving -SmoothMotion out).
# -LowMemory: the copy-saving settings, under whatever -More gives (which wins).
if ($LowMemory) {
    $lean = @{
        VEXPORT_TITLE_ONE_COPY   = '1'
        VEXPORT_DROP_REBUILDABLE = '1'
        VEXPORT_KEEP_FREED       = '0'
        VEXPORT_EXACT_SPARE_MB   = '64'
    }
    foreach ($k in $More.Keys) { $lean[$k] = $More[$k] }
    $More = $lean
}
# The newer of target\diag and target\play (build-nvidia.ps1 -Profile play: the same code, optimized across crates),
# so a play build is used until a newer diag build is made.
$build = 'diag'
$diagExe = Join-Path $runtime 'target\diag\vexport.exe'
$playExe = Join-Path $runtime 'target\play\vexport.exe'
if ((Test-Path $playExe) -and (-not (Test-Path $diagExe) -or (Get-Item $playExe).LastWriteTime -gt (Get-Item $diagExe).LastWriteTime)) {
    $build = 'play'
}
Write-Host "build: target\$build"
$launch = @{ Exe = $title; Build = $build; NoSmoothMotion = (-not $SmoothMotion); More = $More }
# Leonida: the Series X profile is the default (the user's call: 1080p-1440p as on the bigger consoles).
if (-not $SeriesS) {
    $launch.SeriesX = $true
    # 1080 to 1440 lines by the title's own dynamic resolution and its own upscaler, unless a height is held
    # (-Resolution) or DLSS (which -FrameGen brings with it) makes the output.
    if (-not $Resolution -and -not $Lowest -and -not $Dlss -and -not $FrameGen) { $Lowest = '1080' }
}
if ($Dlss) { $launch.Dlss = $Dlss }
if ($FrameGen) { $launch.FrameGen = $FrameGen }
if ($Aspect) { $launch.Aspect = $Aspect }
if ($PresentScale) { $launch.PresentScale = $PresentScale }
foreach ($switch in 'Quality', 'NoDlss', 'NoFrameGen', 'MotionBlur', 'RayTracing', 'Capture', 'NoPrecompile', 'WarmAll', 'WarmUsed', 'WarmOnly', 'InPlaceHeap', 'Log', 'DryRun', 'FsrFrameGen') {
    if ($PSBoundParameters[$switch]) { $launch[$switch] = $true }
}
if ($Resolution) { $launch.Resolution = $Resolution }
if ($Lowest) { $launch.Lowest = $Lowest }
# -Output: the picture's size (the loader's VEXPORT_OUTPUT), and the render scale counted against its height. Given
# through -More, which play-nvidia.ps1 applies after its own settings and after vexport-settings.txt.
if ($Output) {
    if ($SeriesS) {
        Write-Host "-Output is for the Series X profile; -SeriesS makes its own 1080p picture. -Output left out."
    } else {
        $outSize = @{ '1080' = '1920x1080'; '1440' = '2560x1440'; '2160' = '3840x2160' }[$Output]
        $outLines = [int]$Output
        $held = if ($Resolution) { $Resolution } else { $Lowest }
        if ($held -and [int]$held -gt $outLines) { throw "-Output $Output is ${outLines} lines: rendering $held lines is above it." }
        $more = @{} + $More
        $more.VEXPORT_OUTPUT = $outSize
        $invariant = [Globalization.CultureInfo]::InvariantCulture
        if ($held) {
            $scale = ([int]$held / $outLines).ToString('0.####', $invariant)
            if ($Resolution) { $more.VEXPORT_RENDER_SCALE = $scale } else { $more.VEXPORT_RENDER_SCALE_MIN = $scale }
        }
        $launch.More = $more
    }
}
if ($Adapter) { $launch.Adapter = $Adapter }
if ($PcGlyphs) { $launch.PcGlyphs = (Resolve-Path $PcGlyphs).Path }
& (Join-Path $runtime "scripts\play-nvidia.ps1") @launch
