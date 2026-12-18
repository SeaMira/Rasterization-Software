# Checks that the harness flags do not change what the application measures.
#
# A) the application with NO flags (config placed at assets/config/scene_config.json
#    of the build directory), "T" pressed by posting a key message: its own Profiler CSV.
# B) the same application with --seconds/--profiler/--vsync keep: its own Profiler CSV
#    and the harness frame CSV.
# Prints the median frame time of each; they should agree (the paths start at the
# same checkpoint, but A is paced by the clock so only distributions are comparable).
[CmdletBinding()]
param(
    [Parameter(Mandatory)][string]$Target,
    [Parameter(Mandatory)][string]$Config,
    [string]$Preset = 'ninja-release',
    [double]$Seconds = 20            # must equal profiler.timer_duration of the config
)

$ErrorActionPreference = 'Stop'
Add-Type -Namespace Rs -Name Win -MemberDefinition @'
[System.Runtime.InteropServices.DllImport("user32.dll")] public static extern bool PostMessage(System.IntPtr h, uint m, System.IntPtr w, System.IntPtr l);
'@

$repo = Split-Path -Parent $PSScriptRoot
$buildDir = Join-Path $repo "out/build/$Preset"
$lockDir = 'D:\Users\Escritorio\.rs-gpu-lock'
$exeNames = @{ seq_cylinder_proj = 'cylinder_projection_cpu' }
$exeName = if ($exeNames.ContainsKey($Target)) { $exeNames[$Target] } else { $Target }
$exe = (Get-ChildItem (Join-Path $buildDir 'bin') -Recurse -Filter "$exeName.exe" | Select-Object -First 1).FullName
$configPath = if (Test-Path $Config) { (Resolve-Path $Config).Path } else { Join-Path $PSScriptRoot "configs/$Config.json" }

function Send-Key($hwnd, [int]$vk, [int]$scan) {
    [Rs.Win]::PostMessage($hwnd, 0x100, [IntPtr]$vk, [IntPtr](1 -bor ($scan -shl 16))) | Out-Null   # WM_KEYDOWN
    Start-Sleep -Milliseconds 80
    [Rs.Win]::PostMessage($hwnd, 0x101, [IntPtr]$vk, [IntPtr](1 -bor ($scan -shl 16) -bor 0xC0000000)) | Out-Null
}

function Get-Median($values) {
    $s = @($values | Sort-Object)
    if ($s.Count -eq 0) { return $null }
    return $s[[int][math]::Floor($s.Count / 2)]
}

function Read-ProfilerMedian($file) {
    # columns: checkpoint,frame,dt,...  (dt in seconds)
    if (-not (Test-Path $file)) { return $null }
    $dts = Get-Content $file | ForEach-Object { [double]($_.Split(',')[2]) * 1000 }
    return @{ n = @($dts).Count; median = Get-Median $dts }
}

# The Profiler appends to media/csv/<version>/...csv, so find files created by this run.
function Newest-Csv($since) {
    Get-ChildItem (Join-Path $buildDir 'media/csv') -Recurse -Filter '*.csv' |
        Where-Object { $_.LastWriteTime -ge $since -and $_.Name -notmatch 'process_times|ooc_' } |
        Sort-Object LastWriteTime | Select-Object -Last 1
}

cmd /c "mkdir `"$lockDir`" 2>nul"
while ($LASTEXITCODE -ne 0) { Start-Sleep -Seconds 10; cmd /c "mkdir `"$lockDir`" 2>nul" }
try {
    # ---- A: no flags ----
    $assetsConfig = Join-Path $buildDir 'assets/config/scene_config.json'
    Copy-Item $assetsConfig "$assetsConfig.orig" -Force
    Copy-Item $configPath $assetsConfig -Force
    try {
        $start = Get-Date
        $p = Start-Process $exe -WorkingDirectory $buildDir -PassThru -RedirectStandardOutput (Join-Path $buildDir 'neutral_a.log')
        # Wait for the window (scene generation and uploads happen first).
        for ($i = 0; $i -lt 600 -and -not $p.MainWindowHandle; $i++) { Start-Sleep -Milliseconds 500; $p.Refresh() }
        Start-Sleep -Seconds 3
        $pressed = Get-Date
        Send-Key $p.MainWindowHandle 0x54 0x14                      # T
        Start-Sleep -Seconds ($Seconds + 4)
        Send-Key $p.MainWindowHandle 0x1B 0x01                      # Escape
        if (-not $p.WaitForExit(30000)) { $p.Kill() }
        $csvA = Newest-Csv $pressed
        $a = if ($csvA) { Read-ProfilerMedian $csvA.FullName }
    }
    finally { Move-Item "$assetsConfig.orig" $assetsConfig -Force }

    # ---- B: flags ----
    $out = Join-Path $buildDir 'neutral_b_frames.csv'
    $start = Get-Date
    $p = Start-Process $exe -WorkingDirectory $buildDir -PassThru -ArgumentList @(
        '--config', "`"$configPath`"", '--seconds', ($Seconds + 2), '--warmup', 60, '--profiler', 1,
        '--vsync', 'keep', '--frame-csv', "`"$out`"") -RedirectStandardOutput (Join-Path $buildDir 'neutral_b.log')
    $null = $p.Handle
    if (-not $p.WaitForExit(600000)) { $p.Kill() }
    $csvB = Newest-Csv $start
    $b = if ($csvB) { Read-ProfilerMedian $csvB.FullName }
    $h = $null
    if (Test-Path $out) {
        $ms = Import-Csv $out | ForEach-Object { [double]$_.ms }
        $h = @{ n = @($ms).Count; median = Get-Median $ms }
    }
}
finally { cmd /c "rmdir `"$lockDir`"" }

function Show($label, $r) {
    if ($r) { Write-Host ("{0,-34} frames={1,6}  median={2:n3} ms" -f $label, $r.n, $r.median) }
    else { Write-Host ("{0,-34} (no data)" -f $label) }
}
Write-Host "== neutrality $Target / $Config =="
Show 'A no flags, app profiler CSV' $a
Show 'B flags, app profiler CSV' $b
Show 'B flags, harness frame CSV' $h
if ($a -and $h) { Write-Host ("harness (B) vs normal (A): {0:+0.0;-0.0} %" -f (100 * ($h.median - $a.median) / $a.median)) }
if ($a -and $b) { Write-Host ("app CSV  (B) vs normal (A): {0:+0.0;-0.0} %" -f (100 * ($b.median - $a.median) / $a.median)) }
