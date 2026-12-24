# Records the same still pose with the profiler alone, with Nsight Graphics alone and with both at once.
# Run it as administrator: Nsight reads restricted counters of the GPU. Results in out/nsight/<case>/<mode>-<n>.
# Nsight closes the program after the capture, so "both" leaves no session: it only gives more captures.
param([string]$Preset = 'ninja-release', [int]$Launches = 2, [string]$Only = '', [string]$Out = 'out/nsight')
$repo = (Resolve-Path "$PSScriptRoot/../../..").Path
$ngfx = 'C:\Program Files\NVIDIA Corporation\Nsight Graphics 2026.2.0\host\windows-desktop-nomad-x64\ngfx.exe'
$dir = "$repo\out\build\$Preset"
$root = Join-Path $repo $Out
New-Item -ItemType Directory -Force $root | Out-Null
$log = "$root\log.txt"
function Say($text) { "$(Get-Date -Format HH:mm:ss) $text" | Out-File $log -Append -Encoding utf8 }

$programs = [ordered]@{
    'fst'           = @('fst_parallel\gpu_cull\fst_gpu_cylinders', '')
    'snd'           = @('snd_parallel\gpu_cull\snd_gpu_cylinders', '')
    'std'           = @('standard\gpu_cull\std_gpu_cull', '')
    'hybrid'        = @('cuda_hybrid_binning\cuda_hybrid_binning_pipeline', '')
    'hybrid-stream' = @('cuda_hybrid_binning\cuda_hybrid_binning_pipeline', '--toggle cuda_graph')
    'ooc'           = @('cuda_outofcore\cuda_outofcore_pipeline', '')
}
$lock = 'D:\Users\Escritorio\.rs-gpu-lock'
Say 'waiting for the GPU'
while ($true) { try { New-Item -ItemType Directory $lock -ErrorAction Stop | Out-Null; break } catch { Start-Sleep 1 } }
try {
    for ($n = 1; $n -le $Launches; $n++) {
        foreach ($scene in 'package_552k', 'loaded_1aga') {
            foreach ($name in $programs.Keys) {
                $case = "$name-$scene"
                if ($Only -and $case -notmatch $Only) { continue }
                $exe = "$dir\bin\$($programs[$name][0]).exe"
                $start = 300; $frames = 4000
                if ($name -eq 'fst') { $start = 100; $frames = 600 }
                $common = "--config $repo\verification\configs\$scene.json --hold 60 --warmup 60 $($programs[$name][1])"
                $modes = @('solo', 'nsight', 'both')
                if ($n % 2 -eq 0) { [array]::Reverse($modes) }
                foreach ($mode in $modes) {
                    $folder = "$root\$case\$mode-$n"
                    if (Test-Path $folder) { continue }
                    New-Item -ItemType Directory -Force $folder | Out-Null
                    $watch = [Diagnostics.Stopwatch]::StartNew()
                    $env:RS_PROFILE = if ($mode -eq 'nsight') { '' } else { "$folder\session" }
                    if ($mode -eq 'solo') {
                        $q = "$common --frames 400"
                        $p = Start-Process $exe -ArgumentList $q -WorkingDirectory $dir -NoNewWindow -PassThru -RedirectStandardOutput "$folder\app.txt"
                    } else {
                        # Every option needs "="; "unaltered" leaves the clocks of the GPU as they are.
                        $q = "--activity=`"GPU Trace Profiler`" --platform=`"Windows (x86_64)`" --exe=`"$exe`" --dir=`"$dir`" --args=`"$common --frames $frames`" --env=`"RS_PROFILE=$($env:RS_PROFILE);`" --output-dir=`"$folder`" --start-after-frames=$start --limit-to-frames=15 --max-duration-ms=1000 --set-gpu-clocks=unaltered --auto-export"
                        $p = Start-Process $ngfx -ArgumentList $q -NoNewWindow -PassThru -RedirectStandardOutput "$folder\ngfx.txt"
                    }
                    $null = $p.Handle
                    if (-not $p.WaitForExit(120000)) { taskkill /T /F /PID $p.Id | Out-Null; Say "$case $mode-$n TIMEOUT" }
                    Say "$case $mode-$n exit $($p.ExitCode) $([int]$watch.Elapsed.TotalSeconds) s, files: $((Get-ChildItem $folder -Recurse -File).Count)"
                }
            }
        }
    }
} finally { Remove-Item $lock; Say 'end' }
