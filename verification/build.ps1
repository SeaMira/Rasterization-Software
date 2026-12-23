# Builds the six kept targets in Release. Works from any worktree of the repo.
#   powershell -NoProfile -ExecutionPolicy Bypass -File verification/build.ps1
[CmdletBinding()]
param(
    [string]$Preset = 'ninja-release',
    [string[]]$Targets = @(
        'seq_cylinder_proj', 'fst_gpu_cylinders', 'snd_gpu_cylinders',
        'std_gpu_cull', 'cuda_hybrid_binning_pipeline', 'cuda_outofcore_pipeline'),
    # Parallel compile jobs; 0 = all cores. Lower it when several worktrees build at once.
    [int]$Jobs = 0,
    # Also builds the optional ray tracing baseline (downloads the OptiX headers).
    [switch]$Optix,
    # Connects the profiler (downloads it, see docs/profiler.md).
    [switch]$Profiler,
    # Also compiles the kernels of CUDA to record by SM (implies -Profiler); use another -Preset for it.
    [switch]$ProfilerSm,
    [switch]$Clean
)

$ErrorActionPreference = 'Stop'
if ($Jobs -gt 0) { $env:CMAKE_BUILD_PARALLEL_LEVEL = $Jobs }
$repo = Split-Path -Parent $PSScriptRoot
Set-Location $repo

# Submodules are not checked out automatically in a new worktree.
if (-not (Test-Path 'extern/chemfiles/CMakeLists.txt') -or -not (Test-Path 'extern/SDL/CMakeLists.txt') -or
    -not (Test-Path 'extern/imgui/imgui.cpp') -or -not (Test-Path 'extern/glm/glm/glm.hpp')) {
    git submodule update --init --recursive
    if ($LASTEXITCODE -ne 0) { throw 'git submodule update failed' }
}

# Import the MSVC developer environment (cl, ninja, rc) into this process.
$vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio/Installer/vswhere.exe'
$vs = & $vswhere -latest -products '*' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
if (-not $vs) { throw 'No Visual Studio with the C++ toolset found' }
$vcvars = Join-Path $vs 'VC/Auxiliary/Build/vcvars64.bat'
cmd /c "`"$vcvars`" >nul 2>&1 && set" | ForEach-Object {
    $i = $_.IndexOf('=')
    if ($i -gt 0) { Set-Item -Path "env:$($_.Substring(0, $i))" -Value $_.Substring($i + 1) }
}

# CMakeLists.txt calls check_language(CUDA) before project(), which hands an empty
# CMAKE_MAKE_PROGRAM to its sub-configure. CUDA is then silently disabled and the
# CUDA targets do not exist, so the Ninja path must be passed explicitly.
$configureArgs = @('--preset', $Preset)
# Explicit both ways: the option stays in the CMake cache between calls.
if ($Optix) { $configureArgs += '-DBUILD_OPTIX_VERSION=ON'; $Targets += 'cuda_optix_pipeline' }
else { $configureArgs += '-DBUILD_OPTIX_VERSION=OFF' }
$configureArgs += "-DRASTER_PROFILER=$(if ($Profiler -or $ProfilerSm) { 'ON' } else { 'OFF' })"
$configureArgs += "-DRASTER_PROFILER_SM=$(if ($ProfilerSm) { 'ON' } else { 'OFF' })"
if ($Preset -like 'ninja*') {
    $ninja = (Get-Command ninja -ErrorAction SilentlyContinue).Source
    if (-not $ninja) { $ninja = Join-Path $vs 'Common7/IDE/CommonExtensions/Microsoft/CMake/Ninja/ninja.exe' }
    if (-not (Test-Path $ninja)) { throw 'ninja not found' }
    $configureArgs += "-DCMAKE_MAKE_PROGRAM=$($ninja -replace '\\', '/')"
}

$cmake = 'D:/Program Files (x86)/CMake/bin/cmake.exe'
if (-not (Test-Path $cmake)) { $cmake = 'cmake' }

$buildDir = Join-Path $repo "out/build/$Preset"
if ($Clean -and (Test-Path $buildDir)) { Remove-Item -Recurse -Force $buildDir }

# CUDA 13 headers reject MSVC's traditional preprocessor (error C1189 in cccl), so
# the CUDA targets need the conforming one. CUDAFLAGS only seeds a new cache.
$env:CUDAFLAGS = '-Xcompiler=/Zc:preprocessor'
$cache = Join-Path $buildDir 'CMakeCache.txt'
if ((Test-Path $cache) -and -not (Select-String -Quiet -SimpleMatch 'Zc:preprocessor' $cache)) {
    Remove-Item -Force $cache
    Remove-Item -Recurse -Force (Join-Path $buildDir 'CMakeFiles')
}

# Native tools write warnings to stderr; rely on exit codes instead.
$ErrorActionPreference = 'Continue'
$sw = [Diagnostics.Stopwatch]::StartNew()

& $cmake @configureArgs
if ($LASTEXITCODE -ne 0) { Write-Host "CONFIGURE FAILED"; exit 1 }
Write-Host ("configure: {0:n0} s" -f $sw.Elapsed.TotalSeconds)

# All targets in one call, so that Ninja runs them in parallel. The loop below only
# finds out which target failed; for the ones already built it has nothing to do.
$keepGoing = if ($Preset -like 'ninja*') { @('--', '-k', '0') } else { @() }
& $cmake --build $buildDir --config Release --target @Targets @keepGoing
Write-Host ("parallel build: {0:n0} s" -f $sw.Elapsed.TotalSeconds)

$failed = @()
$status = [ordered]@{}
foreach ($t in $Targets) {
    $t0 = $sw.Elapsed.TotalSeconds
    & $cmake --build $buildDir --config Release --target $t
    $ok = $LASTEXITCODE -eq 0
    $status[$t] = $ok
    if (-not $ok) { $failed += $t }
    Write-Host ("TARGET {0}: {1} ({2:n0} s)" -f $t, $(if ($ok) { 'OK' } else { 'FAILED' }), ($sw.Elapsed.TotalSeconds - $t0))
}
$status | ConvertTo-Json | Set-Content -Encoding ascii (Join-Path $buildDir 'build_status.json')

# The apps load assets/ relative to the build directory. The CMake copy step only
# runs when that folder is missing, so edited shaders would stay stale.
$assets = Join-Path $buildDir 'assets'
if (Test-Path $assets) { Remove-Item -Recurse -Force $assets }
Copy-Item -Recurse (Join-Path $repo 'assets') $assets
Write-Host ("total: {0:n0} s" -f $sw.Elapsed.TotalSeconds)
if ($failed.Count) { Write-Host "FAILED: $($failed -join ', ')"; exit 1 }
exit 0
