# Frame times of versions that live in different branches, interleaved in one session.
#   -Base: worktree of fix/binning-cylinder-edges, -Graph: perf/cuda-graphs, -Optix: feat/optix-baseline,
#   all of them built with verification/build.ps1. Then: python -I joint_report.py <Out>
# The order rotates by 3 positions in every pass, so a slow moment does not always fall on the same version.
param([Parameter(Mandatory)][string]$Base, [Parameter(Mandatory)][string]$Graph,
      [Parameter(Mandatory)][string]$Optix, [Parameter(Mandatory)][string]$Out, [int]$Passes = 5)
$htb = 'cuda_hybrid_binning_pipeline'; $rt = 'cuda_optix_pipeline'
# name, worktree, target, config, extra arguments
$variants = @(
    @('opengl',           $Base,  'std_gpu_cull', 'package_552k',     @()),
    @('opengl_occlusion', $Base,  'std_gpu_cull', 'package_552k_occ', @()),
    @('htb',              $Graph, $htb, 'package_552k', @('--cuda-graph', '0')),  # the graph is on by default since 2026-12-19
    @('htb_edges',        $Base,  $htb, 'package_552k', @()),
    @('htb_graph',        $Graph, $htb, 'package_552k', @('--cuda-graph')),
    @('optix_custom',     $Optix, $rt,  'package_552k', @()),
    @('optix_spheres',    $Optix, $rt,  'package_552k', @('--builtin-spheres')),
    @('optix_both',       $Optix, $rt,  'package_552k', @('--builtin-spheres', '--builtin-cylinders'))
)
$failed = 0
for ($p = 1; $p -le $Passes; $p++) {
    foreach ($scope in 'both', 'spheres') {
        for ($i = 0; $i -lt $variants.Count; $i++) {
            $name, $tree, $target, $config, $extra = $variants[($i + 3 * $p) % $variants.Count]
            # Without bonds the last mode is the same as optix_spheres and the edge fix does nothing.
            if ($scope -eq 'spheres' -and $name -in 'optix_both', 'htb_edges') { continue }
            $all = @($extra)
            if ($scope -eq 'spheres') { $all += '--toggle', 'cylinders' }
            $more = @{}
            if ($all.Count) { $more.ExtraArgs = $all }
            Push-Location $tree
            & "$tree/verification/run_one.ps1" -Target $target -Config $config -OutDir "out/joint/$name" `
                -Frames 480 -Warmup 60 -Poses '' @more
            if ($LASTEXITCODE -ne 0) { $failed++ }
            Pop-Location
            $to = "$Out/pass$p/$scope/$name"
            New-Item -ItemType Directory -Force $to | Out-Null
            Copy-Item "$tree/out/joint/$name/$config/$target/*" $to -Force
        }
    }
}
Write-Host "Failed runs: $failed"
if ($failed) { exit 1 }
exit 0
