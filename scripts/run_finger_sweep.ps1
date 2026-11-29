# Finger-gear contact softness sweep at 2x size. Only the finger shapes change; gear/shaft/floor stay at ke 2500, kd 100.
# The Franka fingers default to an authored solref (0.01 s, 1) = ke 10000, kd 200; that run is fingerdefault.csv.
# Damping is critical for each finger setting (kd = 2 sqrt(ke)). Run from C:\IsaacLab.
$out = "gear_results/finger_soft"
New-Item -ItemType Directory -Force $out | Out-Null
foreach ($ke in 2500, 1000, 400, 100, 25) {
    Write-Output "=== finger ke $ke  $(Get-Date -Format HH:mm:ss)"
    uv run python franka_gear_test.py --scale 2 --finger-ke $ke --out $out *> "$out/run_fingerke$ke.log"
    Write-Output "    exit $LASTEXITCODE  $(Get-Date -Format HH:mm:ss)"
}
