# Reruns the double-size gear runs after the small-gear boss clearance fix (build_gear_assets.py).
# Run from C:\IsaacLab:  powershell -File gear_results\rerun_after_boss_fix.ps1
# (cmd /c does the log redirection: PowerShell 5.1 would turn the simulator's stderr messages into errors)
Set-Location C:\IsaacLab
$fs = "gear_results\finger_soft"
$tag = "x2_gears_euler_ke2500_kd100_dt2ms"

"=== default fingers  $(Get-Date -Format T)"
cmd /c "uv run python franka_gear_test.py --scale 2 --out $fs > $fs\run_fingerdefault.log 2>&1"
if ($LASTEXITCODE -ne 0) { throw "default run failed, see $fs\run_fingerdefault.log" }
foreach ($ext in "csv", "png") { Move-Item -Force "$fs\$tag.$ext" "$fs\${tag}_fingerdefault.$ext" }
Move-Item -Force "$fs\${tag}_forces.csv" "$fs\${tag}_fingerdefault_forces.csv"
Copy-Item -Force "$fs\${tag}_fingerdefault.csv" "gear_results\$tag.csv"
Copy-Item -Force "$fs\${tag}_fingerdefault_forces.csv" "gear_results\${tag}_forces.csv"

foreach ($ke in 2500, 1000, 400, 100, 25) {
    "=== finger ke $ke  $(Get-Date -Format T)"
    cmd /c "uv run python franka_gear_test.py --scale 2 --finger-ke $ke --out $fs > $fs\run_fingerke$ke.log 2>&1"
    if ($LASTEXITCODE -ne 0) { throw "finger ke $ke run failed, see $fs\run_fingerke$ke.log" }
}
"=== all done  $(Get-Date -Format T)"
