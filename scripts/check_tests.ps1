# Checks on the light-gear, ke 40000 setup (full three-gear runs), started 20 s apart.
#   dt1ms_ke40000   timestep check (vs full_light_ke40000 at 2 ms)
#   dt1ms_ke80000 / dt1ms_ke160000   is ke 40000 stiff enough? (penetration should level off)
#   press0.2 / press0 / press1.0     how far past the plate face the arm pushes the gear [mm] (default 0.5)
Set-Location C:\IsaacLab
$out = "gear_results\checks"
New-Item -ItemType Directory -Force $out | Out-Null
$runs = @(
    @{name = "dt1ms_ke40000"; args = "--dt 0.001 --gear-ke 40000"},
    @{name = "dt1ms_ke80000"; args = "--dt 0.001 --gear-ke 80000"},
    @{name = "dt1ms_ke160000"; args = "--dt 0.001 --gear-ke 160000"},
    @{name = "press0.2"; args = "--gear-ke 40000 --preload 0.0002"},
    @{name = "press0"; args = "--gear-ke 40000 --preload 0"},
    @{name = "press1.0"; args = "--gear-ke 40000 --preload 0.001"}
)
$procs = @()
foreach ($r in $runs) {
    $dir = "$out\$($r.name)"
    if (Test-Path $dir) { Remove-Item -Recurse -Force $dir }
    $procs += Start-Process cmd -ArgumentList "/c uv run python franka_gear_test.py --scale 2 --light $($r.args) --out $dir > $dir.log 2>&1" -PassThru -WindowStyle Hidden
    "started $($r.name)  $(Get-Date -Format T)"
    Start-Sleep -Seconds 20
}
$procs | ForEach-Object { $_.WaitForExit() }
"all done  $(Get-Date -Format T)"
