# Gripper-into-gear penetration test: single-gear runs, two batches of six, started 20 s apart (12 at once ran out of GPU memory).
#   steel  = current double-size steel gears, gear contact as before (ke 2500 / kd 100)
#   light  = gears with the small one at 100 g (gear_assets/x2_light), gear contact ke 2500 / 10000 / 40000
# Results: gear_results\penetration\<case>_<gear>\  (CSV + *_forces.csv with the penetration columns) and .log
Set-Location C:\IsaacLab
$out = "gear_results\penetration"
New-Item -ItemType Directory -Force $out | Out-Null
$cases = @(
    @{name = "steel_ke2500"; args = ""},
    @{name = "light_ke2500"; args = "--light"},
    @{name = "light_ke10000"; args = "--light --gear-ke 10000"},
    @{name = "light_ke40000"; args = "--light --gear-ke 40000"}
)
$runs = foreach ($c in $cases) { foreach ($g in "gear20", "gear40", "gear60") { @{name = "$($c.name)_$g"; gear = $g; args = $c.args} } }
for ($b = 0; $b -lt $runs.Count; $b += 6) {
    $procs = @()
    foreach ($r in $runs[$b..([Math]::Min($b + 5, $runs.Count - 1))]) {
        $dir = "$out\$($r.name)"
        if (Test-Path $dir) { Remove-Item -Recurse -Force $dir }
        $procs += Start-Process cmd -ArgumentList "/c uv run python franka_gear_test.py --scale 2 --gears $($r.gear) $($r.args) --out $dir > $dir.log 2>&1" -PassThru -WindowStyle Hidden
        "started $($r.name)  $(Get-Date -Format T)"
        Start-Sleep -Seconds 20
    }
    $procs | ForEach-Object { $_.WaitForExit() }
    "batch done  $(Get-Date -Format T)"
}
"all done  $(Get-Date -Format T)"
