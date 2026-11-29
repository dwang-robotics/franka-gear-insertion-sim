# First-grasp and small-gear-push tests: full three-gear runs, light gears, ke 40000, press 0, 1 ms timestep (5 ms force log).
#   base            fingers close as before (~0.8 m/s)
#   close100/close50   finger closing speed limited to 100 / 50 mm/s
#   drive8          minimum grip 8 N instead of 20 N (only the small gear changes: 2.5 x its weight / friction = 4.9 N)
#   close50_drive8  both
#   close50_drive8_seat   both + insertion aimed from where the gear really sits in the hand
Set-Location C:\IsaacLab
$out = "gear_results\grasp"
New-Item -ItemType Directory -Force $out | Out-Null
$common = "--scale 2 --light --gear-ke 40000 --preload 0 --dt 0.001"
$runs = @(
    @{name = "base"; args = ""},
    @{name = "close100"; args = "--close-speed 0.1"},
    @{name = "close50"; args = "--close-speed 0.05"},
    @{name = "drive8"; args = "--drive-force 8"},
    @{name = "close50_drive8"; args = "--close-speed 0.05 --drive-force 8"},
    @{name = "close50_drive8_seat"; args = "--close-speed 0.05 --drive-force 8 --seat-from-hand"}
)
$procs = @()
foreach ($r in $runs) {
    $dir = "$out\$($r.name)"
    if (Test-Path $dir) { Remove-Item -Recurse -Force $dir }
    $procs += Start-Process cmd -ArgumentList "/c uv run python franka_gear_test.py $common $($r.args) --out $dir > $dir.log 2>&1" -PassThru -WindowStyle Hidden
    "started $($r.name)  $(Get-Date -Format T)"
    Start-Sleep -Seconds 20
}
$procs | ForEach-Object { $_.WaitForExit() }
"all done  $(Get-Date -Format T)"
