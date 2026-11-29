# Smoothing tests on top of the best grasp settings (close 50 mm/s, 8 N min grip, aim from gear in hand, press 0,
# light gears, gear ke 40000, 1 ms timestep). Full three-gear runs, started 20 s apart. Compare with grasp\close50_drive8_seat.
#   handoff        no command jump when the arm switches to / from the planned turn
#   setdown        lower the gear 0.5 mm onto the shaft before letting go (bore clearance), so it does not drop
#   both           handoff + setdown
#   both_kd800     + overdamped gear contact (same stiffness, damping ratio 2)
#   both_fke40000  + finger contacts as stiff as the gear contacts
#   both_kd800_fke40000   all of the above
Set-Location C:\IsaacLab
$out = "gear_results\smooth"
New-Item -ItemType Directory -Force $out | Out-Null
$common = "--scale 2 --light --gear-ke 40000 --preload 0 --dt 0.001 --close-speed 0.05 --drive-force 8 --seat-from-hand"
$both = "--smooth-handoff --set-down 0.0005"
$runs = @(
    @{name = "handoff"; args = "--smooth-handoff"},
    @{name = "setdown"; args = "--set-down 0.0005"},
    @{name = "both"; args = $both},
    @{name = "both_kd800"; args = "$both --gear-kd 800"},
    @{name = "both_fke40000"; args = "$both --finger-ke 40000"},
    @{name = "both_kd800_fke40000"; args = "$both --gear-kd 800 --finger-ke 40000 --finger-kd 800"}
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
