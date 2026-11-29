# Reruns the six double-size runs (default fingers + 5 soft-finger settings), three at a time.
# Each run gets its own output folder so parallel runs never write the same file; results are moved into place after.
# Run from anywhere:  powershell -File C:\IsaacLab\gear_results\rerun_parallel.ps1
Set-Location C:\IsaacLab
$fs = "gear_results\finger_soft"
$tag = "x2_gears_euler_ke2500_kd100_dt2ms"
$runs = @(@{name = "default"; args = ""}) + (2500, 1000, 400, 100, 25 | ForEach-Object { @{name = "ke$_"; args = "--finger-ke $_"} })

function Start-Run($r) {
    $out = "$fs\tmp_$($r.name)"
    New-Item -ItemType Directory -Force $out | Out-Null
    Start-Process cmd -ArgumentList "/c uv run python franka_gear_test.py --scale 2 $($r.args) --out $out > $fs\run_finger$($r.name).log 2>&1" -PassThru -WindowStyle Hidden
}

$per = if ($env:GEAR_PARALLEL) { [int]$env:GEAR_PARALLEL } else { 3 }  # all six together use about 4 GB of GPU memory
for ($i = 0; $i -lt $runs.Count; $i += $per) {
    $batch = $runs[$i..([Math]::Min($i + $per - 1, $runs.Count - 1))]
    "=== starting $(($batch | ForEach-Object { $_.name }) -join ', ')  $(Get-Date -Format T)"
    $procs = $batch | ForEach-Object { Start-Run $_ }
    $procs | ForEach-Object { $_.WaitForExit() }
}

foreach ($r in $runs) {
    $out = "$fs\tmp_$($r.name)"
    $src = Get-ChildItem $out -Filter "*.csv" | Where-Object { $_.Name -notmatch "_forces" } | Select-Object -First 1
    if (-not $src) { "FAILED: $($r.name), see $fs\run_finger$($r.name).log"; continue }
    $base = $src.BaseName
    $dst = if ($r.name -eq "default") { "${tag}_fingerdefault" } else { $base }
    Move-Item -Force "$out\$base.csv" "$fs\$dst.csv"
    Move-Item -Force "$out\$base.png" "$fs\$dst.png"
    Move-Item -Force "$out\${base}_forces.csv" "$fs\${dst}_forces.csv"
    if ($r.name -eq "default") {
        Copy-Item -Force "$fs\$dst.csv" "gear_results\$tag.csv"
        Copy-Item -Force "$fs\${dst}_forces.csv" "gear_results\${tag}_forces.csv"
    }
    Remove-Item -Recurse -Force $out
    "ok: $($r.name)"
}
"=== all done  $(Get-Date -Format T)"
