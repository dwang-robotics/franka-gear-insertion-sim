# Restart the penetration-test runs that ran out of GPU memory at startup, 20 s apart so start-ups don't overlap.
Set-Location C:\IsaacLab
$out = "gear_results\penetration"
$args_for = @{ "steel_ke2500" = ""; "light_ke2500" = "--light"; "light_ke10000" = "--light --gear-ke 10000"; "light_ke40000" = "--light --gear-ke 40000" }
$procs = @()
foreach ($log in Get-ChildItem "$out\*.log") {
    if (-not (Select-String -Path $log.FullName -Pattern "out of memory" -Quiet)) { continue }
    $name = $log.BaseName                      # e.g. light_ke10000_gear20
    $g = $name.Substring($name.LastIndexOf("_") + 1)
    $case = $name.Substring(0, $name.LastIndexOf("_"))
    $dir = "$out\$name"
    if (Test-Path $dir) { Remove-Item -Recurse -Force $dir }
    $procs += Start-Process cmd -ArgumentList "/c uv run python franka_gear_test.py --scale 2 --gears $g $($args_for[$case]) --out $dir > $dir.log 2>&1" -PassThru -WindowStyle Hidden
    "restarted $name  $(Get-Date -Format T)"
    Start-Sleep -Seconds 20
}
$procs | ForEach-Object { $_.WaitForExit() }
"retries done  $(Get-Date -Format T)"
