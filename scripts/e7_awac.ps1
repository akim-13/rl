# E7 for Windows PowerShell: the same arms and commands as scripts/e7_awac.sh, which says what each arm is.
# Run from the repository root, with the venv set up as in the README:
#     powershell -ExecutionPolicy Bypass -File scripts\e7_awac.ps1 -DryRun   # print every command, run nothing
#     powershell -ExecutionPolicy Bypass -File scripts\e7_awac.ps1           # run it (about 3 hours)
# Training output goes to results\outer_<name>.stdout.txt and .stderr.txt. The script stops at the first
# command that fails; a training whose folder already holds a model fails on purpose (nothing is overwritten).
param([switch]$DryRun)

$ErrorActionPreference = "Stop"
Set-Location (Join-Path $PSScriptRoot "..")
$Py = ".venv\Scripts\python.exe"
if (-not $DryRun -and -not (Test-Path $Py)) { throw "$Py not found: create the venv first (see README.md)" }
$Workers = [Math]::Max(1, [int]$env:NUMBER_OF_PROCESSORS)  # one evaluation run per CPU core
$Levels = @("--n-step", "10", "--lr-levels", "3e-5,1e-4,1e-3", "--epsilon-levels", "0.1")
$Online = @("--envs", "11", "--rounds", "36") + $Levels
$Logged = "results/outer/e3_lronly_s0/replay_buffer.npz"

function Start-Training([string]$Name, [string[]]$Arguments) {
    # Starts one training in the background, its output in results\outer_<Name>.stdout.txt and .stderr.txt
    $allArguments = @("-m", "dac.outer_awac", "train", "--name", $Name) + $Arguments
    Write-Host "train $Name : $Py $($allArguments -join ' ')"
    if ($DryRun) { return $null }
    $process = Start-Process -FilePath $Py -ArgumentList $allArguments -NoNewWindow -PassThru -WorkingDirectory (Get-Location) `
        -RedirectStandardOutput "results\outer_$Name.stdout.txt" -RedirectStandardError "results\outer_$Name.stderr.txt"
    $null = $process.Handle  # keeps the exit code readable after the process ends
    return $process
}

function Wait-Training([System.Diagnostics.Process[]]$Processes, [string[]]$Names) {
    for ($i = 0; $i -lt $Processes.Count; $i++) {
        if ($null -eq $Processes[$i]) { continue }
        $Processes[$i].WaitForExit()
        if ($Processes[$i].ExitCode -ne 0) {
            throw "training $($Names[$i]) failed: see results\outer_$($Names[$i]).stderr.txt"
        }
        Write-Host "finished $($Names[$i])"
    }
}

function Invoke-Python([string[]]$Arguments) {
    Write-Host "$Py $($Arguments -join ' ')"
    if ($DryRun) { return }
    & $Py @Arguments
    if ($LASTEXITCODE -ne 0) { throw "failed: $Py $($Arguments -join ' ')" }
}

# Offline only, from e3_lronly_s0's logged transitions: the default temperature, then 0.03 and 0.3
$offline = Start-Training "awac_off_e3" (@("--rounds", "0") + $Levels + @("--offline-data", $Logged))
Wait-Training @($offline) @("awac_off_e3")
foreach ($temperature in @("0.03", "0.3")) {
    $name = "awac_off_e3_t$temperature"
    $process = Start-Training $name (@("--rounds", "0") + $Levels + @("--temperature", $temperature, "--offline-data", $Logged))
    Wait-Training @($process) @($name)
}

# Online only, AWAC seeds 0 and 1 side by side (the budget and inner seeds of e3_lronly_s0 and e4_lronly_s1)
$seed0 = Start-Training "awac_lronly_s0" (@("--seed", "0") + $Online)
$seed1 = Start-Training "awac_lronly_s1" (@("--seed", "1") + $Online)
Wait-Training @($seed0, $seed1) @("awac_lronly_s0", "awac_lronly_s1")

# e3's logged transitions first, then 36 online rounds (twice B's experience: report it separately)
$both = Start-Training "awac_off_on_e3" (@("--seed", "0") + $Online + @("--offline-data", $Logged))
Wait-Training @($both) @("awac_off_on_e3")

# Validation seeds 30..59 only; the test seeds 0..29 stay for the arm chosen here
foreach ($name in @("awac_off_e3", "awac_off_e3_t0.03", "awac_off_e3_t0.3", "awac_lronly_s0", "awac_lronly_s1", "awac_off_on_e3")) {
    Invoke-Python @("-m", "dac.outer_awac", "evaluate", "--model", "results/outer/$name/model.pt",
                    "--seeds", "30:60", "--workers", "$Workers", "--name", "val_$name")
}
Invoke-Python @("scripts/compare.py", "val_lr_gate", "val_e3_lronly_s0", "val_e4_lronly_s1", "val_awac_lronly_s0",
                "val_awac_lronly_s1", "val_awac_lronly_s0+val_awac_lronly_s1", "val_awac_off_e3", "val_awac_off_on_e3")
Invoke-Python @("scripts/compare.py", "val_e3_lronly_s0", "val_awac_off_e3_t0.03", "val_awac_off_e3", "val_awac_off_e3_t0.3")
