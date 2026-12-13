<#
.SYNOPSIS
Windows PowerShell launcher for Anthro-01 PPO RL training and policy export
on an RTX 3080 Laptop GPU (16 GB VRAM, 8-core CPU, 64 GB RAM).

.DESCRIPTION
Runs preflight dependency and CUDA checks, launches Stable-Baselines3 PPO
training via rl/train_ppo.py, exports a self-contained pure-ASCII
humanoid-robotics/anthro-policy/1 JSON policy via rl/export_policy.py, and
verifies PyTorch, NumPy, and pure-stdlib/JS-schema inference parity.

This script is part of a personal hobby and learning AI-assisted scaffold.
Anthro-01 policies are strictly simulation-only (simulation_only: true,
physical_operation_authorized: false, manufacturing_release: false) and
never authorize physical robot control.

Compatible with Windows PowerShell 5.1 and PowerShell 7+.

.PARAMETER Task
Anthro-01 RL task to train: "stand_balance" or "track_reference_gait".

.PARAMETER TotalTimesteps
Total environment timesteps to train (default: 2000000).

.PARAMETER NEnvs
Number of parallel MuJoCo environments (default: 8). Uses SubprocVecEnv
when greater than 1.

.PARAMETER Seed
Master deterministic PRNG seed (default: 42).

.PARAMETER Device
PyTorch compute device: "cuda" (default), "auto", or "cpu".

.PARAMETER RunDir
Directory for checkpoints, final.zip, and final.vecnorm.pkl. Defaults to
rl/runs/rtx3080_<Task>_<timestamp>.

.PARAMETER ExportOut
Output path for the exported humanoid-robotics/anthro-policy/1 JSON file.
Defaults to robots/anthro-01/policies/trained_<Task>.json when
TotalTimesteps >= 500000, or <RunDir>/smoke_<Task>.json when
TotalTimesteps < 500000 so short smoke runs do not overwrite tracked policies.

.PARAMETER Quality
Optional policy quality tag override. When omitted, defaults honestly to
"trained_rtx3080" when TotalTimesteps >= 500000, or "smoke_short_run" when
TotalTimesteps < 500000 so short test runs are never mislabeled.

.PARAMETER NetArch
Comma-separated MLP hidden layer widths passed to --net-arch (default: 256,256).

.PARAMETER NSteps
Optional rollout steps per env per PPO update. When 0 (default), uses 1024
for workstation runs (TotalTimesteps >= 100000 and >= 1024 * NEnvs) and
defers to rl/train_ppo.py auto-sizing for shorter runs.

.PARAMETER BatchSize
PPO minibatch size passed to --batch-size (default: 512).

.PARAMETER LearningRate
PPO Adam learning rate passed to --learning-rate (default: 0.0003).

.PARAMETER FrameSkip
MuJoCo physics substeps per control step passed to --frame-skip (default: 5).

.PARAMETER MaxEpisodeSteps
Maximum control steps per episode passed to --max-episode-steps (default: 500).

.PARAMETER ImitationWeights
Joint-group imitation MSE weights for track_reference_gait passed to
--imitation-weights (default: "default" -> legs=4,trunk=2,arms=1,hands=0.1;
also accepts "uniform" or comma-separated group=val overrides).

.PARAMETER ResumeModel
Optional saved SB3 PPO .zip checkpoint path passed to --resume-model.

.PARAMETER ResumeVecNorm
Optional saved VecNormalize .pkl path passed to --resume-vecnorm (requires
-ResumeModel; defaults to sibling .vecnorm.pkl when omitted).

.PARAMETER InitPolicy
Optional humanoid-robotics/anthro-policy/1 JSON path passed to --init-from-policy
to warm-start actor weights and VecNormalize stats (mutually exclusive with
-ResumeModel).

.PARAMETER InitLogStd
Initial action log_std passed to --init-log-std when -InitPolicy is supplied
(default: -2.5 -> std ~= 0.082 so [0, 1] standing behavior is preserved).

.PARAMETER CheckpointFreq
Total timesteps between periodic SB3 checkpoints (default: 100000).

.PARAMETER PelvisWeldStand
Pass --pelvis-weld-stand to weld pelvis height for rapid bench/upper-body tests.

.PARAMETER RunBatchEval
Run optional Step 4/4 closed-loop CPU batch evaluation via rl/batch_rollout.py
after policy export and parity verification.

.PARAMETER EvalEnvs
Parallel CPU environments for -RunBatchEval (default: 4).

.PARAMETER EvalSteps
Control steps per environment for -RunBatchEval (default: 100).

.PARAMETER EvalTerminateOnCollapse
Pass --terminate-on-collapse to rl/batch_rollout.py during -RunBatchEval.

.PARAMETER DryRun
Print resolved configuration, preflight checks, and exact Python commands
without launching training or writing files.

.PARAMETER SkipParityCheck
Skip exporting the 3-case parity fixture and running the post-export
stdlib/JS vs NumPy parity verification check.

.EXAMPLE
.\rl\train_rtx3080.ps1 -DryRun

.EXAMPLE
.\rl\train_rtx3080.ps1 -Task stand_balance -TotalTimesteps 2000000 -NEnvs 8 -RunBatchEval

.EXAMPLE
.\rl\train_rtx3080.ps1 -Task track_reference_gait -TotalTimesteps 5000000 -NEnvs 8

.EXAMPLE
.\rl\train_rtx3080.ps1 -Task stand_balance -TotalTimesteps 2000000 -ResumeModel rl/runs/prev/final.zip -LearningRate 0.0001

.EXAMPLE
.\rl\train_rtx3080.ps1 -Task stand_balance -TotalTimesteps 2000 -NEnvs 1 -Device cpu -ExportOut rl/runs/smoke_local.json
#>

[CmdletBinding()]
param(
    [ValidateSet("stand_balance", "track_reference_gait")]
    [string]$Task = "stand_balance",

    [ValidateRange(1, 2147483647)]
    [int]$TotalTimesteps = 2000000,

    [ValidateRange(1, 2147483647)]
    [int]$NEnvs = 8,

    [ValidateRange(0, 2147483647)]
    [int]$Seed = 42,

    [ValidateSet("auto", "cpu", "cuda")]
    [string]$Device = "cuda",

    [string]$RunDir = "",

    [string]$ExportOut = "",

    [string]$Quality = "",

    [string]$NetArch = "256,256",

    [ValidateRange(0, 2147483647)]
    [int]$NSteps = 0,

    [ValidateRange(1, 2147483647)]
    [int]$BatchSize = 512,

    [ValidateRange(0.0000001, 1.0)]
    [double]$LearningRate = 0.0003,

    [ValidateRange(1, 2147483647)]
    [int]$FrameSkip = 5,

    [ValidateRange(1, 2147483647)]
    [int]$MaxEpisodeSteps = 500,

    [string]$ImitationWeights = "default",

    [string]$ResumeModel = "",

    [string]$ResumeVecNorm = "",

    [string]$InitPolicy = "",

    [ValidateRange(-10.0, 2.0)]
    [double]$InitLogStd = -2.5,

    [ValidateRange(1, 2147483647)]
    [int]$CheckpointFreq = 100000,

    [switch]$PelvisWeldStand,

    [switch]$RunBatchEval,

    [ValidateRange(1, 2147483647)]
    [int]$EvalEnvs = 4,

    [ValidateRange(1, 2147483647)]
    [int]$EvalSteps = 100,

    [switch]$EvalTerminateOnCollapse,

    [switch]$DryRun,

    [switch]$SkipParityCheck
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

function Format-ArgForDisplay {
    param([string]$Arg)
    if ($null -eq $Arg) {
        return '""'
    }
    if ($Arg.Length -eq 0 -or $Arg -match '[\s"''<>&|;,]') {
        $escaped = $Arg.Replace('"', '\"')
        return '"' + $escaped + '"'
    }
    return $Arg
}

function Format-CommandLine {
    param(
        [string]$Executable,
        [string[]]$Arguments
    )
    $parts = New-Object System.Collections.Generic.List[string]
    [void]$parts.Add((Format-ArgForDisplay -Arg $Executable))
    foreach ($item in @($Arguments)) {
        [void]$parts.Add((Format-ArgForDisplay -Arg $item))
    }
    return ($parts.ToArray() -join " ")
}

function Write-InstallHints {
    Write-Host ""
    Write-Host "Recommended Windows RTX 3080 CUDA environment setup (run from repo root):"
    Write-Host "  Option A - Persistent local .venv using uv (recommended; avoids re-resolving CUDA torch):"
    Write-Host "    uv venv .venv --python 3.12"
    Write-Host "    uv pip install --python .venv\Scripts\python.exe torch --index-url https://download.pytorch.org/whl/cu124"
    Write-Host "    uv pip install --python .venv\Scripts\python.exe mujoco==4.1.0 gymnasium stable-baselines3 numpy"
    Write-Host ""
    Write-Host "  Option B - Standard Python venv + pip:"
    Write-Host "    python -m venv .venv"
    Write-Host "    .\.venv\Scripts\python.exe -m pip install --upgrade pip"
    Write-Host "    .\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cu124"
    Write-Host "    .\.venv\Scripts\python.exe -m pip install mujoco==4.1.0 gymnasium stable-baselines3 numpy"
    Write-Host ""
    Write-Host "  Note: On Windows, default PyPI installs CPU-only PyTorch unless you pass:"
    Write-Host "    torch --index-url https://download.pytorch.org/whl/cu124"
    Write-Host ""
}

function Find-ApplicationCommand {
    param(
        [string]$Name,
        [bool]$SkipWindowsAppsStub = $false
    )
    $candidates = @(Get-Command -Name $Name -CommandType Application -All -ErrorAction SilentlyContinue)
    if ($SkipWindowsAppsStub) {
        return ($candidates | Where-Object {
            $null -ne $_ -and
            -not [string]::IsNullOrWhiteSpace($_.Source) -and
            $_.Source -notlike "*\Microsoft\WindowsApps\python*.exe"
        } | Select-Object -First 1)
    }
    return ($candidates | Where-Object {
        $null -ne $_ -and -not [string]::IsNullOrWhiteSpace($_.Source)
    } | Select-Object -First 1)
}

function Invoke-NativeCommand {
    param(
        [string]$Executable,
        [string[]]$Arguments
    )
    $prevErrorAction = $ErrorActionPreference
    $hasNativePref = $false
    $prevNativePref = $false
    $nativePrefVar = Get-Variable -Name "PSNativeCommandUseErrorActionPreference" -ErrorAction SilentlyContinue
    if ($null -ne $nativePrefVar) {
        $hasNativePref = $true
        $prevNativePref = [bool]$nativePrefVar.Value
    }
    $exitCode = 1
    try {
        $ErrorActionPreference = "Continue"
        if ($hasNativePref) {
            $PSNativeCommandUseErrorActionPreference = $false
        }
        $global:LASTEXITCODE = 0
        & $Executable @Arguments | Out-Host
        if ($null -ne $global:LASTEXITCODE) {
            $exitCode = [int]$global:LASTEXITCODE
        }
    }
    finally {
        $ErrorActionPreference = $prevErrorAction
        if ($hasNativePref) {
            $PSNativeCommandUseErrorActionPreference = $prevNativePref
        }
    }
    return $exitCode
}

function Invoke-NativeCapture {
    param(
        [string]$Executable,
        [string[]]$Arguments
    )
    $prevErrorAction = $ErrorActionPreference
    $hasNativePref = $false
    $prevNativePref = $false
    $nativePrefVar = Get-Variable -Name "PSNativeCommandUseErrorActionPreference" -ErrorAction SilentlyContinue
    if ($null -ne $nativePrefVar) {
        $hasNativePref = $true
        $prevNativePref = [bool]$nativePrefVar.Value
    }
    $stdoutList = New-Object System.Collections.Generic.List[string]
    $stderrList = New-Object System.Collections.Generic.List[string]
    $exitCode = 1
    try {
        $ErrorActionPreference = "Continue"
        if ($hasNativePref) {
            $PSNativeCommandUseErrorActionPreference = $false
        }
        $global:LASTEXITCODE = 0
        $rawOutput = @(& $Executable @Arguments 2>&1)
        if ($null -ne $global:LASTEXITCODE) {
            $exitCode = [int]$global:LASTEXITCODE
        }
        foreach ($record in $rawOutput) {
            if ($record -is [System.Management.Automation.ErrorRecord]) {
                $errText = if ($null -ne $record.Exception) { [string]$record.Exception.Message } else { [string]$record }
                if (-not [string]::IsNullOrWhiteSpace($errText)) {
                    [void]$stderrList.Add($errText)
                }
            } else {
                [void]$stdoutList.Add([string]$record)
            }
        }
    }
    finally {
        $ErrorActionPreference = $prevErrorAction
        if ($hasNativePref) {
            $PSNativeCommandUseErrorActionPreference = $prevNativePref
        }
    }
    return [PSCustomObject]@{
        ExitCode = $exitCode
        StdOut   = $stdoutList.ToArray()
        StdErr   = $stderrList.ToArray()
    }
}

function Resolve-Runner {
    param([string]$RepoRoot)

    $winVenvPy = [System.IO.Path]::Combine($RepoRoot, ".venv", "Scripts", "python.exe")
    if (Test-Path -LiteralPath $winVenvPy -PathType Leaf) {
        return [PSCustomObject]@{
            Kind       = "venv"
            Executable = $winVenvPy
            DisplayExe = [System.IO.Path]::Combine(".venv", "Scripts", "python.exe")
            Label      = "repo .venv Python"
        }
    }

    $posixVenvPy = [System.IO.Path]::Combine($RepoRoot, ".venv", "bin", "python")
    if (Test-Path -LiteralPath $posixVenvPy -PathType Leaf) {
        return [PSCustomObject]@{
            Kind       = "venv"
            Executable = $posixVenvPy
            DisplayExe = [System.IO.Path]::Combine(".venv", "bin", "python")
            Label      = "repo .venv Python"
        }
    }

    $uvCmd = Find-ApplicationCommand -Name "uv"
    if ($null -ne $uvCmd) {
        return [PSCustomObject]@{
            Kind       = "uv"
            Executable = $uvCmd.Source
            DisplayExe = "uv"
            Label      = "uv (PEP 723 / isolated runner)"
        }
    }

    $pyCmd = Find-ApplicationCommand -Name "python" -SkipWindowsAppsStub $true
    if ($null -ne $pyCmd) {
        return [PSCustomObject]@{
            Kind       = "python"
            Executable = $pyCmd.Source
            DisplayExe = "python"
            Label      = "system python"
        }
    }

    $py3Cmd = Find-ApplicationCommand -Name "python3" -SkipWindowsAppsStub $true
    if ($null -ne $py3Cmd) {
        return [PSCustomObject]@{
            Kind       = "python"
            Executable = $py3Cmd.Source
            DisplayExe = "python3"
            Label      = "system python3"
        }
    }

    return [PSCustomObject]@{
        Kind       = "missing"
        Executable = "python"
        DisplayExe = "python"
        Label      = "not found (install uv or Python 3.11+)"
    }
}

function Build-UvPrefix {
    param(
        [string]$DeviceMode,
        [bool]$IncludeWithDeps
    )
    $prefix = New-Object System.Collections.Generic.List[string]
    [void]$prefix.Add("run")
    [void]$prefix.Add("--no-project")
    if ($DeviceMode -eq "cuda" -or $DeviceMode -eq "auto") {
        [void]$prefix.Add("--index")
        [void]$prefix.Add("https://download.pytorch.org/whl/cu124")
        [void]$prefix.Add("--index-strategy")
        [void]$prefix.Add("unsafe-first-match")
    }
    if ($IncludeWithDeps) {
        foreach ($dep in @("mujoco==4.1.0", "gymnasium>=1.0,<2", "stable-baselines3>=2.4,<3", "numpy>=2.0,<3", "torch>=2.3")) {
            [void]$prefix.Add("--with")
            [void]$prefix.Add($dep)
        }
        [void]$prefix.Add("python")
    }
    return $prefix.ToArray()
}

function Build-RunnerArgs {
    param(
        [PSCustomObject]$Runner,
        [string]$DeviceMode,
        [bool]$IsPep723Script,
        [string[]]$PayloadArgs
    )
    $argsList = New-Object System.Collections.Generic.List[string]
    if ($Runner.Kind -eq "uv") {
        $uvPrefix = @(Build-UvPrefix -DeviceMode $DeviceMode -IncludeWithDeps (-not $IsPep723Script))
        foreach ($item in $uvPrefix) {
            [void]$argsList.Add($item)
        }
    }
    foreach ($item in @($PayloadArgs)) {
        [void]$argsList.Add($item)
    }
    return $argsList.ToArray()
}

function Resolve-CallerPath {
    param(
        [string]$UserPath,
        [string]$CallerDir,
        [string]$RepoRoot
    )
    if ([System.IO.Path]::IsPathRooted($UserPath)) {
        return $UserPath
    }
    $normCaller = [System.IO.Path]::GetFullPath($CallerDir).TrimEnd('\', '/')
    $normRepo = [System.IO.Path]::GetFullPath($RepoRoot).TrimEnd('\', '/')
    if ($normCaller.Equals($normRepo, [System.StringComparison]::OrdinalIgnoreCase)) {
        return $UserPath
    }
    return [System.IO.Path]::GetFullPath((Join-Path $CallerDir $UserPath))
}

$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$CallerDir = (Get-Location).Path
$Timestamp = Get-Date -Format "yyyyMMdd_HHmmss"

$TrainScriptRel = [System.IO.Path]::Combine("rl", "train_ppo.py")
$ExportScriptRel = [System.IO.Path]::Combine("rl", "export_policy.py")
$BatchRolloutScriptRel = [System.IO.Path]::Combine("rl", "batch_rollout.py")
$PhysicsXmlRel = [System.IO.Path]::Combine("robots", "anthro-01", "model", "anthro01_physics.xml")

$LearningRateStr = $LearningRate.ToString("G", [System.Globalization.CultureInfo]::InvariantCulture)
$EffectiveImitationWeights = if ([string]::IsNullOrWhiteSpace($ImitationWeights)) { "default" } else { $ImitationWeights.Trim() }

$EffectiveResumeModel = ""
if (-not [string]::IsNullOrWhiteSpace($ResumeModel)) {
    $EffectiveResumeModel = Resolve-CallerPath -UserPath $ResumeModel.Trim() -CallerDir $CallerDir -RepoRoot $RepoRoot
}
$EffectiveResumeVecNorm = ""
if (-not [string]::IsNullOrWhiteSpace($ResumeVecNorm)) {
    if ([string]::IsNullOrWhiteSpace($EffectiveResumeModel)) {
        throw "-ResumeVecNorm requires -ResumeModel."
    }
    $EffectiveResumeVecNorm = Resolve-CallerPath -UserPath $ResumeVecNorm.Trim() -CallerDir $CallerDir -RepoRoot $RepoRoot
}
$EffectiveInitPolicy = ""
if (-not [string]::IsNullOrWhiteSpace($InitPolicy)) {
    if (-not [string]::IsNullOrWhiteSpace($EffectiveResumeModel)) {
        throw "-InitPolicy and -ResumeModel are mutually exclusive."
    }
    $EffectiveInitPolicy = Resolve-CallerPath -UserPath $InitPolicy.Trim() -CallerDir $CallerDir -RepoRoot $RepoRoot
}
$InitLogStdStr = $InitLogStd.ToString("G", [System.Globalization.CultureInfo]::InvariantCulture)

if ([string]::IsNullOrWhiteSpace($Quality)) {
    if ($TotalTimesteps -ge 500000) {
        $EffectiveQuality = "trained_rtx3080"
    } else {
        $EffectiveQuality = "smoke_short_run"
    }
    $QualitySource = "auto"
} else {
    $EffectiveQuality = $Quality.Trim()
    $QualitySource = "override"
}

if ([string]::IsNullOrWhiteSpace($RunDir)) {
    $EffectiveRunDir = [System.IO.Path]::Combine("rl", "runs", "rtx3080_${Task}_${Timestamp}")
} else {
    $EffectiveRunDir = Resolve-CallerPath -UserPath $RunDir.Trim() -CallerDir $CallerDir -RepoRoot $RepoRoot
}

if ([string]::IsNullOrWhiteSpace($ExportOut)) {
    if ($TotalTimesteps -ge 500000) {
        $EffectiveExportOut = [System.IO.Path]::Combine("robots", "anthro-01", "policies", "trained_${Task}.json")
        $ExportOutSource = "auto-tracked"
    } else {
        $EffectiveExportOut = Join-Path $EffectiveRunDir "smoke_${Task}.json"
        $ExportOutSource = "auto-short-run"
    }
} else {
    $EffectiveExportOut = Resolve-CallerPath -UserPath $ExportOut.Trim() -CallerDir $CallerDir -RepoRoot $RepoRoot
    $ExportOutSource = "explicit"
}

$CheckpointDir = Join-Path $EffectiveRunDir "checkpoints"
$SaveModelPath = Join-Path $EffectiveRunDir "final.zip"
$VecNormPath = Join-Path $EffectiveRunDir "final.vecnorm.pkl"

$ExportParent = Split-Path -Path $EffectiveExportOut -Parent
$ExportStem = [System.IO.Path]::GetFileNameWithoutExtension($EffectiveExportOut)
if ([string]::IsNullOrWhiteSpace($ExportParent)) {
    $ParityFixtureOut = "${ExportStem}_parity_fixture.json"
} else {
    $ParityFixtureOut = Join-Path $ExportParent "${ExportStem}_parity_fixture.json"
}

$UseExplicitNSteps = $false
$EffectiveNSteps = 0
$EffectiveNStepsDisplay = "auto (rl/train_ppo.py)"
if ($NSteps -gt 0) {
    $UseExplicitNSteps = $true
    $EffectiveNSteps = $NSteps
    $EffectiveNStepsDisplay = "$NSteps (explicit)"
} elseif ($TotalTimesteps -ge 100000 -and $TotalTimesteps -ge (1024 * $NEnvs)) {
    $UseExplicitNSteps = $true
    $EffectiveNSteps = 1024
    $EffectiveNStepsDisplay = "1024 (RTX 3080 workstation auto)"
}

$Runner = Resolve-Runner -RepoRoot $RepoRoot

# Exact single-line Python probes (no double quotes or newlines for PS 5.1 safety).
$PreflightCode = "import importlib.util, sys; mods = ('mujoco', 'gymnasium', 'stable_baselines3', 'numpy', 'torch'); missing = [m for m in mods if importlib.util.find_spec(m) is None]; print('STATUS=MISSING_DEPS\nMISSING=' + ','.join(missing)) if missing else None; sys.exit(0) if missing else None; import mujoco, gymnasium, stable_baselines3, numpy, torch; dev = sys.argv[1]; cuda_ok = bool(torch.cuda.is_available()); print('MUJOCO=' + str(getattr(mujoco, '__version__', 'unknown'))); print('TORCH=' + str(getattr(torch, '__version__', 'unknown'))); print('TORCH_CUDA=' + str(getattr(torch.version, 'cuda', None))); print('CUDA_AVAILABLE=' + ('1' if cuda_ok else '0')); (print('GPU_NAME=' + str(torch.cuda.get_device_name(0))), print('GPU_VRAM_GIB=' + '{:.2f}'.format(torch.cuda.get_device_properties(0).total_memory / float(1024 ** 3)))) if cuda_ok else None; print('STATUS=' + ('NO_CUDA' if (dev == 'cuda' and not cuda_ok) else 'OK'))"

$ParityCode = "import json, pathlib, sys; import numpy as np; sys.path.insert(0, str(pathlib.Path.cwd())); from rl.export_policy import ACTION_DIM, OBS_DIM, POLICY_SCHEMA, compute_file_sha256, infer_policy_numpy, infer_policy_stdlib, validate_policy_dict; p_path, f_path, x_path = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2]), pathlib.Path(sys.argv[3]); p_txt = p_path.read_text(encoding='utf-8'); assert p_txt.isascii(), 'Policy JSON must be pure ASCII'; policy = json.loads(p_txt); validate_policy_dict(policy); assert policy['schema'] == POLICY_SCHEMA and int(policy['obs_dim']) == OBS_DIM and int(policy['action_dim']) == ACTION_DIM; assert policy['physics_xml_sha256'] == compute_file_sha256(x_path), 'physics_xml_sha256 mismatch'; f_txt = f_path.read_text(encoding='utf-8'); assert f_txt.isascii(), 'Parity fixture JSON must be pure ASCII'; cases = json.loads(f_txt)['cases']; assert len(cases) >= 3; errs = [(float(np.max(np.abs(s - n))), float(np.max(np.abs(n - e)))) for c in cases for s in [np.asarray(infer_policy_stdlib(policy, c['obs']), dtype=np.float64)] for n in [infer_policy_numpy(policy, c['obs']).astype(np.float64)] for e in [np.asarray(c['expected_action'], dtype=np.float64)] if np.all(np.isfinite(s)) and np.all(np.isfinite(n)) and np.all((s >= 0.0) & (s <= 1.0)) and np.all((n >= 0.0) & (n <= 1.0))]; assert len(errs) == len(cases), 'Non-finite or out-of-range action'; max_sn = max(a for a, _ in errs); max_fx = max(b for _, b in errs); assert max_sn < 1e-5 and max_fx < 1e-5, f'Parity error too large: sn={max_sn:.3e}, fx={max_fx:.3e}'; print('PARITY_OK schema=' + str(policy['schema']) + ' dims=' + str(policy['obs_dim']) + '->' + str(policy['action_dim']) + ' quality=' + str(policy['quality']) + ' steps=' + str(policy['training_steps']) + ' max_sn=' + '{:.3e}'.format(max_sn) + ' max_fx=' + '{:.3e}'.format(max_fx))"

# Build exact CLI arguments matching rl/train_ppo.py.
$TrainPayload = New-Object System.Collections.Generic.List[string]
[void]$TrainPayload.Add($TrainScriptRel)
[void]$TrainPayload.Add("--task")
[void]$TrainPayload.Add($Task)
[void]$TrainPayload.Add("--timesteps")
[void]$TrainPayload.Add($TotalTimesteps.ToString())
[void]$TrainPayload.Add("--n-envs")
[void]$TrainPayload.Add($NEnvs.ToString())
[void]$TrainPayload.Add("--device")
[void]$TrainPayload.Add($Device)
[void]$TrainPayload.Add("--seed")
[void]$TrainPayload.Add($Seed.ToString())
if ([string]::IsNullOrWhiteSpace($EffectiveInitPolicy) -or $PSBoundParameters.ContainsKey("NetArch")) {
    [void]$TrainPayload.Add("--net-arch")
    [void]$TrainPayload.Add($NetArch)
}
if ($UseExplicitNSteps) {
    [void]$TrainPayload.Add("--n-steps")
    [void]$TrainPayload.Add($EffectiveNSteps.ToString())
}
[void]$TrainPayload.Add("--batch-size")
[void]$TrainPayload.Add($BatchSize.ToString())
[void]$TrainPayload.Add("--learning-rate")
[void]$TrainPayload.Add($LearningRateStr)
[void]$TrainPayload.Add("--frame-skip")
[void]$TrainPayload.Add($FrameSkip.ToString())
[void]$TrainPayload.Add("--max-episode-steps")
[void]$TrainPayload.Add($MaxEpisodeSteps.ToString())
[void]$TrainPayload.Add("--imitation-weights")
[void]$TrainPayload.Add($EffectiveImitationWeights)
[void]$TrainPayload.Add("--checkpoint-dir")
[void]$TrainPayload.Add($CheckpointDir)
[void]$TrainPayload.Add("--checkpoint-freq")
[void]$TrainPayload.Add($CheckpointFreq.ToString())
[void]$TrainPayload.Add("--save-model")
[void]$TrainPayload.Add($SaveModelPath)
[void]$TrainPayload.Add("--physics-xml")
[void]$TrainPayload.Add($PhysicsXmlRel)
if ($PelvisWeldStand.IsPresent) {
    [void]$TrainPayload.Add("--pelvis-weld-stand")
}
if (-not [string]::IsNullOrWhiteSpace($EffectiveResumeModel)) {
    [void]$TrainPayload.Add("--resume-model")
    [void]$TrainPayload.Add($EffectiveResumeModel)
}
if (-not [string]::IsNullOrWhiteSpace($EffectiveResumeVecNorm)) {
    [void]$TrainPayload.Add("--resume-vecnorm")
    [void]$TrainPayload.Add($EffectiveResumeVecNorm)
}
if (-not [string]::IsNullOrWhiteSpace($EffectiveInitPolicy)) {
    [void]$TrainPayload.Add("--init-from-policy")
    [void]$TrainPayload.Add($EffectiveInitPolicy)
    [void]$TrainPayload.Add("--init-log-std")
    [void]$TrainPayload.Add($InitLogStdStr)
}

# Build exact CLI arguments matching rl/export_policy.py.
$ExportPayload = New-Object System.Collections.Generic.List[string]
[void]$ExportPayload.Add($ExportScriptRel)
[void]$ExportPayload.Add("--sb3-model")
[void]$ExportPayload.Add($SaveModelPath)
[void]$ExportPayload.Add("--vecnorm")
[void]$ExportPayload.Add($VecNormPath)
[void]$ExportPayload.Add("--policy-json")
[void]$ExportPayload.Add($EffectiveExportOut)
if (-not $SkipParityCheck.IsPresent) {
    [void]$ExportPayload.Add("--export-parity-fixture")
    [void]$ExportPayload.Add($ParityFixtureOut)
}
[void]$ExportPayload.Add("--task")
[void]$ExportPayload.Add($Task)
[void]$ExportPayload.Add("--quality-label")
[void]$ExportPayload.Add($EffectiveQuality)
[void]$ExportPayload.Add("--seed")
[void]$ExportPayload.Add($Seed.ToString())
[void]$ExportPayload.Add("--physics-xml")
[void]$ExportPayload.Add($PhysicsXmlRel)

# Build exact CLI arguments matching rl/batch_rollout.py (optional post-export eval).
$EvalPayload = New-Object System.Collections.Generic.List[string]
[void]$EvalPayload.Add($BatchRolloutScriptRel)
[void]$EvalPayload.Add("--policy")
[void]$EvalPayload.Add($EffectiveExportOut)
[void]$EvalPayload.Add("--task")
[void]$EvalPayload.Add($Task)
[void]$EvalPayload.Add("--n-envs")
[void]$EvalPayload.Add($EvalEnvs.ToString())
[void]$EvalPayload.Add("--steps")
[void]$EvalPayload.Add($EvalSteps.ToString())
[void]$EvalPayload.Add("--frame-skip")
[void]$EvalPayload.Add($FrameSkip.ToString())
[void]$EvalPayload.Add("--seed")
[void]$EvalPayload.Add($Seed.ToString())
[void]$EvalPayload.Add("--physics-xml")
[void]$EvalPayload.Add($PhysicsXmlRel)
if ($PelvisWeldStand.IsPresent) {
    [void]$EvalPayload.Add("--pelvis-weld-stand")
}
if ($EvalTerminateOnCollapse.IsPresent) {
    [void]$EvalPayload.Add("--terminate-on-collapse")
}

$PreflightPayload = @("-c", $PreflightCode, $Device)
$ParityPayload = @("-c", $ParityCode, $EffectiveExportOut, $ParityFixtureOut, $PhysicsXmlRel)

$PreflightRunnerArgs = @(Build-RunnerArgs -Runner $Runner -DeviceMode $Device -IsPep723Script $false -PayloadArgs $PreflightPayload)
$TrainRunnerArgs = @(Build-RunnerArgs -Runner $Runner -DeviceMode $Device -IsPep723Script $true -PayloadArgs $TrainPayload.ToArray())
$ExportRunnerArgs = @(Build-RunnerArgs -Runner $Runner -DeviceMode $Device -IsPep723Script $false -PayloadArgs $ExportPayload.ToArray())
$ParityRunnerArgs = @(Build-RunnerArgs -Runner $Runner -DeviceMode $Device -IsPep723Script $false -PayloadArgs $ParityPayload)
$EvalRunnerArgs = @(Build-RunnerArgs -Runner $Runner -DeviceMode "cpu" -IsPep723Script $true -PayloadArgs $EvalPayload.ToArray())
$TotalStepCount = if ($RunBatchEval.IsPresent) { 4 } else { 3 }

Push-Location -LiteralPath $RepoRoot
try {
    Write-Host "========================================================================"
    Write-Host "Anthro-01 RL Training Launcher (RTX 3080 Laptop 16 GB / 8-core Profile)"
    Write-Host "Safety boundary: simulation_only: true (physical_operation_authorized: false,"
    Write-Host "                 manufacturing_release: false - never authorizes physical robot control)"
    Write-Host "========================================================================"
    Write-Host ("  Task            : {0}" -f $Task)
    Write-Host ("  TotalTimesteps  : {0}" -f $TotalTimesteps)
    Write-Host ("  NEnvs           : {0}" -f $NEnvs)
    Write-Host ("  Seed            : {0}" -f $Seed)
    Write-Host ("  Device          : {0}" -f $Device)
    Write-Host ("  NetArch         : {0}" -f $NetArch)
    Write-Host ("  NSteps          : {0}" -f $EffectiveNStepsDisplay)
    Write-Host ("  BatchSize       : {0}" -f $BatchSize)
    Write-Host ("  LearningRate    : {0}" -f $LearningRateStr)
    Write-Host ("  FrameSkip       : {0}" -f $FrameSkip)
    Write-Host ("  MaxEpisodeSteps : {0}" -f $MaxEpisodeSteps)
    Write-Host ("  ImitationWeights: {0}" -f $EffectiveImitationWeights)
    Write-Host ("  CheckpointFreq  : {0}" -f $CheckpointFreq)
    Write-Host ("  PelvisWeldStand : {0}" -f $PelvisWeldStand.IsPresent)
    if (-not [string]::IsNullOrWhiteSpace($EffectiveResumeModel)) {
        Write-Host ("  ResumeModel     : {0}" -f $EffectiveResumeModel)
    }
    if (-not [string]::IsNullOrWhiteSpace($EffectiveResumeVecNorm)) {
        Write-Host ("  ResumeVecNorm   : {0}" -f $EffectiveResumeVecNorm)
    }
    if (-not [string]::IsNullOrWhiteSpace($EffectiveInitPolicy)) {
        Write-Host ("  InitPolicy      : {0} (InitLogStd={1})" -f $EffectiveInitPolicy, $InitLogStdStr)
    }
    Write-Host ("  RunBatchEval    : {0}" -f $RunBatchEval.IsPresent)
    Write-Host ("  Quality         : {0} ({1})" -f $EffectiveQuality, $QualitySource)
    Write-Host ("  RunDir          : {0}" -f $EffectiveRunDir)
    Write-Host ("  SaveModel       : {0}" -f $SaveModelPath)
    Write-Host ("  VecNorm         : {0}" -f $VecNormPath)
    Write-Host ("  ExportOut       : {0}" -f $EffectiveExportOut)
    if ($SkipParityCheck.IsPresent) {
        Write-Host "  ParityFixture   : skipped (-SkipParityCheck)"
    } else {
        Write-Host ("  ParityFixture   : {0}" -f $ParityFixtureOut)
    }
    Write-Host ("  Runner          : {0} ({1})" -f $Runner.Label, $Runner.DisplayExe)
    Write-Host ""

    if ($QualitySource -eq "auto" -and $EffectiveQuality -eq "smoke_short_run") {
        Write-Host ("[INFO] TotalTimesteps ({0}) < 500000 -> auto-labeling quality as ""smoke_short_run"" (pass -Quality to override)." -f $TotalTimesteps)
    }
    if ($ExportOutSource -eq "auto-short-run") {
        Write-Host ("[INFO] TotalTimesteps ({0}) < 500000 -> routing default -ExportOut into RunDir ({1}) so tracked policies are not overwritten." -f $TotalTimesteps, $EffectiveExportOut)
    }

    # Verify required repository files exist on disk (also checked during -DryRun).
    $requiredRepoFiles = @($TrainScriptRel, $ExportScriptRel, $PhysicsXmlRel)
    if ($RunBatchEval.IsPresent) {
        $requiredRepoFiles = @($TrainScriptRel, $ExportScriptRel, $BatchRolloutScriptRel, $PhysicsXmlRel)
    }
    foreach ($reqFile in $requiredRepoFiles) {
        if (-not (Test-Path -LiteralPath $reqFile -PathType Leaf)) {
            throw ("Required repository file not found: {0}" -f $reqFile)
        }
    }

    if ($DryRun.IsPresent) {
        Write-Host "[DRY RUN] Preflight dependency and CUDA check (not executed in -DryRun):"
        Write-Host ("  {0}" -f (Format-CommandLine -Executable $Runner.DisplayExe -Arguments $PreflightRunnerArgs))
        Write-Host ""
        Write-Host ("[DRY RUN] Step 1/{0} - PPO training (rl/train_ppo.py):" -f $TotalStepCount)
        Write-Host ("  {0}" -f (Format-CommandLine -Executable $Runner.DisplayExe -Arguments $TrainRunnerArgs))
        Write-Host ""
        Write-Host ("[DRY RUN] Step 2/{0} - Policy JSON export + PyTorch-vs-NumPy check (rl/export_policy.py):" -f $TotalStepCount)
        Write-Host ("  {0}" -f (Format-CommandLine -Executable $Runner.DisplayExe -Arguments $ExportRunnerArgs))
        Write-Host ""
        if ($SkipParityCheck.IsPresent) {
            Write-Host ("[DRY RUN] Step 3/{0} - Post-export stdlib/JS vs NumPy parity check: SKIPPED (-SkipParityCheck)." -f $TotalStepCount)
        } else {
            Write-Host ("[DRY RUN] Step 3/{0} - Post-export schema (1515 -> 416) & stdlib/JS vs NumPy parity check:" -f $TotalStepCount)
            Write-Host ("  {0}" -f (Format-CommandLine -Executable $Runner.DisplayExe -Arguments $ParityRunnerArgs))
        }
        if ($RunBatchEval.IsPresent) {
            Write-Host ""
            Write-Host ("[DRY RUN] Step 4/{0} - Post-export closed-loop CPU batch evaluation (rl/batch_rollout.py):" -f $TotalStepCount)
            Write-Host ("  {0}" -f (Format-CommandLine -Executable $Runner.DisplayExe -Arguments $EvalRunnerArgs))
        }
        Write-Host ""
        Write-Host "[DRY RUN] Complete. No files were created and training was not launched."
        exit 0
    }

    if (-not [string]::IsNullOrWhiteSpace($EffectiveResumeModel)) {
        if (-not (Test-Path -LiteralPath $EffectiveResumeModel -PathType Leaf)) {
            throw ("Resume model checkpoint not found: {0}" -f $EffectiveResumeModel)
        }
    }
    if (-not [string]::IsNullOrWhiteSpace($EffectiveResumeVecNorm)) {
        if (-not (Test-Path -LiteralPath $EffectiveResumeVecNorm -PathType Leaf)) {
            throw ("Resume VecNormalize file not found: {0}" -f $EffectiveResumeVecNorm)
        }
    }
    if (-not [string]::IsNullOrWhiteSpace($EffectiveInitPolicy)) {
        if (-not (Test-Path -LiteralPath $EffectiveInitPolicy -PathType Leaf)) {
            throw ("Warm-start policy JSON file not found: {0}" -f $EffectiveInitPolicy)
        }
    }

    if ($Runner.Kind -eq "missing") {
        Write-Host "[ERROR] Could not locate .venv\Scripts\python.exe, uv, or python on PATH."
        Write-InstallHints
        exit 1
    }

    # Preflight: verify required Python packages and probe CUDA GPU when requested.
    Write-Host ("[PREFLIGHT] Checking Python dependencies and compute device via {0}..." -f $Runner.Label)
    $probeResult = Invoke-NativeCapture -Executable $Runner.Executable -Arguments $PreflightRunnerArgs
    if ($probeResult.ExitCode -ne 0) {
        Write-Host ("[ERROR] Preflight Python check failed with exit code {0}." -f $probeResult.ExitCode)
        foreach ($errLine in @($probeResult.StdErr)) {
            Write-Host ("[PREFLIGHT STDERR] {0}" -f $errLine)
        }
        Write-InstallHints
        exit 1
    }

    $probeMap = @{}
    foreach ($line in @($probeResult.StdOut)) {
        $text = [string]$line
        $eqIdx = $text.IndexOf("=")
        if ($eqIdx -gt 0) {
            $k = $text.Substring(0, $eqIdx).Trim()
            $v = $text.Substring($eqIdx + 1).Trim()
            $probeMap[$k] = $v
        }
    }

    $probeStatus = ""
    if ($probeMap.ContainsKey("STATUS")) {
        $probeStatus = $probeMap["STATUS"]
    }

    if ($probeStatus -eq "MISSING_DEPS") {
        $missingList = if ($probeMap.ContainsKey("MISSING")) { $probeMap["MISSING"] } else { "unknown" }
        Write-Host ("[ERROR] Missing required Python packages: {0}" -f $missingList)
        Write-InstallHints
        exit 1
    }

    $mujocoVer = if ($probeMap.ContainsKey("MUJOCO")) { $probeMap["MUJOCO"] } else { "unknown" }
    $torchVer = if ($probeMap.ContainsKey("TORCH")) { $probeMap["TORCH"] } else { "unknown" }
    $torchCuda = if ($probeMap.ContainsKey("TORCH_CUDA")) { $probeMap["TORCH_CUDA"] } else { "None" }
    $cudaAvail = if ($probeMap.ContainsKey("CUDA_AVAILABLE")) { $probeMap["CUDA_AVAILABLE"] } else { "0" }

    Write-Host ("[PREFLIGHT] MuJoCo: {0} | PyTorch: {1} (CUDA build: {2})" -f $mujocoVer, $torchVer, $torchCuda)
    if ($mujocoVer -ne "4.1.0") {
        Write-Host ("[WARN] Expected mujoco==4.1.0 to match anthro01_physics.xml build target (detected {0})." -f $mujocoVer)
    }

    if ($cudaAvail -eq "1") {
        $gpuName = if ($probeMap.ContainsKey("GPU_NAME")) { $probeMap["GPU_NAME"] } else { "CUDA GPU" }
        $gpuVram = if ($probeMap.ContainsKey("GPU_VRAM_GIB")) { $probeMap["GPU_VRAM_GIB"] } else { "unknown" }
        Write-Host ("[PREFLIGHT] CUDA GPU detected: {0} ({1} GiB VRAM)" -f $gpuName, $gpuVram)
        if ($Device -eq "cpu") {
            Write-Host "[PREFLIGHT] Running on CPU (-Device cpu)."
        }
    } elseif ($probeStatus -eq "NO_CUDA") {
        Write-Host ("[WARN] -Device cuda was requested, but torch.cuda.is_available() returned False.")
        Write-Host ("[WARN] Detected PyTorch {0} (torch.version.cuda={1})." -f $torchVer, $torchCuda)
        Write-InstallHints
        Write-Host "[HINT] If you want to test on CPU without CUDA right now, re-run with:"
        Write-Host "  .\rl\train_rtx3080.ps1 -Task stand_balance -TotalTimesteps 2000 -NEnvs 1 -Device cpu -ExportOut rl/runs/smoke_local.json"
        exit 1
    } elseif ($Device -eq "auto") {
        Write-Host "[WARN] CUDA GPU not detected; continuing on CPU via -Device auto."
    } else {
        Write-Host "[PREFLIGHT] Running on CPU (-Device cpu)."
    }

    if ($probeStatus -ne "OK") {
        Write-Host ("[ERROR] Unexpected preflight status: {0}" -f $probeStatus)
        foreach ($errLine in @($probeResult.StdErr)) {
            Write-Host ("[PREFLIGHT STDERR] {0}" -f $errLine)
        }
        Write-InstallHints
        exit 1
    }

    $stopwatch = [System.Diagnostics.Stopwatch]::StartNew()

    # Step 1: Run PPO training via rl/train_ppo.py.
    Write-Host ""
    Write-Host ("[STEP 1/{0}] Starting PPO training (rl/train_ppo.py)..." -f $TotalStepCount)
    Write-Host ("  {0}" -f (Format-CommandLine -Executable $Runner.DisplayExe -Arguments $TrainRunnerArgs))
    $trainExit = Invoke-NativeCommand -Executable $Runner.Executable -Arguments $TrainRunnerArgs
    if ($trainExit -ne 0) {
        throw ("PPO training failed with exit code {0}." -f $trainExit)
    }

    if (-not (Test-Path -LiteralPath $SaveModelPath -PathType Leaf)) {
        throw ("Expected trained SB3 model not found after training: {0}" -f $SaveModelPath)
    }
    if (-not (Test-Path -LiteralPath $VecNormPath -PathType Leaf)) {
        throw ("Expected VecNormalize stats not found after training: {0}" -f $VecNormPath)
    }

    # Step 2: Export policy JSON (+ optional parity fixture) via rl/export_policy.py.
    Write-Host ""
    Write-Host ("[STEP 2/{0}] Exporting humanoid-robotics/anthro-policy/1 JSON via rl/export_policy.py..." -f $TotalStepCount)
    Write-Host ("  {0}" -f (Format-CommandLine -Executable $Runner.DisplayExe -Arguments $ExportRunnerArgs))
    $exportExit = Invoke-NativeCommand -Executable $Runner.Executable -Arguments $ExportRunnerArgs
    if ($exportExit -ne 0) {
        throw ("Policy export failed with exit code {0}." -f $exportExit)
    }

    if (-not (Test-Path -LiteralPath $EffectiveExportOut -PathType Leaf)) {
        throw ("Expected exported policy JSON not found: {0}" -f $EffectiveExportOut)
    }

    # Step 3: Verify schema, 1515 -> 416 dimensions, finite tensors, and parity.
    Write-Host ""
    if ($SkipParityCheck.IsPresent) {
        Write-Host ("[STEP 3/{0}] Skipping post-export stdlib/JS vs NumPy parity check (-SkipParityCheck)." -f $TotalStepCount)
    } else {
        Write-Host ("[STEP 3/{0}] Verifying schema (humanoid-robotics/anthro-policy/1), 1515 -> 416 dims, finite tensors, and stdlib/JS vs NumPy parity..." -f $TotalStepCount)
        $parityExit = Invoke-NativeCommand -Executable $Runner.Executable -Arguments $ParityRunnerArgs
        if ($parityExit -ne 0) {
            throw ("Export parity verification failed with exit code {0}." -f $parityExit)
        }
    }

    # Optional Step 4: Closed-loop CPU batch evaluation via rl/batch_rollout.py.
    if ($RunBatchEval.IsPresent) {
        Write-Host ""
        Write-Host ("[STEP 4/{0}] Running post-export closed-loop CPU batch evaluation (rl/batch_rollout.py)..." -f $TotalStepCount)
        Write-Host ("  {0}" -f (Format-CommandLine -Executable $Runner.DisplayExe -Arguments $EvalRunnerArgs))
        $evalExit = Invoke-NativeCommand -Executable $Runner.Executable -Arguments $EvalRunnerArgs
        if ($evalExit -ne 0) {
            throw ("Post-export batch evaluation failed with exit code {0}." -f $evalExit)
        }
    }

    $stopwatch.Stop()
    $elapsedHours = [int][Math]::Floor($stopwatch.Elapsed.TotalHours)
    $elapsedText = ("{0:00}:{1:00}:{2:00}" -f $elapsedHours, $stopwatch.Elapsed.Minutes, $stopwatch.Elapsed.Seconds)
    $policyFileInfo = Get-Item -LiteralPath $EffectiveExportOut
    $policyKiB = [Math]::Round($policyFileInfo.Length / 1024.0, 1)

    Write-Host ""
    Write-Host "========================================================================"
    Write-Host ("Training and export complete in {0}" -f $elapsedText)
    Write-Host "========================================================================"
    Write-Host ("  Policy JSON    : {0} ({1} bytes / {2} KiB)" -f $EffectiveExportOut, $policyFileInfo.Length, $policyKiB)
    Write-Host ("  Quality label  : {0}" -f $EffectiveQuality)
    if (-not $SkipParityCheck.IsPresent) {
        Write-Host ("  Parity fixture : {0}" -f $ParityFixtureOut)
    }
    Write-Host ("  SB3 checkpoint : {0}" -f $SaveModelPath)
    Write-Host ("  VecNormalize   : {0}" -f $VecNormPath)
    Write-Host ""
    Write-Host "Next steps - load into Living Settlement Sim Motor Lab:"
    Write-Host "  1. Open Living Settlement Sim -> Motor Lab."
    Write-Host '  2. Click "Load Policy JSON..." and pick:'
    Write-Host ("       {0}" -f $EffectiveExportOut)
    Write-Host "     (Validated locally in your browser: schema humanoid-robotics/anthro-policy/1,"
    Write-Host "      1515 -> 416 dims, physics_xml_sha256, finite weights - zero cloud upload.)"
    Write-Host "  3. Or copy the exported JSON (and optional parity fixture) into your"
    Write-Host "     Local Settlement Hub policy directory, or sync into sibling"
    Write-Host "     living-settlement-sim via its tools/sync_humanoid_model.py helper."
    Write-Host ""
    Write-Host "Reminder: simulation_only: true (physical_operation_authorized: false,"
    Write-Host "          manufacturing_release: false) - never authorizes physical robot control."
    exit 0
}
finally {
    Pop-Location
}
