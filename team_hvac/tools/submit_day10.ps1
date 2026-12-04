param(
    [Parameter(Mandatory)]
    [ValidatePattern('^[0-9A-Fa-f]{64}$')]
    [string] $ApprovedNotebookSha256
)

# Publish only the completed notebook whose hash was approved after G4.
$ErrorActionPreference = 'Stop'
$day10 = 'team_hvac/results/day10'
$py = './.venv/Scripts/python.exe'
$competition = 'neurips-2026-smart-buildings'
$notebook = 'truonghoangeee/day-10-smart-buildings'
$msg = 'Day 10 Submission 3 - Val-Full selection'
$planPath = Join-Path $day10 'submission_plan.json'
$submitLog = Join-Path $day10 'kaggle_submission.log'
if (!(Test-Path -LiteralPath $planPath)) { throw 'The Day 10 submission plan is not ready.' }
$plan = Get-Content -LiteralPath $planPath -Raw | ConvertFrom-Json
if ($plan.status -eq 'reuse_identical_pid_submission') {
    Write-Output "G4 kept PID_best. Reusing Submission #2 ($($plan.submission_ref))."
    exit 0
}
if ($plan.status -ne 'ready') { throw "Unexpected submission plan: $($plan.status)" }
if (!(Test-Path -LiteralPath (Join-Path $day10 'g4_lock.json'))) { throw 'Missing G4 lock.' }
$notebookPath = Join-Path (Join-Path $day10 'kaggle_upload') $plan.notebook
if ((Get-FileHash -LiteralPath $notebookPath -Algorithm SHA256).Hash -ne $ApprovedNotebookSha256) {
    throw 'The notebook does not match the approved SHA-256.'
}

$existing = & $py -m kaggle.cli competitions submissions $competition --csv --page-size 30
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
if ($existing -match [regex]::Escape($msg)) {
    throw 'A Day 10 submission already exists. Read its status before retrying.'
}
$pushLog = Join-Path $day10 'kaggle_push.log'
$push = & $py -u -m kaggle.cli kernels push -p (Join-Path $day10 'kaggle_upload') 2>&1 |
    Tee-Object -FilePath $pushLog
$push | Write-Output
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
$versionMatch = [regex]::Match(($push -join ' '), 'Kernel version (\d+) successfully pushed')
if (!$versionMatch.Success) { throw 'Kaggle did not report a notebook version.' }
$version = $versionMatch.Groups[1].Value
$deadline = [DateTimeOffset]::Now.AddHours(12)
while ([DateTimeOffset]::Now -lt $deadline) {
    $status = & $py -m kaggle.cli kernels status "$notebook/$version"
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    if ($status -match 'KernelWorkerStatus\.(ERROR|CANCEL|CANCELLED)') {
        & $py -m kaggle.cli kernels output "$notebook/$version" -p (Join-Path $day10 'kaggle_run') --file-pattern '\.log$'
        throw $status
    }
    if ($status -match 'KernelWorkerStatus\.COMPLETE') {
        Write-Output $status
        & $py -u -m kaggle.cli competitions submit $competition -k $notebook -v $version -f submission.parquet `
            -m $msg --wait 0 --poll-interval 45 2>&1 | Tee-Object -FilePath $submitLog
        $submitExit = $LASTEXITCODE
        $submissions = & $py -m kaggle.cli competitions submissions $competition --csv --page-size 30
        if ($LASTEXITCODE -eq 0) {
            $submissions | ConvertFrom-Csv | Where-Object { $_.description -eq $msg } |
                Select-Object -First 1 | ConvertTo-Json | Set-Content (Join-Path $day10 'kaggle_result.json') -Encoding utf8
        }
        exit $submitExit
    }
    Start-Sleep -Seconds 30
}
throw 'Kaggle notebook did not finish before its 12-hour run window.'
