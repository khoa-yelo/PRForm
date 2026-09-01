[CmdletBinding()]
param(
    [string]$Profile = "prform-production",
    [string]$Region = "us-east-1",
    [string]$ExpectedAccountId = "034866041769",
    [string]$ApiBaseUrl = "https://prform.bio",
    [string]$BucketName = "prform-frontend-2026",
    [string]$DistributionId = "E3Q8Z3BL9LRYBO",
    [switch]$SkipLogin,
    [switch]$SkipInstall,
    [switch]$DryRun
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

function Invoke-ExternalCommand {
    param(
        [Parameter(Mandatory)]
        [string]$FilePath,
        [Parameter(Mandatory)]
        [string[]]$Arguments
    )

    & $FilePath @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "Command failed ($LASTEXITCODE): $FilePath $($Arguments -join ' ')"
    }
}

function Get-AwsJson {
    param(
        [Parameter(Mandatory)]
        [string[]]$Arguments
    )

    $json = & aws @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "AWS command failed ($LASTEXITCODE): aws $($Arguments -join ' ')"
    }
    return ($json | Out-String | ConvertFrom-Json)
}

foreach ($command in @("aws", "npm")) {
    if ($null -eq (Get-Command $command -ErrorAction SilentlyContinue)) {
        throw "Required command '$command' was not found on PATH."
    }
}

$projectRoot = Split-Path -Parent $PSScriptRoot
$frontendDir = Join-Path $projectRoot "frontend"
$packageJson = Join-Path $frontendDir "package.json"
if (-not (Test-Path -LiteralPath $packageJson)) {
    throw "Frontend package.json was not found at '$packageJson'."
}

$awsBaseArguments = @("--profile", $Profile, "--region", $Region)
if (-not $SkipLogin) {
    Write-Host "Opening AWS browser login for profile '$Profile' in $Region..."
    Invoke-ExternalCommand -FilePath "aws" -Arguments ($awsBaseArguments + @("login"))
}

$identity = Get-AwsJson -Arguments ($awsBaseArguments + @("sts", "get-caller-identity", "--output", "json"))
if ($identity.Account -ne $ExpectedAccountId) {
    throw "Refusing deployment: profile '$Profile' authenticated to AWS account $($identity.Account), expected $ExpectedAccountId."
}
Write-Host "Authenticated to AWS account $($identity.Account) as $($identity.Arn)."
if ($identity.Arn -eq "arn:aws:iam::$ExpectedAccountId:root") {
    Write-Warning "This session uses root credentials. The deployment will work, but use an IAM user or role for routine frontend deployments."
}

Invoke-ExternalCommand -FilePath "aws" -Arguments ($awsBaseArguments + @("s3api", "head-bucket", "--bucket", $BucketName))
$distribution = Get-AwsJson -Arguments ($awsBaseArguments + @("cloudfront", "get-distribution-config", "--id", $DistributionId, "--output", "json"))
$aliases = @($distribution.DistributionConfig.Aliases.Items)
$expectedOrigin = "$BucketName.s3.$Region.amazonaws.com"
$origins = @($distribution.DistributionConfig.Origins.Items | ForEach-Object { $_.DomainName })
if ($aliases -notcontains "prform.bio") {
    throw "Refusing deployment: CloudFront distribution $DistributionId does not contain the prform.bio alias."
}
if ($origins -notcontains $expectedOrigin) {
    throw "Refusing deployment: CloudFront distribution $DistributionId does not use expected S3 origin $expectedOrigin."
}

$envFile = Join-Path $frontendDir ".env.production"
$envText = "NEXT_PUBLIC_API_BASE_URL=$ApiBaseUrl`n"
[System.IO.File]::WriteAllText($envFile, $envText, [System.Text.UTF8Encoding]::new($false))
Write-Host "Wrote $envFile with API base URL $ApiBaseUrl."

Push-Location -LiteralPath $frontendDir
try {
    if (-not $SkipInstall) {
        Invoke-ExternalCommand -FilePath "npm" -Arguments @("ci")
    }
    Invoke-ExternalCommand -FilePath "npm" -Arguments @("run", "build:static")

    if (-not (Test-Path -LiteralPath (Join-Path $frontendDir "out\index.html"))) {
        throw "Static frontend build did not create out\index.html."
    }

    $syncArguments = $awsBaseArguments + @("s3", "sync", "out", "s3://$BucketName", "--delete")
    if ($DryRun) {
        $syncArguments += "--dryrun"
        Write-Host "Running an S3 dry run; CloudFront will not be invalidated."
    }
    Invoke-ExternalCommand -FilePath "aws" -Arguments $syncArguments

    if ($DryRun) {
        return
    }

    $invalidation = Get-AwsJson -Arguments ($awsBaseArguments + @(
        "cloudfront", "create-invalidation",
        "--distribution-id", $DistributionId,
        "--paths", "/*",
        "--output", "json"
    ))
    Write-Host "Submitted CloudFront invalidation $($invalidation.Invalidation.Id)."
}
finally {
    Pop-Location
}
