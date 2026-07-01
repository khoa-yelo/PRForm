$ErrorActionPreference = "Stop"

$root = $env:PRFORM_DOCKER_ROOT
if (-not $root) {
    $root = Join-Path $PSScriptRoot ".."
}
$root = (Resolve-Path -LiteralPath $root).Path
$rootWithSlash = if ($root.EndsWith("\")) { $root } else { "$root\" }
$rootUri = [Uri]$rootWithSlash

$dockerArgs = @(
    "run",
    "--rm",
    "-v",
    "${root}:/data",
    "staphb/prokka:1.15.6",
    "prokka"
)

foreach ($arg in $args) {
    $converted = $arg
    if ($arg -match "^[A-Za-z]:\\") {
        $fullPath = [System.IO.Path]::GetFullPath($arg)
        if ($fullPath.StartsWith($root, [System.StringComparison]::OrdinalIgnoreCase)) {
            $argUri = [Uri]$fullPath
            $relative = [Uri]::UnescapeDataString($rootUri.MakeRelativeUri($argUri).ToString())
            $converted = "/data/$relative"
        }
    }
    $dockerArgs += $converted
}

& docker @dockerArgs
exit $LASTEXITCODE
