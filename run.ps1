# Example wrapper only - the real interface is the CLI in src/align.py.
# Usage: .\run.ps1 -Audio ep01.mp3 -Text ep01.txt [-MaxWidth 14] [-Device auto]
param(
    [Parameter(Mandatory = $true)][string]$Audio,
    [Parameter(Mandatory = $true)][string]$Text,
    [double]$MaxWidth = 14,
    [ValidateSet("auto", "cuda", "cpu")][string]$Device = "auto"
)
$stem = [System.IO.Path]::GetFileNameWithoutExtension($Audio)
docker compose run --rm aligner `
    --audio "/data/input/$Audio" `
    --text "/data/input/$Text" `
    --output "/data/output/$stem.srt" `
    --max-width $MaxWidth `
    --device $Device
