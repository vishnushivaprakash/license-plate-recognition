# PowerShell script to sync the License Plate Recognition repo to GitHub
# Add any new files, commit with timestamp, and push to remote

# Change to script directory (assumes script is in repo root)
Set-Location -Path (Split-Path -Parent $MyInvocation.MyCommand.Definition)

# Ensure we are in a git repo
if (-not (Test-Path ".git")) {
    Write-Output "Git repository not initialized. Exiting."
    exit 1
}

# Stage all changes
git add -A

# Check if there are any staged changes
$status = git status --porcelain
if ($status) {
    $timestamp = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
    $msg = "Auto sync: $timestamp"
    git commit -m $msg
    git push origin main
    Write-Output "Changes pushed at $timestamp"
} else {
    Write-Output "No changes to sync."
}
