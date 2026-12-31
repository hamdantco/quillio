# Digital Product Factory — Ollama environment setup
#
# Ollama runs the AI model. These settings are applied to your user account and
# take effect after the Ollama app is restarted.
#
# HOW TO USE
#   1. Open a terminal in this folder.
#   2. Run:  powershell -ExecutionPolicy Bypass -File .\setup_ollama.ps1
#   3. Quit Ollama completely (tray icon -> Quit), then start it again.
#
# WHY THESE SETTINGS
#   OLLAMA_FLASH_ATTENTION  faster prompt reading on supported GPUs
#   OLLAMA_KV_CACHE_TYPE    q8 KV cache: much less VRAM used per token of context,
#                           so a 6 GB card can hold a bigger context window
#   OLLAMA_NUM_PARALLEL     1 request at a time. The app is single-user, and
#                           parallel slots each reserve VRAM we need for context.
#   OLLAMA_MAX_LOADED_MODELS 1, so a second model never evicts the first.
#   OLLAMA_KEEP_ALIVE       keep the model resident between chapters instead of
#                           reloading it (a reload costs 10-30s every time).

$ErrorActionPreference = "Stop"

$settings = [ordered]@{
    "OLLAMA_FLASH_ATTENTION"    = "1"
    "OLLAMA_KV_CACHE_TYPE"      = "q8_0"
    "OLLAMA_NUM_PARALLEL"       = "1"
    "OLLAMA_MAX_LOADED_MODELS"  = "1"
    "OLLAMA_KEEP_ALIVE"         = "30m"
}

Write-Host "Applying Ollama settings to your user account..." -ForegroundColor Cyan

foreach ($name in $settings.Keys) {
    $value = $settings[$name]
    [Environment]::SetEnvironmentVariable($name, $value, "User")
    Write-Host ("  {0,-26} = {1}" -f $name, $value)
}

Write-Host ""
Write-Host "Done. Now do this:" -ForegroundColor Green
Write-Host "  1. Quit Ollama from the system tray (right-click the icon -> Quit)."
Write-Host "  2. Start Ollama again from the Start menu."
Write-Host "  3. Run this to confirm the GPU is being used:"
Write-Host "       ollama ps"
Write-Host ""
Write-Host "If 'ollama ps' shows a PROCESSOR of 100% GPU, you are set."
Write-Host "If it says 100% CPU, the model did not fit in VRAM; try a smaller model:"
Write-Host "       ollama pull qwen3:1.7b-instruct"
Write-Host "and set that name in the app's Settings page."
