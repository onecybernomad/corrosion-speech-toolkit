param(
    [Parameter(Mandatory=$true)][string]$VoiceName,
    [Parameter(Mandatory=$true)][string]$RefWav,
    [string]$Tier = "Minimal",
    [int]$Steps = 1000,
    [string]$QwenRepoDir = "..\voice-clone-tts-engine"
)

$ErrorActionPreference = "Stop"
$CorpusRoot = ".\corpus"
$ModelsDir = ".\models\$VoiceName"
$OutWav = ".\${VoiceName}_${Tier}_test.wav"

New-Item -ItemType Directory -Force -Path $CorpusRoot, $ModelsDir | Out-Null

Write-Host "=== Stage 1: Qwen3-TTS Teacher & Interactive Approval ===" -ForegroundColor Cyan
$TargetExample = Join-Path $QwenRepoDir "examples\qwen_teacher_cli.rs"
if (-not (Test-Path $TargetExample)) {
    New-Item -ItemType Directory -Force -Path (Join-Path $QwenRepoDir "examples") | Out-Null
    Copy-Item ".\qwen_teacher_cli.rs" $TargetExample
}

$AbsRef = (Resolve-Path $RefWav).Path
$AbsCorpus = (Resolve-Path $CorpusRoot).Path

Push-Location $QwenRepoDir
try {
    cargo run --release --features "qwen" --example qwen_teacher_cli -- $VoiceName $AbsRef $AbsCorpus 205
    if ($LASTEXITCODE -ne 0) {
        Write-Host "Pipeline aborted at user approval gate." -ForegroundColor Yellow
        exit $LASTEXITCODE
    }
} finally {
    Pop-Location
}

Write-Host "=== Stage 2: Training Pure-Rust Burn Student ($Tier tier, $Steps steps) ===" -ForegroundColor Cyan
cargo run -p speech-engine --example voice_pipeline --features train --release -- `
    train $Tier $Steps "$CorpusRoot\$VoiceName" $ModelsDir $OutWav

Write-Host "=== Stage 3: Synthesizing & Playing Lightweight Cloned Test Voice ===" -ForegroundColor Cyan
cargo run -p speech-engine --example voice_pipeline --release -- `
    synth $Tier $Steps "$CorpusRoot\$VoiceName" $ModelsDir $OutWav

$player = New-Object System.Media.SoundPlayer (Resolve-Path $OutWav)
$player.PlaySync()
