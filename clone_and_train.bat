@echo off
setlocal

if "%~2"=="" (
    echo Usage: clone_and_train.bat ^<voice_name^> ^<ref_5_to_10s.wav^> [Minimal^|Balanced^|High] [steps]
    exit /b 1
)

set VOICE_NAME=%~1
set REF_WAV=%~2
set TIER=%~3
if "%TIER%"=="" set TIER=Minimal
set STEPS=%~4
if "%STEPS%"=="" set STEPS=1000

powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0clone_and_train.ps1" ^
    -VoiceName "%VOICE_NAME%" -RefWav "%REF_WAV%" -Tier "%TIER%" -Steps %STEPS%
