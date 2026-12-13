#!/usr/bin/env bash
set -euo pipefail

VOICE_NAME="${1:?Usage: ./clone_and_train.sh <voice_name> <ref_5_to_10s.wav> [Minimal|Balanced|High] [steps]}"
REF_WAV="${2:?Provide a 5-10 second reference .wav clip}"
TIER="${3:-Minimal}"
STEPS="${4:-1000}"

QWEN_REPO_DIR="${QWEN_REPO_DIR:-../voice-clone-tts-engine}"
CORPUS_ROOT="./corpus"
MODELS_DIR="./models/${VOICE_NAME}"
OUT_WAV="./${VOICE_NAME}_${TIER}_test.wav"

mkdir -p "$CORPUS_ROOT" "$MODELS_DIR"

echo "=== Stage 1: Qwen3-TTS Teacher & Interactive Approval ==="
# Copy qwen_teacher_cli into your Candle repo if not already present
if [ ! -f "$QWEN_REPO_DIR/examples/qwen_teacher_cli.rs" ]; then
  mkdir -p "$QWEN_REPO_DIR/examples"
  cp ./qwen_teacher_cli.rs "$QWEN_REPO_DIR/examples/qwen_teacher_cli.rs"
fi

set +e
(
  cd "$QWEN_REPO_DIR"
  cargo run --release --features "qwen" --example qwen_teacher_cli -- \
    "$VOICE_NAME" "$(realpath "$REF_WAV")" "$(realpath "$CORPUS_ROOT")" 205
)
QWEN_STATUS=$?
set -e

if [ "$QWEN_STATUS" -ne 0 ]; then
  echo "Pipeline aborted at user approval gate (exit code $QWEN_STATUS)."
  exit "$QWEN_STATUS"
fi

echo "=== Stage 2: Training Pure-Rust Burn Student ($TIER tier, $STEPS steps) ==="
cargo run -p speech-engine --example voice_pipeline --features train --release -- \
  train "$TIER" "$STEPS" "$CORPUS_ROOT/$VOICE_NAME" "$MODELS_DIR" "$OUT_WAV"

echo "=== Stage 3: Synthesizing & Playing Lightweight Cloned Test Voice ==="
cargo run -p speech-engine --example voice_pipeline --release -- \
  synth "$TIER" "$STEPS" "$CORPUS_ROOT/$VOICE_NAME" "$MODELS_DIR" "$OUT_WAV"

if command -v aplay >/dev/null 2>&1; then
  aplay "$OUT_WAV"
elif command -v pw-play >/dev/null 2>&1; then
  pw-play "$OUT_WAV"
elif command -v ffplay >/dev/null 2>&1; then
  ffplay -nodisp -autoexit "$OUT_WAV"
fi
