# speech-rs (Pure-Rust Scalable Voice Cloning & ASR MVP)

A pure-Rust speech toolkit built on **Burn 0.16** supporting variable hardware scaling (`Minimal`, `Balanced`, `High`), chunked zero-allocation synthesis, in-crate HiFi-GAN fine-tuning, and Conformer-CTC ASR.

## Quick Start

1. **Inference-only CPU build (minimal binary, zero autodiff overhead):**
   ```bash
   cargo run -p speech-engine --example mvp_demo --release
   ```

2. **With in-crate HiFi-GAN fine-tuning enabled:**
   ```bash
   cargo run -p speech-engine --example mvp_demo --features train --release
   ```

3. **Pure-Rust cross-platform GPU (`wgpu`):**
   ```bash
   cargo run -p speech-engine --example mvp_demo --no-default-features --features gpu --release
   ```
