use burn::backend::NdArray;
use speech_core::HardwareTier;
use speech_engine::SpeechEngine;

#[cfg(feature = "train")]
use burn::{
    backend::Autodiff,
    tensor::{Tensor, TensorData},
};
#[cfg(feature = "train")]
use speech_tts::trainer::{vocoder_finetune_step, LightweightWaveDiscriminator};

type CpuBackend = NdArray<f32>;

fn main() {
    println!("=== Initializing Pure-Rust Speech Toolkit (Minimal Tier) ===");
    let device = Default::default();
    let mut engine = SpeechEngine::<CpuBackend>::new(HardwareTier::Minimal, device);

    // 1. Chunked TTS Synthesis
    let pcm = engine.synthesize("hello rust voice toolkit");
    println!(
        "Synthesized {} samples ({:.2}s at {} Hz)",
        pcm.len(),
        pcm.len() as f32 / engine.profile.sample_rate as f32,
        engine.profile.sample_rate
    );

    // 2. VAD + Mel Extraction + Conformer-CTC ASR
    let test_tone: Vec<f32> = (0..16_000)
        .map(|i| 0.2 * (2.0 * std::f32::consts::PI * 220.0 * i as f32 / 16_000.0).sin())
        .collect();
    match engine.transcribe(&test_tone) {
        Some(text) => println!("ASR Output (untrained weights): '{}'", text),
        None => println!("VAD: Silence detected"),
    }

    // 3. Optional Training Step Verification (`cargo run --example mvp_demo --features train`)
    #[cfg(feature = "train")]
    {
        type TrainBackend = Autodiff<CpuBackend>;
        let train_dev = Default::default();
        let train_engine = SpeechEngine::<TrainBackend>::new(HardwareTier::Minimal, train_dev);
        let disc = LightweightWaveDiscriminator::<TrainBackend>::new(&train_dev);

        let dummy_mel = Tensor::<TrainBackend, 3>::from_data(
            TensorData::new(vec![0.1f32; 80 * 16], [1, 80, 16]),
            &train_dev,
        );
        let dummy_wav = Tensor::<TrainBackend, 3>::from_data(
            TensorData::new(vec![0.05f32; 16 * 256], [1, 1, 16 * 256]),
            &train_dev,
        );

        let (_gen, _disc, loss) =
            vocoder_finetune_step(train_engine.vocoder, disc, dummy_mel, dummy_wav, 1e-4);
        println!("Vocoder fine-tune step succeeded! Generator loss = {:.4}", loss);
    }
}
