use burn::tensor::{backend::Backend, Int, Tensor, TensorData};
use speech_asr::ScalableAsrEncoder;
use speech_core::{AudioScratchArena, HardwareTier, QualityProfile};
use speech_dsp::{EnergyVad, MelFrontend};
use speech_tts::{ScalableAcousticModel, ScalableHiFiGenerator};

pub struct SpeechEngine<B: Backend> {
    pub profile: QualityProfile,
    pub device: B::Device,
    pub frontend: MelFrontend,
    pub vad: EnergyVad,
    pub acoustic: ScalableAcousticModel<B>,
    pub vocoder: ScalableHiFiGenerator<B>,
    pub asr: ScalableAsrEncoder<B>,
    arena: AudioScratchArena,
}

impl<B: Backend> SpeechEngine<B> {
    pub fn new(tier: HardwareTier, device: B::Device) -> Self {
        let profile = QualityProfile::from_tier(tier);
        let frontend = MelFrontend::new(
            profile.sample_rate,
            profile.n_fft,
            profile.hop_length,
            profile.n_mels,
        );
        let vad = EnergyVad::new(0.01);
        let acoustic = ScalableAcousticModel::new(128, &profile, &device);
        let vocoder = ScalableHiFiGenerator::new(&profile, &device);
        let asr = ScalableAsrEncoder::new(&profile, &device);
        let arena = AudioScratchArena::new(&profile);

        Self {
            profile,
            device,
            frontend,
            vad,
            acoustic,
            vocoder,
            asr,
            arena,
        }
    }

    /// Synthesizes text in bounded chunks so peak RAM/VRAM stays flat regardless of text length.
    pub fn synthesize(&mut self, text: &str) -> Vec<f32> {
        self.arena.reset();
        let token_ids: Vec<i64> = text.bytes().map(|b| (b % 127) as i64 + 1).collect();
        if token_ids.is_empty() {
            return Vec::new();
        }

        let frames_per_token = 6;
        let tokens_per_chunk = (self.profile.max_chunk_frames / frames_per_token).max(1);
        let mut full_audio = Vec::with_capacity(
            token_ids.len() * frames_per_token * self.profile.samples_per_frame(),
        );

        for chunk in token_ids.chunks(tokens_per_chunk) {
            let len = chunk.len();
            let tok_tensor = Tensor::<B, 2, Int>::from_data(
                TensorData::new(chunk.to_vec(), [1, len]),
                &self.device,
            );
            let mel = self.acoustic.forward(tok_tensor, frames_per_token);
            let wav = self.vocoder.forward(mel);

            let [_b, _c, samples] = wav.dims();
            let data = wav.reshape([samples]).into_data();
            if let Ok(slice) = data.as_slice::<f32>() {
                full_audio.extend_from_slice(slice);
            }
        }

        full_audio
    }

    /// Transcribes raw PCM samples after VAD gating.
    pub fn transcribe(&self, audio: &[f32]) -> Option<String> {
        if !self.vad.is_speech(audio) {
            return None;
        }
        let mel_frames = self.frontend.extract(audio);
        if mel_frames.is_empty() {
            return None;
        }

        let t = mel_frames.len();
        let m = self.profile.n_mels;
        let mut flat = vec![0.0f32; m * t];
        for (frame_idx, frame) in mel_frames.iter().enumerate() {
            for (mel_idx, &val) in frame.iter().enumerate() {
                flat[mel_idx * t + frame_idx] = val;
            }
        }

        let mel_tensor =
            Tensor::<B, 3>::from_data(TensorData::new(flat, [1, m, t]), &self.device);
        Some(self.asr.transcribe_greedy(mel_tensor))
    }
}
