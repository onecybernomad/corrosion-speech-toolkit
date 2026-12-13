use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum HardwareTier {
    /// Ultra-low RAM/CPU footprint (<30 MB). Uses depthwise-separable convs and compact widths.
    Minimal,
    /// Desktop CPU or shared GPU (~40-80 MB).
    Balanced,
    /// Dedicated CPU threads or discrete GPU (~120-250 MB).
    High,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QualityProfile {
    pub tier: HardwareTier,
    pub sample_rate: usize,
    pub n_fft: usize,
    pub hop_length: usize,
    pub n_mels: usize,
    // Acoustic model scaling
    pub acoustic_dim: usize,
    pub acoustic_layers: usize,
    pub use_depthwise_conv: bool,
    // Vocoder scaling
    pub vocoder_initial_channels: usize,
    pub vocoder_upsample_rates: [usize; 4],
    pub vocoder_upsample_kernels: [usize; 4],
    // ASR scaling
    pub asr_dim: usize,
    pub asr_layers: usize,
    // Streaming memory cap
    pub max_chunk_frames: usize,
}

impl QualityProfile {
    pub fn from_tier(tier: HardwareTier) -> Self {
        match tier {
            HardwareTier::Minimal => Self {
                tier,
                sample_rate: 16_000,
                n_fft: 1024,
                hop_length: 256,
                n_mels: 80,
                acoustic_dim: 128,
                acoustic_layers: 3,
                use_depthwise_conv: true,
                vocoder_initial_channels: 128,
                vocoder_upsample_rates: [8, 8, 2, 2],
                vocoder_upsample_kernels: [16, 16, 4, 4],
                asr_dim: 144,
                asr_layers: 4,
                max_chunk_frames: 32,
            },
            HardwareTier::Balanced => Self {
                tier,
                sample_rate: 16_000,
                n_fft: 1024,
                hop_length: 256,
                n_mels: 80,
                acoustic_dim: 192,
                acoustic_layers: 4,
                use_depthwise_conv: true,
                vocoder_initial_channels: 256,
                vocoder_upsample_rates: [8, 8, 2, 2],
                vocoder_upsample_kernels: [16, 16, 4, 4],
                asr_dim: 256,
                asr_layers: 8,
                max_chunk_frames: 96,
            },
            HardwareTier::High => Self {
                tier,
                sample_rate: 22_050,
                n_fft: 1024,
                hop_length: 256,
                n_mels: 80,
                acoustic_dim: 256,
                acoustic_layers: 6,
                use_depthwise_conv: false,
                vocoder_initial_channels: 512,
                vocoder_upsample_rates: [8, 8, 2, 2],
                vocoder_upsample_kernels: [16, 16, 4, 4],
                asr_dim: 384,
                asr_layers: 12,
                max_chunk_frames: 256,
            },
        }
    }

    pub fn samples_per_frame(&self) -> usize {
        self.vocoder_upsample_rates.iter().product()
    }
}

/// Pre-allocated scratch buffer to prevent heap allocations during streaming synthesis.
pub struct AudioScratchArena {
    pub pcm_buffer: Vec<f32>,
    pub mel_buffer: Vec<f32>,
}

impl AudioScratchArena {
    pub fn new(profile: &QualityProfile) -> Self {
        let max_samples = profile.max_chunk_frames * profile.samples_per_frame();
        Self {
            pcm_buffer: Vec::with_capacity(max_samples),
            mel_buffer: Vec::with_capacity(profile.max_chunk_frames * profile.n_mels),
        }
    }

    pub fn reset(&mut self) {
        self.pcm_buffer.clear();
        self.mel_buffer.clear();
    }
}
