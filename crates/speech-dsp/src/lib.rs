use rustfft::{num_complex::Complex, FftPlanner};
use std::f32::consts::PI;
use std::sync::Arc;

/// Unified STFT + Log-Mel extractor shared across TTS training, vocoder fine-tuning, and ASR.
pub struct MelFrontend {
    pub sample_rate: usize,
    pub n_fft: usize,
    pub hop_length: usize,
    pub n_mels: usize,
    window: Vec<f32>,
    mel_basis: Vec<Vec<f32>>, // [n_mels][n_fft / 2 + 1]
    fft: Arc<dyn rustfft::Fft<f32>>,
}

impl MelFrontend {
    pub fn new(sample_rate: usize, n_fft: usize, hop_length: usize, n_mels: usize) -> Self {
        let mut planner = FftPlanner::<f32>::new();
        let fft = planner.plan_fft_forward(n_fft);

        // Periodic Hann window matching PyTorch / librosa defaults
        let window: Vec<f32> = (0..n_fft)
            .map(|i| 0.5 * (1.0 - (2.0 * PI * i as f32 / n_fft as f32).cos()))
            .collect();

        let mel_basis = build_mel_filterbank(
            sample_rate as f32,
            n_fft,
            n_mels,
            0.0,
            (sample_rate as f32) * 0.5,
        );

        Self {
            sample_rate,
            n_fft,
            hop_length,
            n_mels,
            window,
            mel_basis,
            fft,
        }
    }

    /// Computes log-mel spectrogram shaped [n_frames][n_mels].
    pub fn extract(&self, audio: &[f32]) -> Vec<Vec<f32>> {
        let pad = self.n_fft / 2;
        let mut padded = vec![0.0f32; audio.len() + 2 * pad];
        padded[pad..pad + audio.len()].copy_from_slice(audio);

        let n_bins = self.n_fft / 2 + 1;
        let mut frames = Vec::new();
        let mut fft_buf = vec![Complex::new(0.0f32, 0.0f32); self.n_fft];
        let mut mag = vec![0.0f32; n_bins];

        let mut pos = 0;
        while pos + self.n_fft <= padded.len() {
            for i in 0..self.n_fft {
                fft_buf[i] = Complex::new(padded[pos + i] * self.window[i], 0.0);
            }
            self.fft.process(&mut fft_buf);

            for k in 0..n_bins {
                mag[k] = fft_buf[k].norm();
            }

            let mut mel_frame = vec![0.0f32; self.n_mels];
            for (m, filter) in self.mel_basis.iter().enumerate() {
                let mut sum = 0.0f32;
                for k in 0..n_bins {
                    sum += filter[k] * mag[k];
                }
                mel_frame[m] = sum.max(1e-5).ln();
            }
            frames.push(mel_frame);
            pos += self.hop_length;
        }
        frames
    }
}

/// Lightweight energy Voice Activity Detector for ASR & corpus segmentation.
pub struct EnergyVad {
    pub rms_threshold: f32,
}

impl EnergyVad {
    pub fn new(rms_threshold: f32) -> Self {
        Self { rms_threshold }
    }

    pub fn is_speech(&self, frame: &[f32]) -> bool {
        if frame.is_empty() {
            return false;
        }
        let sum_sq: f32 = frame.iter().map(|s| s * s).sum();
        let rms = (sum_sq / frame.len() as f32).sqrt();
        rms >= self.rms_threshold
    }
}

fn hz_to_mel(hz: f32) -> f32 {
    2595.0 * (1.0 + hz / 700.0).log10()
}

fn mel_to_hz(mel: f32) -> f32 {
    700.0 * (10.0f32.powf(mel / 2595.0) - 1.0)
}

fn build_mel_filterbank(
    sr: f32,
    n_fft: usize,
    n_mels: usize,
    fmin: f32,
    fmax: f32,
) -> Vec<Vec<f32>> {
    let n_bins = n_fft / 2 + 1;
    let mel_min = hz_to_mel(fmin);
    let mel_max = hz_to_mel(fmax);

    let mel_points: Vec<f32> = (0..=(n_mels + 1))
        .map(|i| mel_min + (mel_max - mel_min) * (i as f32) / ((n_mels + 1) as f32))
        .collect();
    let hz_points: Vec<f32> = mel_points.into_iter().map(mel_to_hz).collect();
    let bin_points: Vec<usize> = hz_points
        .iter()
        .map(|&hz| (((n_fft + 1) as f32) * hz / sr).floor() as usize)
        .collect();

    let mut bank = vec![vec![0.0f32; n_bins]; n_mels];
    for m in 1..=n_mels {
        let left = bin_points[m - 1];
        let center = bin_points[m];
        let right = bin_points[m + 1];

        for k in left..center {
            if k < n_bins && center > left {
                bank[m - 1][k] = (k - left) as f32 / (center - left) as f32;
            }
        }
        for k in center..right {
            if k < n_bins && right > center {
                bank[m - 1][k] = (right - k) as f32 / (right - center) as f32;
            }
        }
    }
    bank
}
