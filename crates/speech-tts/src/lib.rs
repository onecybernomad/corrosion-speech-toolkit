use burn::{
    module::Module,
    nn::{
        conv::{Conv1d, Conv1dConfig, ConvTranspose1d, ConvTranspose1dConfig},
        Embedding, EmbeddingConfig, Linear, LinearConfig, PaddingConfig1d,
    },
    tensor::{activation, backend::Backend, Int, Tensor},
};
use speech_core::QualityProfile;
use speech_nn::{AdaptiveConv1d, ConvFeedForwardBlock};

/// Non-autoregressive FastSpeech-style Acoustic Model (Phoneme IDs -> Mel Spectrogram).
#[derive(Module, Debug)]
pub struct ScalableAcousticModel<B: Backend> {
    phoneme_embed: Embedding<B>,
    encoder_blocks: Vec<ConvFeedForwardBlock<B>>,
    duration_proj: Linear<B>,
    decoder_blocks: Vec<ConvFeedForwardBlock<B>>,
    mel_proj: Conv1d<B>,
}

impl<B: Backend> ScalableAcousticModel<B> {
    pub fn new(vocab_size: usize, profile: &QualityProfile, device: &B::Device) -> Self {
        let dim = profile.acoustic_dim;
        let phoneme_embed = EmbeddingConfig::new(vocab_size, dim).init(device);

        let encoder_blocks = (0..profile.acoustic_layers)
            .map(|_| ConvFeedForwardBlock::new(dim, 5, profile.use_depthwise_conv, device))
            .collect();

        let duration_proj = LinearConfig::new(dim, 1).init(device);

        let decoder_blocks = (0..profile.acoustic_layers)
            .map(|_| ConvFeedForwardBlock::new(dim, 5, profile.use_depthwise_conv, device))
            .collect();

        let mel_proj = Conv1dConfig::new(dim, profile.n_mels, 1).init(device);

        Self {
            phoneme_embed,
            encoder_blocks,
            duration_proj,
            decoder_blocks,
            mel_proj,
        }
    }

    /// Forward inference: maps token IDs [Batch, Seq] -> Mel [Batch, n_mels, Frames].
    pub fn forward(&self, tokens: Tensor<B, 2, Int>, frames_per_token: usize) -> Tensor<B, 3> {
        let mut h = self.phoneme_embed.forward(tokens).swap_dims(1, 2);
        for block in &self.encoder_blocks {
            h = block.forward(h);
        }

        let _log_dur = self.duration_proj.forward(h.clone().swap_dims(1, 2));

        let [b, d, s] = h.dims();
        let expanded = h
            .unsqueeze_dim::<4>(3)
            .expand([b, d, s, frames_per_token])
            .reshape([b, d, s * frames_per_token]);

        let mut dec = expanded;
        for block in &self.decoder_blocks {
            dec = block.forward(dec);
        }

        self.mel_proj.forward(dec)
    }
}

/// HiFi-GAN Multi-Receptive Field Fusion (MRF) Residual Block.
#[derive(Module, Debug)]
pub struct HiFiResBlock<B: Backend> {
    convs1: Vec<AdaptiveConv1d<B>>,
    convs2: Vec<AdaptiveConv1d<B>>,
}

impl<B: Backend> HiFiResBlock<B> {
    pub fn new(
        channels: usize,
        kernel_size: usize,
        depthwise: bool,
        device: &B::Device,
    ) -> Self {
        let dilations = [1, 3, 5];
        let convs1 = dilations
            .iter()
            .map(|&d| AdaptiveConv1d::new(channels, kernel_size, d, depthwise, device))
            .collect();
        let convs2 = dilations
            .iter()
            .map(|_| AdaptiveConv1d::new(channels, kernel_size, 1, depthwise, device))
            .collect();
        Self { convs1, convs2 }
    }

    pub fn forward(&self, mut x: Tensor<B, 3>) -> Tensor<B, 3> {
        for (c1, c2) in self.convs1.iter().zip(self.convs2.iter()) {
            let xt = activation::leaky_relu(x.clone(), 0.1);
            let xt = c1.forward(xt);
            let xt = activation::leaky_relu(xt, 0.1);
            let xt = c2.forward(xt);
            x = x + xt;
        }
        x
    }
}

/// Scalable HiFi-GAN Generator (Mel [B, n_mels, Frames] -> Waveform [B, 1, Samples]).
#[derive(Module, Debug)]
pub struct ScalableHiFiGenerator<B: Backend> {
    conv_pre: Conv1d<B>,
    ups: Vec<ConvTranspose1d<B>>,
    resblocks: Vec<HiFiResBlock<B>>,
    conv_post: Conv1d<B>,
}

impl<B: Backend> ScalableHiFiGenerator<B> {
    pub fn new(profile: &QualityProfile, device: &B::Device) -> Self {
        let mut ch = profile.vocoder_initial_channels;
        let conv_pre = Conv1dConfig::new(profile.n_mels, ch, 7)
            .with_padding(PaddingConfig1d::Explicit(3))
            .init(device);

        let mut ups = Vec::new();
        let mut resblocks = Vec::new();
        let res_kernels = [3, 7, 11];

        for (&u, &k) in profile
            .vocoder_upsample_rates
            .iter()
            .zip(profile.vocoder_upsample_kernels.iter())
        {
            let next_ch = ch / 2;
            let pad = (k - u) / 2;
            ups.push(
                ConvTranspose1dConfig::new([ch, next_ch], k)
                    .with_stride(u)
                    .with_padding(pad)
                    .init(device),
            );

            for &rk in &res_kernels {
                resblocks.push(HiFiResBlock::new(
                    next_ch,
                    rk,
                    profile.use_depthwise_conv,
                    device,
                ));
            }
            ch = next_ch;
        }

        let conv_post = Conv1dConfig::new(ch, 1, 7)
            .with_padding(PaddingConfig1d::Explicit(3))
            .init(device);

        Self {
            conv_pre,
            ups,
            resblocks,
            conv_post,
        }
    }

    pub fn forward(&self, mel: Tensor<B, 3>) -> Tensor<B, 3> {
        let mut x = self.conv_pre.forward(mel);
        let kernels_per_stage = 3;

        for (i, up) in self.ups.iter().enumerate() {
            x = activation::leaky_relu(x, 0.1);
            x = up.forward(x);

            let start = i * kernels_per_stage;
            let mut xs = self.resblocks[start].forward(x.clone());
            for j in 1..kernels_per_stage {
                xs = xs + self.resblocks[start + j].forward(x.clone());
            }
            x = xs / (kernels_per_stage as f32);
        }

        x = activation::leaky_relu(x, 0.1);
        activation::tanh(self.conv_post.forward(x))
    }
}

/// Training-only Multi-Scale Discriminator & fine-tuning step (stripped in inference builds).
#[cfg(feature = "train")]
pub mod trainer {
    use super::*;
    use burn::{
        optim::{AdamConfig, GradientsParams, Optimizer},
        tensor::{backend::AutodiffBackend, ElementConversion},
    };

    #[derive(Module, Debug)]
    pub struct LightweightWaveDiscriminator<B: Backend> {
        convs: Vec<Conv1d<B>>,
    }

    impl<B: Backend> LightweightWaveDiscriminator<B> {
        pub fn new(device: &B::Device) -> Self {
            let convs = vec![
                Conv1dConfig::new(1, 16, 15).with_stride(2).with_padding(PaddingConfig1d::Explicit(7)).init(device),
                Conv1dConfig::new(16, 64, 41).with_stride(4).with_padding(PaddingConfig1d::Explicit(20)).init(device),
                Conv1dConfig::new(64, 128, 41).with_stride(4).with_padding(PaddingConfig1d::Explicit(20)).init(device),
                Conv1dConfig::new(128, 1, 5).with_stride(1).with_padding(PaddingConfig1d::Explicit(2)).init(device),
            ];
            Self { convs }
        }

        pub fn forward(&self, mut x: Tensor<B, 3>) -> Tensor<B, 3> {
            for (i, conv) in self.convs.iter().enumerate() {
                x = conv.forward(x);
                if i + 1 < self.convs.len() {
                    x = activation::leaky_relu(x, 0.1);
                }
            }
            x
        }
    }

    /// Executes one fine-tuning step on Qwen-generated (mel, target_wav) pairs.
    pub fn vocoder_finetune_step<B: AutodiffBackend>(
        mut generator: ScalableHiFiGenerator<B>,
        mut discriminator: LightweightWaveDiscriminator<B>,
        mel: Tensor<B, 3>,
        real_wav: Tensor<B, 3>,
        lr: f64,
    ) -> (ScalableHiFiGenerator<B>, LightweightWaveDiscriminator<B>, f32) {
        let mut optim_g = AdamConfig::new().init();
        let mut optim_d = AdamConfig::new().init();

        // 1. Discriminator update
        let fake_wav = generator.forward(mel.clone());
        let d_real = discriminator.forward(real_wav.clone());
        let d_fake = discriminator.forward(fake_wav.detach());
        let loss_d = (d_real - 1.0).powf_scalar(2.0).mean() + d_fake.powf_scalar(2.0).mean();
        let grads_d = loss_d.backward();
        discriminator = optim_d.step(lr, discriminator, GradientsParams::from_grads(grads_d, &discriminator));

        // 2. Generator update (adversarial + L1 waveform reconstruction loss)
        let fake_wav = generator.forward(mel);
        let d_fake_for_g = discriminator.forward(fake_wav.clone());
        let loss_adv = (d_fake_for_g - 1.0).powf_scalar(2.0).mean();
        let loss_l1 = (fake_wav - real_wav).abs().mean() * 45.0;
        let loss_g = loss_adv + loss_l1;
        let loss_val = loss_g.clone().into_scalar();

        let grads_g = loss_g.backward();
        generator = optim_g.step(lr, generator, GradientsParams::from_grads(grads_g, &generator));

        (generator, discriminator, loss_val.elem::<f32>())
    }
}
