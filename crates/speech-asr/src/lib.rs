use burn::{
    module::Module,
    nn::{
        conv::{Conv1d, Conv1dConfig},
        Linear, LinearConfig, PaddingConfig1d,
    },
    tensor::{activation, backend::Backend, Tensor},
};
use speech_core::QualityProfile;
use speech_nn::ConvFeedForwardBlock;

/// Index 0 is CTC blank token '_'
const ASR_VOCAB: &[u8] = b"_ abcdefghijklmnopqrstuvwxyz'";

/// Lightweight Subsampling + Conformer-style CTC Encoder (Mel [B, n_mels, T] -> Logits [B, T/4, Vocab]).
#[derive(Module, Debug)]
pub struct ScalableAsrEncoder<B: Backend> {
    subsample1: Conv1d<B>,
    subsample2: Conv1d<B>,
    blocks: Vec<ConvFeedForwardBlock<B>>,
    ctc_head: Linear<B>,
}

impl<B: Backend> ScalableAsrEncoder<B> {
    pub fn new(profile: &QualityProfile, device: &B::Device) -> Self {
        let dim = profile.asr_dim;

        // 4x temporal subsampling to slash sequence length and memory
        let subsample1 = Conv1dConfig::new(profile.n_mels, dim, 3)
            .with_stride(2)
            .with_padding(PaddingConfig1d::Explicit(1))
            .init(device);
        let subsample2 = Conv1dConfig::new(dim, dim, 3)
            .with_stride(2)
            .with_padding(PaddingConfig1d::Explicit(1))
            .init(device);

        let blocks = (0..profile.asr_layers)
            .map(|_| ConvFeedForwardBlock::new(dim, 15, profile.use_depthwise_conv, device))
            .collect();

        let ctc_head = LinearConfig::new(dim, ASR_VOCAB.len()).init(device);

        Self {
            subsample1,
            subsample2,
            blocks,
            ctc_head,
        }
    }

    pub fn forward(&self, mel: Tensor<B, 3>) -> Tensor<B, 3> {
        let mut h = activation::gelu(self.subsample1.forward(mel));
        h = activation::gelu(self.subsample2.forward(h));

        for block in &self.blocks {
            h = block.forward(h);
        }

        // [B, D, T'] -> [B, T', Vocab]
        self.ctc_head.forward(h.swap_dims(1, 2))
    }

    /// Greedy CTC collapse (removes repeated tokens and blank index 0).
    pub fn transcribe_greedy(&self, mel: Tensor<B, 3>) -> String {
        let logits = self.forward(mel);
        let [_b, t_steps, _v] = logits.dims();
        let ids = logits.argmax(2).reshape([t_steps]).into_data();
        let slice = ids.as_slice::<i64>().unwrap_or(&[]);

        let mut text = String::new();
        let mut prev_id = 0i64;
        for &id in slice {
            if id != 0 && id != prev_id {
                if let Some(&b) = ASR_VOCAB.get(id as usize) {
                    text.push(b as char);
                }
            }
            prev_id = id;
        }
        text.trim().to_string()
    }
}
