use burn::{
    module::Module,
    nn::{
        conv::{Conv1d, Conv1dConfig},
        LayerNorm, LayerNormConfig, PaddingConfig1d,
    },
    tensor::{activation, backend::Backend, Tensor},
};

/// 1D Convolution that switches between Depthwise-Separable (Minimal/Balanced)
/// and Full Convolution (High) based on QualityProfile.
#[derive(Module, Debug)]
pub struct AdaptiveConv1d<B: Backend> {
    conv1: Conv1d<B>,
    pointwise: Option<Conv1d<B>>,
}

impl<B: Backend> AdaptiveConv1d<B> {
    pub fn new(
        channels: usize,
        kernel_size: usize,
        dilation: usize,
        depthwise_separable: bool,
        device: &B::Device,
    ) -> Self {
        let padding = ((kernel_size - 1) * dilation) / 2;
        if depthwise_separable {
            let depthwise = Conv1dConfig::new(channels, channels, kernel_size)
                .with_groups(channels)
                .with_dilation(dilation)
                .with_padding(PaddingConfig1d::Explicit(padding))
                .init(device);
            let pointwise = Conv1dConfig::new(channels, channels, 1).init(device);
            Self {
                conv1: depthwise,
                pointwise: Some(pointwise),
            }
        } else {
            let conv = Conv1dConfig::new(channels, channels, kernel_size)
                .with_dilation(dilation)
                .with_padding(PaddingConfig1d::Explicit(padding))
                .init(device);
            Self {
                conv1: conv,
                pointwise: None,
            }
        }
    }

    pub fn forward(&self, x: Tensor<B, 3>) -> Tensor<B, 3> {
        let h = self.conv1.forward(x);
        match &self.pointwise {
            Some(pw) => pw.forward(h),
            None => h,
        }
    }
}

/// Shared Feed-Forward Conv Block used by both FastSpeech Acoustic Model and Conformer ASR.
#[derive(Module, Debug)]
pub struct ConvFeedForwardBlock<B: Backend> {
    conv1: AdaptiveConv1d<B>,
    conv2: AdaptiveConv1d<B>,
    norm: LayerNorm<B>,
}

impl<B: Backend> ConvFeedForwardBlock<B> {
    pub fn new(
        dim: usize,
        kernel_size: usize,
        depthwise: bool,
        device: &B::Device,
    ) -> Self {
        Self {
            conv1: AdaptiveConv1d::new(dim, kernel_size, 1, depthwise, device),
            conv2: AdaptiveConv1d::new(dim, kernel_size, 1, depthwise, device),
            norm: LayerNormConfig::new(dim).init(device),
        }
    }

    /// Expects [Batch, Dim, Time]
    pub fn forward(&self, x: Tensor<B, 3>) -> Tensor<B, 3> {
        let residual = x.clone();
        let h = activation::gelu(self.conv1.forward(x));
        let h = self.conv2.forward(h) + residual;
        // LayerNorm operates over last axis: transpose [B, C, T] -> [B, T, C] -> [B, C, T]
        self.norm.forward(h.swap_dims(1, 2)).swap_dims(1, 2)
    }
}
