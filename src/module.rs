//! Burn `Module` wrappers ([`FusedGru`] and [`FusedBiGru`]) backed by the fused GRU extension.

// Workaround for `burn::config::Config` macro expansion on rustc 1.99+ (rust-clippy#17525).
#![allow(clippy::redundant_field_names)]

use burn::config::Config;
use burn::module::{Content, DisplaySettings, Module, ModuleDisplay, Param};
use burn::nn::{BiGru, Gru, Initializer};
use burn::tensor::{Device, Tensor};

use crate::{GruOptions, bigru, gru};

/// Configuration for [`FusedGru`].
#[allow(clippy::redundant_field_names)]
#[derive(Config, Debug)]
pub struct FusedGruConfig {
    /// Input feature dimension (`I`).
    pub d_input: usize,
    /// Hidden state dimension (`H`).
    pub d_hidden: usize,
    /// Whether to include input and recurrent bias terms.
    #[config(default = true)]
    pub bias: bool,
    /// Whether input/output tensors have shape `[batch, seq_len, features]` (`true`)
    /// or `[seq_len, batch, features]` (`false`).
    #[config(default = true)]
    pub batch_first: bool,
    /// Apply reset gate after the recurrent linear projection (`true`, matching
    /// PyTorch `nn.GRU` and Burn's default `GruConfig`), or before (`false`).
    #[config(default = true)]
    pub reset_after: bool,
    /// Parameter initializer.
    #[config(default = "Initializer::XavierNormal{gain:1.0}")]
    pub initializer: Initializer,
}

/// Fused unidirectional GRU module using packed PyTorch `[r, z, n]` weights.
///
/// On Apple Silicon with Burn's `metal` backend, [`FusedGru::forward`] and its
/// backward pass dispatch directly to Apple's fused `MPSGraph` GRU Metal kernel.
/// On other backends it transparently falls back to the batched-GEMM reference.
#[derive(Module, Debug)]
#[module(custom_display)]
pub struct FusedGru {
    /// Input-to-hidden weights, shape `[3 * d_hidden, d_input]`, gate order `[r, z, n]`.
    pub weight_ih: Param<Tensor<2>>,
    /// Hidden-to-hidden weights, shape `[3 * d_hidden, d_hidden]`, gate order `[r, z, n]`.
    pub weight_hh: Param<Tensor<2>>,
    /// Input-to-hidden biases, shape `[3 * d_hidden]`, gate order `[r, z, n]`.
    pub bias_ih: Option<Param<Tensor<1>>>,
    /// Hidden-to-hidden biases, shape `[3 * d_hidden]`, gate order `[r, z, n]`.
    pub bias_hh: Option<Param<Tensor<1>>>,
    /// Input feature dimension.
    pub d_input: usize,
    /// Hidden state dimension.
    pub d_hidden: usize,
    /// Input/output layout flag (`[B, T, F]` if `true`, `[T, B, F]` if `false`).
    pub batch_first: bool,
    /// Reset-gate placement flag (`true` matches PyTorch `nn.GRU`).
    pub reset_after: bool,
}

impl ModuleDisplay for FusedGru {
    fn custom_settings(&self) -> Option<DisplaySettings> {
        DisplaySettings::new()
            .with_new_line_after_attribute(false)
            .optional()
    }

    fn custom_content(&self, content: Content) -> Option<Content> {
        content
            .add("d_input", &self.d_input)
            .add("d_hidden", &self.d_hidden)
            .add("bias", &self.bias_ih.is_some())
            .add("batch_first", &self.batch_first)
            .add("reset_after", &self.reset_after)
            .optional()
    }
}

impl FusedGruConfig {
    /// Initializes a new [`FusedGru`] module on `device`.
    pub fn init(&self, device: &Device) -> FusedGru {
        let weight_ih = self.initializer.init_with(
            [3 * self.d_hidden, self.d_input],
            Some(self.d_input),
            Some(self.d_hidden),
            device,
        );
        let weight_hh = self.initializer.init_with(
            [3 * self.d_hidden, self.d_hidden],
            Some(self.d_hidden),
            Some(self.d_hidden),
            device,
        );
        let (bias_ih, bias_hh) = if self.bias {
            let b_ih = self.initializer.init_with(
                [3 * self.d_hidden],
                Some(self.d_input),
                Some(self.d_hidden),
                device,
            );
            let b_hh = self.initializer.init_with(
                [3 * self.d_hidden],
                Some(self.d_hidden),
                Some(self.d_hidden),
                device,
            );
            (Some(b_ih), Some(b_hh))
        } else {
            (None, None)
        };

        FusedGru {
            weight_ih,
            weight_hh,
            bias_ih,
            bias_hh,
            d_input: self.d_input,
            d_hidden: self.d_hidden,
            batch_first: self.batch_first,
            reset_after: self.reset_after,
        }
    }
}

impl FusedGru {
    /// Runs the GRU forward pass, returning the full output sequence.
    ///
    /// Matches [`burn::nn::Gru::forward`] when `batch_first == true`.
    pub fn forward(&self, input: Tensor<3>, state: Option<Tensor<2>>) -> Tensor<3> {
        self.forward_with_state(input, state).0
    }

    /// Runs the GRU forward pass, returning `(output, final_hidden_state)`.
    ///
    /// - `input`: `[B, T, I]` if `batch_first`, else `[T, B, I]`
    /// - `state`: optional initial hidden state `[B, H]`
    /// - returns: `(output: [B, T, H] or [T, B, H], h_n: [B, H])`
    pub fn forward_with_state(
        &self,
        input: Tensor<3>,
        state: Option<Tensor<2>>,
    ) -> (Tensor<3>, Tensor<2>) {
        gru(
            input,
            self.weight_ih.val(),
            self.weight_hh.val(),
            self.bias_ih.as_ref().map(|b| b.val()),
            self.bias_hh.as_ref().map(|b| b.val()),
            state,
            GruOptions {
                batch_first: self.batch_first,
                reset_after: self.reset_after,
            },
        )
    }

    /// Creates a [`FusedGru`] by copying and packing the weights of a [`burn::nn::Gru`].
    ///
    /// Note: Burn's `Gru` must use standard Sigmoid/Tanh activations and `clip == None`
    /// for identical numerical semantics.
    pub fn from_burn_gru(gru: &Gru) -> Self {
        let (w_ih, w_hh, b_ih, b_hh) = pack_burn_gru_weights(gru);
        let [_, d_input] = w_ih.dims();
        Self {
            weight_ih: Param::from_tensor(w_ih.detach()),
            weight_hh: Param::from_tensor(w_hh.detach()),
            bias_ih: b_ih.map(|b| Param::from_tensor(b.detach())),
            bias_hh: b_hh.map(|b| Param::from_tensor(b.detach())),
            d_input,
            d_hidden: gru.d_hidden,
            batch_first: true,
            reset_after: gru.reset_after,
        }
    }
}

/// Configuration for [`FusedBiGru`].
#[allow(clippy::redundant_field_names)]
#[derive(Config, Debug)]
pub struct FusedBiGruConfig {
    /// Input feature dimension (`I`).
    pub d_input: usize,
    /// Per-direction hidden state dimension (`H`). Output feature size is `2 * H`.
    pub d_hidden: usize,
    /// Whether to include input and recurrent bias terms.
    #[config(default = true)]
    pub bias: bool,
    /// Whether input/output tensors have shape `[batch, seq_len, features]` (`true`)
    /// or `[seq_len, batch, features]` (`false`).
    #[config(default = true)]
    pub batch_first: bool,
    /// Apply reset gate after the recurrent linear projection (`true`, matching
    /// PyTorch `nn.GRU` and Burn's default `BiGruConfig`), or before (`false`).
    #[config(default = true)]
    pub reset_after: bool,
    /// Parameter initializer.
    #[config(default = "Initializer::XavierNormal{gain:1.0}")]
    pub initializer: Initializer,
}

/// Fused bidirectional GRU module using packed `[2, 3 * H, ...]` weights (`[r, z, n]` order).
#[derive(Module, Debug)]
#[module(custom_display)]
pub struct FusedBiGru {
    /// Input-to-hidden weights, shape `[2, 3 * d_hidden, d_input]`.
    pub weight_ih: Param<Tensor<3>>,
    /// Hidden-to-hidden weights, shape `[2, 3 * d_hidden, d_hidden]`.
    pub weight_hh: Param<Tensor<3>>,
    /// Input-to-hidden biases, shape `[2, 3 * d_hidden]`.
    pub bias_ih: Option<Param<Tensor<2>>>,
    /// Hidden-to-hidden biases, shape `[2, 3 * d_hidden]`.
    pub bias_hh: Option<Param<Tensor<2>>>,
    /// Input feature dimension.
    pub d_input: usize,
    /// Per-direction hidden state dimension.
    pub d_hidden: usize,
    /// Input/output layout flag (`[B, T, 2H]` if `true`, `[T, B, 2H]` if `false`).
    pub batch_first: bool,
    /// Reset-gate placement flag.
    pub reset_after: bool,
}

impl ModuleDisplay for FusedBiGru {
    fn custom_settings(&self) -> Option<DisplaySettings> {
        DisplaySettings::new()
            .with_new_line_after_attribute(false)
            .optional()
    }

    fn custom_content(&self, content: Content) -> Option<Content> {
        content
            .add("d_input", &self.d_input)
            .add("d_hidden", &self.d_hidden)
            .add("bias", &self.bias_ih.is_some())
            .add("batch_first", &self.batch_first)
            .add("reset_after", &self.reset_after)
            .optional()
    }
}

impl FusedBiGruConfig {
    /// Initializes a new [`FusedBiGru`] module on `device`.
    pub fn init(&self, device: &Device) -> FusedBiGru {
        let weight_ih = self.initializer.init_with(
            [2, 3 * self.d_hidden, self.d_input],
            Some(self.d_input),
            Some(self.d_hidden),
            device,
        );
        let weight_hh = self.initializer.init_with(
            [2, 3 * self.d_hidden, self.d_hidden],
            Some(self.d_hidden),
            Some(self.d_hidden),
            device,
        );
        let (bias_ih, bias_hh) = if self.bias {
            let b_ih = self.initializer.init_with(
                [2, 3 * self.d_hidden],
                Some(self.d_input),
                Some(self.d_hidden),
                device,
            );
            let b_hh = self.initializer.init_with(
                [2, 3 * self.d_hidden],
                Some(self.d_hidden),
                Some(self.d_hidden),
                device,
            );
            (Some(b_ih), Some(b_hh))
        } else {
            (None, None)
        };

        FusedBiGru {
            weight_ih,
            weight_hh,
            bias_ih,
            bias_hh,
            d_input: self.d_input,
            d_hidden: self.d_hidden,
            batch_first: self.batch_first,
            reset_after: self.reset_after,
        }
    }
}

impl FusedBiGru {
    /// Runs the bidirectional GRU forward pass, returning `(output, final_hidden_state)`.
    ///
    /// Matches [`burn::nn::BiGru::forward`]:
    /// - `input`: `[B, T, I]` if `batch_first`, else `[T, B, I]`
    /// - `state`: optional `[2, B, H]`
    /// - returns: `(output: [B, T, 2H] or [T, B, 2H], h_n: [2, B, H])`
    pub fn forward(&self, input: Tensor<3>, state: Option<Tensor<3>>) -> (Tensor<3>, Tensor<3>) {
        bigru(
            input,
            self.weight_ih.val(),
            self.weight_hh.val(),
            self.bias_ih.as_ref().map(|b| b.val()),
            self.bias_hh.as_ref().map(|b| b.val()),
            state,
            GruOptions {
                batch_first: self.batch_first,
                reset_after: self.reset_after,
            },
        )
    }

    /// Creates a [`FusedBiGru`] by copying and packing the weights of a [`burn::nn::BiGru`].
    pub fn from_burn_bigru(bigru: &BiGru) -> Self {
        let (w_ih, w_hh, b_ih, b_hh) = pack_burn_bigru_weights(bigru);
        let [_, _, d_input] = w_ih.dims();
        Self {
            weight_ih: Param::from_tensor(w_ih.detach()),
            weight_hh: Param::from_tensor(w_hh.detach()),
            bias_ih: b_ih.map(|b| Param::from_tensor(b.detach())),
            bias_hh: b_hh.map(|b| Param::from_tensor(b.detach())),
            d_input,
            d_hidden: bigru.d_hidden,
            batch_first: bigru.batch_first,
            reset_after: bigru.forward.reset_after,
        }
    }
}

/// Packs a [`burn::nn::Gru`]'s separate gate weights into PyTorch `[r, z, n]` layout
/// (`w_ih: [3H, I]`, `w_hh: [3H, H]`, `b_ih: [3H]`, `b_hh: [3H]`), preserving autodiff.
#[allow(clippy::type_complexity)]
pub(crate) fn pack_burn_gru_weights(
    gru: &Gru,
) -> (Tensor<2>, Tensor<2>, Option<Tensor<1>>, Option<Tensor<1>>) {
    // Burn `Linear` stores weights as `[d_input, d_output]`; transpose to `[d_output, d_input]`.
    let w_ir = gru.reset_gate.input_transform.weight.val().transpose();
    let w_iz = gru.update_gate.input_transform.weight.val().transpose();
    let w_in = gru.new_gate.input_transform.weight.val().transpose();
    let w_ih = Tensor::cat(vec![w_ir, w_iz, w_in], 0);

    let w_hr = gru.reset_gate.hidden_transform.weight.val().transpose();
    let w_hz = gru.update_gate.hidden_transform.weight.val().transpose();
    let w_hn = gru.new_gate.hidden_transform.weight.val().transpose();
    let w_hh = Tensor::cat(vec![w_hr, w_hz, w_hn], 0);

    let b_ih = match (
        &gru.reset_gate.input_transform.bias,
        &gru.update_gate.input_transform.bias,
        &gru.new_gate.input_transform.bias,
    ) {
        (Some(br), Some(bz), Some(bn)) => Some(Tensor::cat(vec![br.val(), bz.val(), bn.val()], 0)),
        _ => None,
    };
    let b_hh = match (
        &gru.reset_gate.hidden_transform.bias,
        &gru.update_gate.hidden_transform.bias,
        &gru.new_gate.hidden_transform.bias,
    ) {
        (Some(br), Some(bz), Some(bn)) => Some(Tensor::cat(vec![br.val(), bz.val(), bn.val()], 0)),
        _ => None,
    };

    (w_ih, w_hh, b_ih, b_hh)
}

#[allow(clippy::type_complexity)]
pub(crate) fn pack_burn_bigru_weights(
    bigru: &BiGru,
) -> (Tensor<3>, Tensor<3>, Option<Tensor<2>>, Option<Tensor<2>>) {
    let (fw_ih, fw_hh, fb_ih, fb_hh) = pack_burn_gru_weights(&bigru.forward);
    let (rw_ih, rw_hh, rb_ih, rb_hh) = pack_burn_gru_weights(&bigru.reverse);

    let w_ih = Tensor::stack(vec![fw_ih, rw_ih], 0);
    let w_hh = Tensor::stack(vec![fw_hh, rw_hh], 0);
    let b_ih = match (fb_ih, rb_ih) {
        (Some(f), Some(r)) => Some(Tensor::stack(vec![f, r], 0)),
        _ => None,
    };
    let b_hh = match (fb_hh, rb_hh) {
        (Some(f), Some(r)) => Some(Tensor::stack(vec![f, r], 0)),
        _ => None,
    };
    (w_ih, w_hh, b_ih, b_hh)
}

/// Runs an existing [`burn::nn::Gru`] through the fused GRU backend extension.
///
/// Autodiff gradients flow back to the original [`burn::nn::Gru`] parameters.
/// Note that Burn's `Gru` must use standard Sigmoid/Tanh activations and `clip == None`.
pub fn run_burn_gru(gru_module: &Gru, input: Tensor<3>, state: Option<Tensor<2>>) -> Tensor<3> {
    assert!(
        gru_module.clip.is_none(),
        "run_burn_gru does not support hidden state clipping"
    );
    let (w_ih, w_hh, b_ih, b_hh) = pack_burn_gru_weights(gru_module);
    gru(
        input,
        w_ih,
        w_hh,
        b_ih,
        b_hh,
        state,
        GruOptions {
            batch_first: true,
            reset_after: gru_module.reset_after,
        },
    )
    .0
}

/// Runs an existing [`burn::nn::BiGru`] through the fused GRU backend extension.
///
/// Autodiff gradients flow back to the original [`burn::nn::BiGru`] parameters.
pub fn run_burn_bigru(
    bigru_module: &BiGru,
    input: Tensor<3>,
    state: Option<Tensor<3>>,
) -> (Tensor<3>, Tensor<3>) {
    assert!(
        bigru_module.forward.clip.is_none() && bigru_module.reverse.clip.is_none(),
        "run_burn_bigru does not support hidden state clipping"
    );
    let (w_ih, w_hh, b_ih, b_hh) = pack_burn_bigru_weights(bigru_module);
    bigru(
        input,
        w_ih,
        w_hh,
        b_ih,
        b_hh,
        state,
        GruOptions {
            batch_first: bigru_module.batch_first,
            reset_after: bigru_module.forward.reset_after,
        },
    )
}
