//! Apple `MPSGraph` fused GRU backend extension for [Burn](https://burn.dev).
//!
//! On Apple Silicon using Burn's native `metal` backend (`Device::metal()`),
//! forward and backward passes dispatch to Apple's fused `MPSGraph` GRU Metal
//! kernel (`GRUWithSourceTensor` / `GRUGradientsWithSourceTensor`) with zero
//! host copies of tensor data. On non-Metal backends (such as `Flex`, CUDA,
//! WGPU, or CPU), operations transparently fall back to a batched-input-GEMM
//! reference implementation with analytical BPTT backward.
//!
//! All `unsafe` Objective-C / Metal interop is encapsulated inside this crate;
//! the entire public API is safe Rust and compatible with `#![forbid(unsafe_code)]`
//! downstream crates.

#![warn(missing_docs)]

#[cfg(feature = "autodiff")]
mod autodiff;
mod extension;
mod module;
#[cfg(all(feature = "metal", target_vendor = "apple"))]
mod mps;
mod reference;

use burn::backend::Dispatch;
use burn::tensor::{Device, Tensor};

pub use extension::{GruBackend, GruBackwardOutput};
pub use module::{
    FusedBiGru, FusedBiGruConfig, FusedGru, FusedGruConfig, run_burn_bigru, run_burn_gru,
};

/// Options controlling GRU layout and recurrence semantics.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GruOptions {
    /// If `true`, input/output shape is `[batch, seq_len, features]`.
    /// If `false`, input/output shape is `[seq_len, batch, features]`.
    pub batch_first: bool,
    /// If `true` (default, matching PyTorch `nn.GRU` and Burn `Gru`), the reset gate
    /// is applied after the recurrent linear transform: `n_t = tanh(W_in x_t + b_in + r_t * (W_hn h_{t-1} + b_hn))`.
    /// If `false`, it is applied before: `n_t = tanh(W_in x_t + b_in + W_hn (r_t * h_{t-1}) + b_hn)`.
    pub reset_after: bool,
}

impl Default for GruOptions {
    fn default() -> Self {
        Self {
            batch_first: true,
            reset_after: true,
        }
    }
}

/// Returns `true` if `device` will execute GRU layers via Apple's native fused `MPSGraph` kernel.
///
/// Note: `MPSGraph` supports `F32`, `F16`, and `BF16` tensors on macOS 13+ with
/// Burn's native `metal` backend (`Device::metal()`). Non-Metal devices (including
/// `wgpu-msl`) use the pure-Burn fallback.
pub fn is_mps_gru_available(device: &Device) -> bool {
    #[cfg(all(feature = "metal", target_vendor = "apple"))]
    {
        use burn::backend::DispatchDevice;
        match device.as_dispatch() {
            DispatchDevice::Cube(cube_dev) => mps::is_metal_mps_device(cube_dev),
            #[cfg(feature = "autodiff")]
            DispatchDevice::Autodiff(inner) => match &**inner {
                DispatchDevice::Cube(cube_dev) => mps::is_metal_mps_device(cube_dev),
                #[allow(unreachable_patterns)]
                _ => false,
            },
            #[allow(unreachable_patterns)]
            _ => false,
        }
    }
    #[cfg(not(all(feature = "metal", target_vendor = "apple")))]
    {
        let _ = device;
        false
    }
}

/// Fused unidirectional GRU forward pass with full autodiff support.
///
/// # Shapes
/// - `input`: `[B, T, I]` if `options.batch_first`, else `[T, B, I]`
/// - `weight_ih`: `[3 * H, I]` (gate order `[r, z, n]`, matching PyTorch `nn.GRU`)
/// - `weight_hh`: `[3 * H, H]` (gate order `[r, z, n]`)
/// - `bias_ih`: optional `[3 * H]`
/// - `bias_hh`: optional `[3 * H]`
/// - `state`: optional initial hidden state `[B, H]` (defaults to zeros)
///
/// # Returns
/// `(output, h_n)` where `output` has shape `[B, T, H]` (or `[T, B, H]`) and
/// `h_n` has shape `[B, H]`.
#[allow(clippy::too_many_arguments)]
pub fn gru(
    input: Tensor<3>,
    weight_ih: Tensor<2>,
    weight_hh: Tensor<2>,
    bias_ih: Option<Tensor<1>>,
    bias_hh: Option<Tensor<1>>,
    state: Option<Tensor<2>>,
    options: GruOptions,
) -> (Tensor<3>, Tensor<2>) {
    let device = input.device();
    let dtype = input.dtype();
    let [d0, d1, input_size] = input.dims();
    let (batch, seq_len) = if options.batch_first {
        (d0, d1)
    } else {
        (d1, d0)
    };
    let [three_h_ih, w_in] = weight_ih.dims();
    let [three_h_hh, hidden] = weight_hh.dims();
    assert_eq!(
        three_h_hh,
        3 * hidden,
        "gru: weight_hh must have shape [3 * H, H], got [{three_h_hh}, {hidden}]"
    );
    assert_eq!(
        three_h_ih,
        3 * hidden,
        "gru: weight_ih first dim must be 3 * H ({}), got {three_h_ih}",
        3 * hidden
    );
    assert_eq!(
        w_in, input_size,
        "gru: weight_ih second dim ({w_in}) must match input feature dim ({input_size})"
    );

    assert_eq!(
        weight_ih.dtype(),
        dtype,
        "gru: weight_ih dtype ({:?}) must match input dtype ({dtype:?})",
        weight_ih.dtype()
    );
    assert_eq!(
        weight_hh.dtype(),
        dtype,
        "gru: weight_hh dtype ({:?}) must match input dtype ({dtype:?})",
        weight_hh.dtype()
    );

    let w_ih = weight_ih.unsqueeze_dim::<3>(0);
    let w_hh = weight_hh.unsqueeze_dim::<3>(0);
    let (has_bias, b_ih, b_hh) = match (bias_ih, bias_hh) {
        (Some(bih), Some(bhh)) => {
            assert_eq!(
                bih.dtype(),
                dtype,
                "gru: bias_ih dtype ({:?}) must match input dtype ({dtype:?})",
                bih.dtype()
            );
            assert_eq!(
                bhh.dtype(),
                dtype,
                "gru: bias_hh dtype ({:?}) must match input dtype ({dtype:?})",
                bhh.dtype()
            );
            assert_eq!(
                bih.dims(),
                [3 * hidden],
                "gru: bias_ih must have shape [{}], got {:?}",
                3 * hidden,
                bih.dims()
            );
            assert_eq!(
                bhh.dims(),
                [3 * hidden],
                "gru: bias_hh must have shape [{}], got {:?}",
                3 * hidden,
                bhh.dims()
            );
            (true, bih.unsqueeze_dim::<2>(0), bhh.unsqueeze_dim::<2>(0))
        }
        (None, None) => {
            let z = Tensor::zeros([1, 3 * hidden], (&device, dtype));
            (false, z.clone(), z)
        }
        _ => panic!("gru: bias_ih and bias_hh must either both be Some or both be None"),
    };

    let h0 = match state {
        Some(h) => {
            assert_eq!(
                h.dtype(),
                dtype,
                "gru: state dtype ({:?}) must match input dtype ({dtype:?})",
                h.dtype()
            );
            assert_eq!(
                h.dims(),
                [batch, hidden],
                "gru: initial state must have shape [{batch}, {hidden}], got {:?}",
                h.dims()
            );
            h.unsqueeze_dim::<3>(0)
        }
        None => Tensor::zeros([1, batch, hidden], (&device, dtype)),
    };

    let output = Tensor::<3>::from_dispatch(Dispatch::gru_forward(
        input.into_dispatch(),
        w_ih.into_dispatch(),
        w_hh.into_dispatch(),
        b_ih.into_dispatch(),
        b_hh.into_dispatch(),
        h0.clone().into_dispatch(),
        options.batch_first,
        options.reset_after,
        false,
        has_bias,
    ));

    let h_n = if seq_len == 0 {
        h0.squeeze_dim::<2>(0)
    } else if options.batch_first {
        output
            .clone()
            .slice([0..batch, (seq_len - 1)..seq_len, 0..hidden])
            .squeeze_dim::<2>(1)
    } else {
        output
            .clone()
            .slice([(seq_len - 1)..seq_len, 0..batch, 0..hidden])
            .squeeze_dim::<2>(0)
    };

    (output, h_n)
}

/// Fused bidirectional GRU forward pass with full autodiff support.
///
/// # Shapes
/// - `input`: `[B, T, I]` if `options.batch_first`, else `[T, B, I]`
/// - `weight_ih`: `[2, 3 * H, I]` (direction 0 = forward, 1 = reverse; gates `[r, z, n]`)
/// - `weight_hh`: `[2, 3 * H, H]`
/// - `bias_ih`: optional `[2, 3 * H]`
/// - `bias_hh`: optional `[2, 3 * H]`
/// - `state`: optional initial hidden state `[2, B, H]` (defaults to zeros)
///
/// # Returns
/// `(output, h_n)` where `output` has shape `[B, T, 2 * H]` (or `[T, B, 2 * H]`)
/// and `h_n` has shape `[2, B, H]`.
#[allow(clippy::too_many_arguments)]
pub fn bigru(
    input: Tensor<3>,
    weight_ih: Tensor<3>,
    weight_hh: Tensor<3>,
    bias_ih: Option<Tensor<2>>,
    bias_hh: Option<Tensor<2>>,
    state: Option<Tensor<3>>,
    options: GruOptions,
) -> (Tensor<3>, Tensor<3>) {
    let device = input.device();
    let dtype = input.dtype();
    let [d0, d1, input_size] = input.dims();
    let (batch, seq_len) = if options.batch_first {
        (d0, d1)
    } else {
        (d1, d0)
    };
    let [dirs_ih, three_h_ih, w_in] = weight_ih.dims();
    let [dirs_hh, three_h_hh, hidden] = weight_hh.dims();
    assert_eq!(
        dirs_ih, 2,
        "bigru: weight_ih first dim must be 2, got {dirs_ih}"
    );
    assert_eq!(
        dirs_hh, 2,
        "bigru: weight_hh first dim must be 2, got {dirs_hh}"
    );
    assert_eq!(
        three_h_hh,
        3 * hidden,
        "bigru: weight_hh must have shape [2, 3 * H, H], got [2, {three_h_hh}, {hidden}]"
    );
    assert_eq!(
        three_h_ih,
        3 * hidden,
        "bigru: weight_ih second dim must be 3 * H ({}), got {three_h_ih}",
        3 * hidden
    );
    assert_eq!(
        w_in, input_size,
        "bigru: weight_ih third dim ({w_in}) must match input feature dim ({input_size})"
    );

    assert_eq!(
        weight_ih.dtype(),
        dtype,
        "bigru: weight_ih dtype ({:?}) must match input dtype ({dtype:?})",
        weight_ih.dtype()
    );
    assert_eq!(
        weight_hh.dtype(),
        dtype,
        "bigru: weight_hh dtype ({:?}) must match input dtype ({dtype:?})",
        weight_hh.dtype()
    );

    let (has_bias, b_ih, b_hh) = match (bias_ih, bias_hh) {
        (Some(bih), Some(bhh)) => {
            assert_eq!(
                bih.dtype(),
                dtype,
                "bigru: bias_ih dtype ({:?}) must match input dtype ({dtype:?})",
                bih.dtype()
            );
            assert_eq!(
                bhh.dtype(),
                dtype,
                "bigru: bias_hh dtype ({:?}) must match input dtype ({dtype:?})",
                bhh.dtype()
            );
            assert_eq!(
                bih.dims(),
                [2, 3 * hidden],
                "bigru: bias_ih must have shape [2, {}], got {:?}",
                3 * hidden,
                bih.dims()
            );
            assert_eq!(
                bhh.dims(),
                [2, 3 * hidden],
                "bigru: bias_hh must have shape [2, {}], got {:?}",
                3 * hidden,
                bhh.dims()
            );
            (true, bih, bhh)
        }
        (None, None) => {
            let z = Tensor::zeros([2, 3 * hidden], (&device, dtype));
            (false, z.clone(), z)
        }
        _ => panic!("bigru: bias_ih and bias_hh must either both be Some or both be None"),
    };

    let h0 = match state {
        Some(h) => {
            assert_eq!(
                h.dtype(),
                dtype,
                "bigru: state dtype ({:?}) must match input dtype ({dtype:?})",
                h.dtype()
            );
            assert_eq!(
                h.dims(),
                [2, batch, hidden],
                "bigru: initial state must have shape [2, {batch}, {hidden}], got {:?}",
                h.dims()
            );
            h
        }
        None => Tensor::zeros([2, batch, hidden], (&device, dtype)),
    };

    let output = Tensor::<3>::from_dispatch(Dispatch::gru_forward(
        input.into_dispatch(),
        weight_ih.into_dispatch(),
        weight_hh.into_dispatch(),
        b_ih.into_dispatch(),
        b_hh.into_dispatch(),
        h0.clone().into_dispatch(),
        options.batch_first,
        options.reset_after,
        true,
        has_bias,
    ));

    let h_n = if seq_len == 0 {
        h0
    } else if options.batch_first {
        let h_fwd = output
            .clone()
            .slice([0..batch, (seq_len - 1)..seq_len, 0..hidden])
            .squeeze_dim::<2>(1);
        let h_rev = output
            .clone()
            .slice([0..batch, 0..1, hidden..(2 * hidden)])
            .squeeze_dim::<2>(1);
        Tensor::stack(vec![h_fwd, h_rev], 0)
    } else {
        let h_fwd = output
            .clone()
            .slice([(seq_len - 1)..seq_len, 0..batch, 0..hidden])
            .squeeze_dim::<2>(0);
        let h_rev = output
            .clone()
            .slice([0..1, 0..batch, hidden..(2 * hidden)])
            .squeeze_dim::<2>(0);
        Tensor::stack(vec![h_fwd, h_rev], 0)
    };

    (output, h_n)
}
