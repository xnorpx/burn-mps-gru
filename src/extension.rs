//! Burn `#[backend_extension]` trait and concrete backend implementations.

#[cfg(feature = "fusion")]
use burn::backend::fusion::custom::TensorSpec;
use burn::backend::{Backend, ExtensionType, backend_extension, tensor::FloatTensor};
#[cfg(feature = "fusion")]
use burn::tensor::Shape;

/// Gradients produced by [`GruBackend::gru_backward`].
#[derive(ExtensionType)]
#[extension_type(fusion: cfg(feature = "fusion"))]
pub struct GruBackwardOutput<B: Backend> {
    /// Gradient with respect to `x`, matching `x`'s shape.
    pub grad_x: FloatTensor<B>,
    /// Gradient with respect to `w_ih`, shape `[D, 3 * H, I]`.
    pub grad_w_ih: FloatTensor<B>,
    /// Gradient with respect to `w_hh`, shape `[D, 3 * H, H]`.
    pub grad_w_hh: FloatTensor<B>,
    /// Gradient with respect to `b_ih`, shape `[D, 3 * H]`.
    pub grad_b_ih: FloatTensor<B>,
    /// Gradient with respect to `b_hh`, shape `[D, 3 * H]`.
    pub grad_b_hh: FloatTensor<B>,
    /// Gradient with respect to `h0`, shape `[D, B, H]`.
    pub grad_h0: FloatTensor<B>,
}

/// Low-level Burn backend extension trait for fused GRU execution.
///
/// Tensor shapes follow packed PyTorch `[r, z, n]` gate order with a leading
/// direction axis `D = if bidirectional { 2 } else { 1 }`:
///
/// - `x`: `[B, T, I]` if `batch_first`, else `[T, B, I]`
/// - `w_ih`: `[D, 3 * H, I]`
/// - `w_hh`: `[D, 3 * H, H]`
/// - `b_ih`: `[D, 3 * H]` (ignored when `!has_bias`)
/// - `b_hh`: `[D, 3 * H]` (ignored when `!has_bias`)
/// - `h0`: `[D, B, H]`
#[backend_extension(
    Autodiff: cfg(feature = "autodiff"),
    Cube: cfg(feature = "cubecl"),
    Fusion: cfg(feature = "fusion"),
    Flex: cfg(feature = "flex"),
)]
pub trait GruBackend: Backend {
    /// Forward GRU pass (inference; does not allocate backward training state).
    #[allow(clippy::too_many_arguments)]
    #[fusion(
        dtype = x,
        shape = gru_output_shape(x, w_hh, batch_first, bidirectional)
    )]
    fn gru_forward(
        x: FloatTensor<Self>,
        w_ih: FloatTensor<Self>,
        w_hh: FloatTensor<Self>,
        b_ih: FloatTensor<Self>,
        b_hh: FloatTensor<Self>,
        h0: FloatTensor<Self>,
        batch_first: bool,
        reset_after: bool,
        bidirectional: bool,
        has_bias: bool,
    ) -> FloatTensor<Self>;

    /// Forward GRU pass returning `(output, z_state)` for [`Self::gru_backward`].
    #[allow(clippy::too_many_arguments)]
    #[fusion(meta = gru_train_meta)]
    fn gru_forward_train(
        x: FloatTensor<Self>,
        w_ih: FloatTensor<Self>,
        w_hh: FloatTensor<Self>,
        b_ih: FloatTensor<Self>,
        b_hh: FloatTensor<Self>,
        h0: FloatTensor<Self>,
        batch_first: bool,
        reset_after: bool,
        bidirectional: bool,
        has_bias: bool,
    ) -> (FloatTensor<Self>, FloatTensor<Self>);

    /// Backward GRU pass producing gradients for `x`, weights, biases, and `h0`.
    #[allow(clippy::too_many_arguments)]
    #[fusion(meta = gru_backward_meta)]
    fn gru_backward(
        x: FloatTensor<Self>,
        w_ih: FloatTensor<Self>,
        w_hh: FloatTensor<Self>,
        b_ih: FloatTensor<Self>,
        b_hh: FloatTensor<Self>,
        h0: FloatTensor<Self>,
        output: FloatTensor<Self>,
        z_state: FloatTensor<Self>,
        grad_output: FloatTensor<Self>,
        batch_first: bool,
        reset_after: bool,
        bidirectional: bool,
        has_bias: bool,
    ) -> GruBackwardOutput<Self>;
}

#[cfg(feature = "fusion")]
fn gru_output_shape(x: &Shape, w_hh: &Shape, _batch_first: &bool, bidirectional: &bool) -> Shape {
    let dirs = if *bidirectional { 2 } else { 1 };
    let hidden = w_hh[2];
    Shape::from([x[0], x[1], dirs * hidden])
}

#[cfg(feature = "fusion")]
#[allow(clippy::too_many_arguments)]
fn gru_train_meta(
    x: &TensorSpec,
    _w_ih: &TensorSpec,
    w_hh: &TensorSpec,
    _b_ih: &TensorSpec,
    _b_hh: &TensorSpec,
    _h0: &TensorSpec,
    batch_first: &bool,
    reset_after: &bool,
    bidirectional: &bool,
    _has_bias: &bool,
) -> (TensorSpec, TensorSpec) {
    let dirs = if *bidirectional { 2 } else { 1 };
    let hidden = w_hh.shape[2];
    let z_mult = if *reset_after { 4 } else { 3 };
    let (batch, seq_len) = if *batch_first {
        (x.shape[0], x.shape[1])
    } else {
        (x.shape[1], x.shape[0])
    };
    let out_shape = if *batch_first {
        Shape::from([batch, seq_len, dirs * hidden])
    } else {
        Shape::from([seq_len, batch, dirs * hidden])
    };
    let z_shape = Shape::from([seq_len, batch, dirs * z_mult * hidden]);
    (
        TensorSpec::new(out_shape, x.dtype),
        TensorSpec::new(z_shape, x.dtype),
    )
}

#[cfg(feature = "fusion")]
#[allow(clippy::too_many_arguments)]
fn gru_backward_meta(
    x: &TensorSpec,
    w_ih: &TensorSpec,
    w_hh: &TensorSpec,
    b_ih: &TensorSpec,
    b_hh: &TensorSpec,
    h0: &TensorSpec,
    _output: &TensorSpec,
    _z_state: &TensorSpec,
    _grad_output: &TensorSpec,
    _batch_first: &bool,
    _reset_after: &bool,
    _bidirectional: &bool,
    _has_bias: &bool,
) -> GruBackwardOutputMetadata {
    GruBackwardOutputMetadata {
        grad_x: x.clone(),
        grad_w_ih: w_ih.clone(),
        grad_w_hh: w_hh.clone(),
        grad_b_ih: b_ih.clone(),
        grad_b_hh: b_hh.clone(),
        grad_h0: h0.clone(),
    }
}

#[cfg(feature = "cubecl")]
impl GruBackend for burn_cubecl::CubeBackend {
    fn gru_forward(
        x: FloatTensor<Self>,
        w_ih: FloatTensor<Self>,
        w_hh: FloatTensor<Self>,
        b_ih: FloatTensor<Self>,
        b_hh: FloatTensor<Self>,
        h0: FloatTensor<Self>,
        batch_first: bool,
        reset_after: bool,
        bidirectional: bool,
        has_bias: bool,
    ) -> FloatTensor<Self> {
        #[cfg(all(feature = "metal", target_vendor = "apple"))]
        if let Some((out, _)) = crate::mps::try_mps_gru_forward(
            &x,
            &w_ih,
            &w_hh,
            &b_ih,
            &b_hh,
            &h0,
            batch_first,
            reset_after,
            bidirectional,
            has_bias,
            false,
        ) {
            return out;
        }

        crate::reference::gru_forward_ref::<Self>(
            x,
            w_ih,
            w_hh,
            b_ih,
            b_hh,
            h0,
            batch_first,
            reset_after,
            bidirectional,
            has_bias,
        )
    }

    fn gru_forward_train(
        x: FloatTensor<Self>,
        w_ih: FloatTensor<Self>,
        w_hh: FloatTensor<Self>,
        b_ih: FloatTensor<Self>,
        b_hh: FloatTensor<Self>,
        h0: FloatTensor<Self>,
        batch_first: bool,
        reset_after: bool,
        bidirectional: bool,
        has_bias: bool,
    ) -> (FloatTensor<Self>, FloatTensor<Self>) {
        #[cfg(all(feature = "metal", target_vendor = "apple"))]
        if let Some((out, Some(z_state))) = crate::mps::try_mps_gru_forward(
            &x,
            &w_ih,
            &w_hh,
            &b_ih,
            &b_hh,
            &h0,
            batch_first,
            reset_after,
            bidirectional,
            has_bias,
            true,
        ) {
            return (out, z_state);
        }

        crate::reference::gru_forward_train_ref::<Self>(
            x,
            w_ih,
            w_hh,
            b_ih,
            b_hh,
            h0,
            batch_first,
            reset_after,
            bidirectional,
            has_bias,
        )
    }

    fn gru_backward(
        x: FloatTensor<Self>,
        w_ih: FloatTensor<Self>,
        w_hh: FloatTensor<Self>,
        b_ih: FloatTensor<Self>,
        b_hh: FloatTensor<Self>,
        h0: FloatTensor<Self>,
        output: FloatTensor<Self>,
        z_state: FloatTensor<Self>,
        grad_output: FloatTensor<Self>,
        batch_first: bool,
        reset_after: bool,
        bidirectional: bool,
        has_bias: bool,
    ) -> GruBackwardOutput<Self> {
        #[cfg(all(feature = "metal", target_vendor = "apple"))]
        if let Some((grad_x, grad_w_ih, grad_w_hh, grad_b_ih, grad_b_hh, grad_h0)) =
            crate::mps::try_mps_gru_backward(
                &x,
                &w_ih,
                &w_hh,
                &b_ih,
                &b_hh,
                &h0,
                &output,
                &z_state,
                &grad_output,
                batch_first,
                reset_after,
                bidirectional,
                has_bias,
            )
        {
            return GruBackwardOutput {
                grad_x,
                grad_w_ih,
                grad_w_hh,
                grad_b_ih,
                grad_b_hh,
                grad_h0,
            };
        }

        crate::reference::gru_backward_ref::<Self>(
            x,
            w_ih,
            w_hh,
            b_ih,
            b_hh,
            h0,
            output,
            z_state,
            grad_output,
            batch_first,
            reset_after,
            bidirectional,
            has_bias,
        )
    }
}

#[cfg(feature = "flex")]
impl GruBackend for burn::backend::Flex {
    fn gru_forward(
        x: FloatTensor<Self>,
        w_ih: FloatTensor<Self>,
        w_hh: FloatTensor<Self>,
        b_ih: FloatTensor<Self>,
        b_hh: FloatTensor<Self>,
        h0: FloatTensor<Self>,
        batch_first: bool,
        reset_after: bool,
        bidirectional: bool,
        has_bias: bool,
    ) -> FloatTensor<Self> {
        crate::reference::gru_forward_ref::<Self>(
            x,
            w_ih,
            w_hh,
            b_ih,
            b_hh,
            h0,
            batch_first,
            reset_after,
            bidirectional,
            has_bias,
        )
    }

    fn gru_forward_train(
        x: FloatTensor<Self>,
        w_ih: FloatTensor<Self>,
        w_hh: FloatTensor<Self>,
        b_ih: FloatTensor<Self>,
        b_hh: FloatTensor<Self>,
        h0: FloatTensor<Self>,
        batch_first: bool,
        reset_after: bool,
        bidirectional: bool,
        has_bias: bool,
    ) -> (FloatTensor<Self>, FloatTensor<Self>) {
        crate::reference::gru_forward_train_ref::<Self>(
            x,
            w_ih,
            w_hh,
            b_ih,
            b_hh,
            h0,
            batch_first,
            reset_after,
            bidirectional,
            has_bias,
        )
    }

    fn gru_backward(
        x: FloatTensor<Self>,
        w_ih: FloatTensor<Self>,
        w_hh: FloatTensor<Self>,
        b_ih: FloatTensor<Self>,
        b_hh: FloatTensor<Self>,
        h0: FloatTensor<Self>,
        output: FloatTensor<Self>,
        z_state: FloatTensor<Self>,
        grad_output: FloatTensor<Self>,
        batch_first: bool,
        reset_after: bool,
        bidirectional: bool,
        has_bias: bool,
    ) -> GruBackwardOutput<Self> {
        crate::reference::gru_backward_ref::<Self>(
            x,
            w_ih,
            w_hh,
            b_ih,
            b_hh,
            h0,
            output,
            z_state,
            grad_output,
            batch_first,
            reset_after,
            bidirectional,
            has_bias,
        )
    }
}
