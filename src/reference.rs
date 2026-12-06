//! Backend-agnostic reference GRU forward and analytical BPTT backward.
//!
//! Used on non-Metal backends (e.g. `Flex`, CUDA, WGPU, CPU) and for edge cases
//! outside `MPSGraph` limits (e.g. zero-length sequences or `F64` tensors).
//!
//! Compared to naive per-timestep linear projections, this implementation
//! precomputes the input projection `X @ W_ih^T + b_ih` in a single batched
//! matrix multiplication across all timesteps, and computes all weight/input
//! gradients in batched GEMMs after the recurrence loop.

use burn::backend::tensor::FloatTensor;
use burn::backend::{Backend, Scalar, TensorMetadata};
use burn::tensor::{Shape, Slice};

use crate::extension::GruBackwardOutput;

fn slice_dim<B: Backend>(
    t: FloatTensor<B>,
    dim: usize,
    start: usize,
    end: usize,
) -> FloatTensor<B> {
    let rank = t.shape().num_dims();
    let mut slices = vec![Slice::full(); rank];
    slices[dim] = Slice::from(start..end);
    B::float_slice(t, &slices)
}

fn squeeze_dim<B: Backend>(t: FloatTensor<B>, dim: usize) -> FloatTensor<B> {
    let mut dims = t.shape().to_vec();
    debug_assert_eq!(dims[dim], 1);
    dims.remove(dim);
    B::float_reshape(t, Shape::from(dims))
}

fn unsqueeze_dim<B: Backend>(t: FloatTensor<B>, dim: usize) -> FloatTensor<B> {
    let mut dims = t.shape().to_vec();
    dims.insert(dim, 1);
    B::float_reshape(t, Shape::from(dims))
}

fn sigmoid<B: Backend>(t: FloatTensor<B>) -> FloatTensor<B> {
    // 1 / (1 + exp(-x))
    let neg_x = B::float_neg(t);
    let denom = B::float_add_scalar(B::float_exp(neg_x), Scalar::Float(1.0));
    B::float_recip(denom)
}

fn one_minus<B: Backend>(t: FloatTensor<B>) -> FloatTensor<B> {
    B::float_add_scalar(B::float_neg(t), Scalar::Float(1.0))
}

/// Forward pass for a single direction; returns `(output_seq: [T, B, H], z_state: [T, B, 3H])`.
#[allow(clippy::too_many_arguments)]
fn gru_dir_forward<B: Backend>(
    x_seq: FloatTensor<B>,
    w_ih: FloatTensor<B>,
    w_hh: FloatTensor<B>,
    b_ih: Option<FloatTensor<B>>,
    b_hh: Option<FloatTensor<B>>,
    h0: FloatTensor<B>,
    reset_after: bool,
    reverse: bool,
    save_z: bool,
) -> (FloatTensor<B>, Option<FloatTensor<B>>) {
    let [seq_len, batch, input_size] = x_seq.shape().dims();
    let hidden = w_hh.shape()[1];
    let device = x_seq.device();
    let dtype = x_seq.dtype().into();

    let z_mult = if reset_after { 4 } else { 3 };
    if seq_len == 0 || batch == 0 {
        let out = B::float_empty(Shape::from([seq_len, batch, hidden]), &device, dtype);
        let z = save_z.then(|| {
            B::float_empty(
                Shape::from([seq_len, batch, z_mult * hidden]),
                &device,
                dtype,
            )
        });
        return (out, z);
    }

    // Batched input projection: [T * B, I] @ [I, 3H] -> [T, B, 3H]
    let x_flat = B::float_reshape(x_seq, Shape::from([seq_len * batch, input_size]));
    let w_ih_t = B::float_transpose(w_ih);
    let mut u_flat = B::float_matmul(x_flat, w_ih_t);
    if let Some(bih) = b_ih {
        let bih_2d = B::float_reshape(bih, Shape::from([1, 3 * hidden]));
        u_flat = B::float_add(u_flat, bih_2d);
    }
    let u_all = B::float_reshape(u_flat, Shape::from([seq_len, batch, 3 * hidden]));

    let w_hh_t = B::float_transpose(w_hh.clone());
    let bhh_2d = b_hh.map(|b| B::float_reshape(b, Shape::from([1, 3 * hidden])));

    let (w_hrz_t, w_hn_t, b_hrz, b_hn) = if !reset_after {
        let w_hrz = slice_dim::<B>(w_hh.clone(), 0, 0, 2 * hidden);
        let w_hn = slice_dim::<B>(w_hh, 0, 2 * hidden, 3 * hidden);
        let (b_rz, b_n) = match bhh_2d.clone() {
            Some(b) => (
                Some(slice_dim::<B>(b.clone(), 1, 0, 2 * hidden)),
                Some(slice_dim::<B>(b, 1, 2 * hidden, 3 * hidden)),
            ),
            None => (None, None),
        };
        (
            Some(B::float_transpose(w_hrz)),
            Some(B::float_transpose(w_hn)),
            b_rz,
            b_n,
        )
    } else {
        (None, None, None, None)
    };

    let mut h_steps: Vec<Option<FloatTensor<B>>> = vec![None; seq_len];
    let mut z_steps: Vec<Option<FloatTensor<B>>> = if save_z {
        vec![None; seq_len]
    } else {
        Vec::new()
    };

    let mut h_prev = h0;
    for step in 0..seq_len {
        let t = if reverse { seq_len - 1 - step } else { step };
        let u_t = squeeze_dim::<B>(slice_dim::<B>(u_all.clone(), 0, t, t + 1), 0);
        let u_r = slice_dim::<B>(u_t.clone(), 1, 0, hidden);
        let u_z = slice_dim::<B>(u_t.clone(), 1, hidden, 2 * hidden);
        let u_n = slice_dim::<B>(u_t, 1, 2 * hidden, 3 * hidden);

        let (r_t, z_t, n_t, v_n_opt) = if reset_after {
            let mut v_t = B::float_matmul(h_prev.clone(), w_hh_t.clone());
            if let Some(ref b) = bhh_2d {
                v_t = B::float_add(v_t, b.clone());
            }
            let v_r = slice_dim::<B>(v_t.clone(), 1, 0, hidden);
            let v_z = slice_dim::<B>(v_t.clone(), 1, hidden, 2 * hidden);
            let v_n = slice_dim::<B>(v_t, 1, 2 * hidden, 3 * hidden);

            let r_t = sigmoid::<B>(B::float_add(u_r, v_r));
            let z_t = sigmoid::<B>(B::float_add(u_z, v_z));
            let n_pre = B::float_add(u_n, B::float_mul(r_t.clone(), v_n.clone()));
            let n_t = B::float_tanh(n_pre);
            (r_t, z_t, n_t, Some(v_n))
        } else {
            let mut v_rz = B::float_matmul(h_prev.clone(), w_hrz_t.as_ref().unwrap().clone());
            if let Some(ref b) = b_hrz {
                v_rz = B::float_add(v_rz, b.clone());
            }
            let v_r = slice_dim::<B>(v_rz.clone(), 1, 0, hidden);
            let v_z = slice_dim::<B>(v_rz, 1, hidden, 2 * hidden);

            let r_t = sigmoid::<B>(B::float_add(u_r, v_r));
            let z_t = sigmoid::<B>(B::float_add(u_z, v_z));

            let rh = B::float_mul(r_t.clone(), h_prev.clone());
            let mut v_n = B::float_matmul(rh, w_hn_t.as_ref().unwrap().clone());
            if let Some(ref b) = b_hn {
                v_n = B::float_add(v_n, b.clone());
            }
            let n_t = B::float_tanh(B::float_add(u_n, v_n));
            (r_t, z_t, n_t, None)
        };

        let h_t = B::float_add(
            B::float_mul(one_minus::<B>(z_t.clone()), n_t.clone()),
            B::float_mul(z_t.clone(), h_prev),
        );

        h_steps[t] = Some(unsqueeze_dim::<B>(h_t.clone(), 0));
        if save_z {
            let gates = match v_n_opt {
                Some(v_n) => B::float_cat(vec![r_t, z_t, n_t, v_n], 1),
                None => B::float_cat(vec![r_t, z_t, n_t], 1),
            };
            z_steps[t] = Some(unsqueeze_dim::<B>(gates, 0));
        }
        h_prev = h_t;
    }

    let out = B::float_cat(h_steps.into_iter().map(Option::unwrap).collect(), 0);
    let z = if save_z {
        Some(B::float_cat(
            z_steps.into_iter().map(Option::unwrap).collect(),
            0,
        ))
    } else {
        None
    };
    (out, z)
}

/// Analytical BPTT backward pass for a single direction.
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn gru_dir_backward<B: Backend>(
    x_seq: FloatTensor<B>,
    w_ih: FloatTensor<B>,
    w_hh: FloatTensor<B>,
    b_hh: Option<FloatTensor<B>>,
    h0: FloatTensor<B>,
    out_fwd_seq: FloatTensor<B>,
    z_seq: FloatTensor<B>,
    grad_out_seq: FloatTensor<B>,
    reset_after: bool,
    has_bias: bool,
    reverse: bool,
) -> (
    FloatTensor<B>,
    FloatTensor<B>,
    FloatTensor<B>,
    FloatTensor<B>,
    FloatTensor<B>,
    FloatTensor<B>,
) {
    let [seq_len, batch, input_size] = x_seq.shape().dims();
    let hidden = w_hh.shape()[1];
    let device = x_seq.device();
    let dtype = x_seq.dtype().into();

    if seq_len == 0 || batch == 0 {
        let zero_x = B::float_zeros(Shape::from([seq_len, batch, input_size]), &device, dtype);
        let zero_wih = B::float_zeros(Shape::from([3 * hidden, input_size]), &device, dtype);
        let zero_whh = B::float_zeros(Shape::from([3 * hidden, hidden]), &device, dtype);
        let zero_b = B::float_zeros(Shape::from([3 * hidden]), &device, dtype);
        let zero_h0 = B::float_zeros(Shape::from([batch, hidden]), &device, dtype);
        return (zero_x, zero_wih, zero_whh, zero_b.clone(), zero_b, zero_h0);
    }

    // Build H_prev aligned by time index `t`:
    // - forward:  H_prev[0] = h0, H_prev[t] = out_fwd[t - 1]
    // - reverse:  H_prev[T - 1] = h0, H_prev[t] = out_fwd[t + 1]
    let h0_3d = unsqueeze_dim::<B>(h0, 0);
    let h_prev_all = if seq_len == 1 {
        h0_3d
    } else if !reverse {
        let body = slice_dim::<B>(out_fwd_seq, 0, 0, seq_len - 1);
        B::float_cat(vec![h0_3d, body], 0)
    } else {
        let body = slice_dim::<B>(out_fwd_seq, 0, 1, seq_len);
        B::float_cat(vec![body, h0_3d], 0)
    };

    let w_hn = slice_dim::<B>(w_hh.clone(), 0, 2 * hidden, 3 * hidden);
    let w_hrz = slice_dim::<B>(w_hh.clone(), 0, 0, 2 * hidden);
    let _ = b_hh;

    let mut d_gates_i_steps: Vec<Option<FloatTensor<B>>> = vec![None; seq_len];
    let mut d_gates_h_steps: Vec<Option<FloatTensor<B>>> = if reset_after {
        vec![None; seq_len]
    } else {
        Vec::new()
    };

    let mut dh_next = B::float_zeros(Shape::from([batch, hidden]), &device, dtype);

    // Traverse in reverse execution order:
    // - forward dir:  t = seq_len - 1 ..= 0
    // - reverse dir:  t = 0 .. seq_len
    for step in 0..seq_len {
        let t = if !reverse { seq_len - 1 - step } else { step };

        let dy_t = squeeze_dim::<B>(slice_dim::<B>(grad_out_seq.clone(), 0, t, t + 1), 0);
        let delta = B::float_add(dy_t, dh_next);

        let h_prev_t = squeeze_dim::<B>(slice_dim::<B>(h_prev_all.clone(), 0, t, t + 1), 0);
        let gates_t = squeeze_dim::<B>(slice_dim::<B>(z_seq.clone(), 0, t, t + 1), 0);
        let r_t = slice_dim::<B>(gates_t.clone(), 1, 0, hidden);
        let z_t = slice_dim::<B>(gates_t.clone(), 1, hidden, 2 * hidden);
        let n_t = slice_dim::<B>(gates_t.clone(), 1, 2 * hidden, 3 * hidden);

        // d_n = delta * (1 - z_t), d_pre_n = d_n * (1 - n_t^2)
        let d_n = B::float_mul(delta.clone(), one_minus::<B>(z_t.clone()));
        let one_minus_n2 = one_minus::<B>(B::float_mul(n_t.clone(), n_t.clone()));
        let d_pre_n = B::float_mul(d_n, one_minus_n2);

        // d_z = delta * (h_prev - n_t), d_pre_z = d_z * z_t * (1 - z_t)
        let d_z = B::float_mul(delta.clone(), B::float_sub(h_prev_t.clone(), n_t));
        let d_pre_z = B::float_mul(d_z, B::float_mul(z_t.clone(), one_minus::<B>(z_t.clone())));

        let dh_from_z = B::float_mul(delta, z_t);

        if reset_after {
            let v_n_t = slice_dim::<B>(gates_t, 1, 3 * hidden, 4 * hidden);
            let d_r = B::float_mul(d_pre_n.clone(), v_n_t);
            let d_pre_r = B::float_mul(d_r, B::float_mul(r_t.clone(), one_minus::<B>(r_t.clone())));
            let d_vn = B::float_mul(d_pre_n.clone(), r_t);

            let dg_i = B::float_cat(vec![d_pre_r.clone(), d_pre_z.clone(), d_pre_n], 1);
            let dg_h = B::float_cat(vec![d_pre_r, d_pre_z, d_vn], 1);

            dh_next = B::float_add(dh_from_z, B::float_matmul(dg_h.clone(), w_hh.clone()));
            d_gates_i_steps[t] = Some(unsqueeze_dim::<B>(dg_i, 0));
            d_gates_h_steps[t] = Some(unsqueeze_dim::<B>(dg_h, 0));
        } else {
            let d_rh = B::float_matmul(d_pre_n.clone(), w_hn.clone());
            let d_r = B::float_mul(d_rh.clone(), h_prev_t);
            let d_pre_r = B::float_mul(d_r, B::float_mul(r_t.clone(), one_minus::<B>(r_t.clone())));

            let dg_rz = B::float_cat(vec![d_pre_r, d_pre_z], 1);
            let dh_from_n = B::float_mul(d_rh, r_t);
            let dh_from_rz = B::float_matmul(dg_rz.clone(), w_hrz.clone());
            dh_next = B::float_add(B::float_add(dh_from_z, dh_from_n), dh_from_rz);

            let dg_i = B::float_cat(vec![dg_rz, d_pre_n], 1);
            d_gates_i_steps[t] = Some(unsqueeze_dim::<B>(dg_i, 0));
        }
    }

    let d_gates_i = B::float_cat(d_gates_i_steps.into_iter().map(Option::unwrap).collect(), 0);
    let dg_i_flat = B::float_reshape(
        d_gates_i.clone(),
        Shape::from([seq_len * batch, 3 * hidden]),
    );
    let x_flat = B::float_reshape(x_seq, Shape::from([seq_len * batch, input_size]));

    let grad_x_flat = B::float_matmul(dg_i_flat.clone(), w_ih);
    let grad_x = B::float_reshape(grad_x_flat, Shape::from([seq_len, batch, input_size]));
    let grad_w_ih = B::float_matmul(B::float_transpose(dg_i_flat.clone()), x_flat);

    let h_prev_flat = B::float_reshape(h_prev_all.clone(), Shape::from([seq_len * batch, hidden]));

    let (grad_w_hh, grad_b_ih, grad_b_hh) = if reset_after {
        let d_gates_h = B::float_cat(d_gates_h_steps.into_iter().map(Option::unwrap).collect(), 0);
        let dg_h_flat = B::float_reshape(d_gates_h, Shape::from([seq_len * batch, 3 * hidden]));
        let grad_w_hh = B::float_matmul(B::float_transpose(dg_h_flat.clone()), h_prev_flat);
        let (gb_ih, gb_hh) = if has_bias {
            let gb_i = squeeze_dim::<B>(B::float_sum_dim(dg_i_flat, 0), 0);
            let gb_h = squeeze_dim::<B>(B::float_sum_dim(dg_h_flat, 0), 0);
            (gb_i, gb_h)
        } else {
            let z = B::float_zeros(Shape::from([3 * hidden]), &device, dtype);
            (z.clone(), z)
        };
        (grad_w_hh, gb_ih, gb_hh)
    } else {
        let dg_rz_flat = slice_dim::<B>(dg_i_flat.clone(), 1, 0, 2 * hidden);
        let dg_n_flat = slice_dim::<B>(dg_i_flat.clone(), 1, 2 * hidden, 3 * hidden);
        let r_all = slice_dim::<B>(z_seq, 2, 0, hidden);
        let rh_flat = B::float_reshape(
            B::float_mul(r_all, h_prev_all),
            Shape::from([seq_len * batch, hidden]),
        );
        let gw_hrz = B::float_matmul(B::float_transpose(dg_rz_flat), h_prev_flat);
        let gw_hn = B::float_matmul(B::float_transpose(dg_n_flat), rh_flat);
        let grad_w_hh = B::float_cat(vec![gw_hrz, gw_hn], 0);
        let (gb_ih, gb_hh) = if has_bias {
            let gb = squeeze_dim::<B>(B::float_sum_dim(dg_i_flat, 0), 0);
            (gb.clone(), gb)
        } else {
            let z = B::float_zeros(Shape::from([3 * hidden]), &device, dtype);
            (z.clone(), z)
        };
        (grad_w_hh, gb_ih, gb_hh)
    };

    (grad_x, grad_w_ih, grad_w_hh, grad_b_ih, grad_b_hh, dh_next)
}

#[allow(clippy::too_many_arguments)]
pub fn gru_forward_ref<B: Backend>(
    x: FloatTensor<B>,
    w_ih: FloatTensor<B>,
    w_hh: FloatTensor<B>,
    b_ih: FloatTensor<B>,
    b_hh: FloatTensor<B>,
    h0: FloatTensor<B>,
    batch_first: bool,
    reset_after: bool,
    bidirectional: bool,
    has_bias: bool,
) -> FloatTensor<B> {
    gru_forward_inner::<B>(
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
        false,
    )
    .0
}

#[allow(clippy::too_many_arguments)]
pub fn gru_forward_train_ref<B: Backend>(
    x: FloatTensor<B>,
    w_ih: FloatTensor<B>,
    w_hh: FloatTensor<B>,
    b_ih: FloatTensor<B>,
    b_hh: FloatTensor<B>,
    h0: FloatTensor<B>,
    batch_first: bool,
    reset_after: bool,
    bidirectional: bool,
    has_bias: bool,
) -> (FloatTensor<B>, FloatTensor<B>) {
    let (out, z) = gru_forward_inner::<B>(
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
        true,
    );
    (out, z.expect("z_state produced in training mode"))
}

#[allow(clippy::too_many_arguments)]
fn gru_forward_inner<B: Backend>(
    x: FloatTensor<B>,
    w_ih: FloatTensor<B>,
    w_hh: FloatTensor<B>,
    b_ih: FloatTensor<B>,
    b_hh: FloatTensor<B>,
    h0: FloatTensor<B>,
    batch_first: bool,
    reset_after: bool,
    bidirectional: bool,
    has_bias: bool,
    save_z: bool,
) -> (FloatTensor<B>, Option<FloatTensor<B>>) {
    let x_seq = if batch_first {
        B::float_swap_dims(x, 0, 1)
    } else {
        x
    };

    let dirs = if bidirectional { 2 } else { 1 };
    let mut outs = Vec::with_capacity(dirs);
    let mut zs = Vec::with_capacity(dirs);

    for d in 0..dirs {
        let w_ih_d = squeeze_dim::<B>(slice_dim::<B>(w_ih.clone(), 0, d, d + 1), 0);
        let w_hh_d = squeeze_dim::<B>(slice_dim::<B>(w_hh.clone(), 0, d, d + 1), 0);
        let h0_d = squeeze_dim::<B>(slice_dim::<B>(h0.clone(), 0, d, d + 1), 0);
        let b_ih_d =
            has_bias.then(|| squeeze_dim::<B>(slice_dim::<B>(b_ih.clone(), 0, d, d + 1), 0));
        let b_hh_d =
            has_bias.then(|| squeeze_dim::<B>(slice_dim::<B>(b_hh.clone(), 0, d, d + 1), 0));

        let (out_d, z_d) = gru_dir_forward::<B>(
            x_seq.clone(),
            w_ih_d,
            w_hh_d,
            b_ih_d,
            b_hh_d,
            h0_d,
            reset_after,
            d == 1,
            save_z,
        );
        outs.push(out_d);
        if let Some(z) = z_d {
            zs.push(z);
        }
    }

    let out_seq = if dirs == 1 {
        outs.pop().unwrap()
    } else {
        B::float_cat(outs, 2)
    };
    let output = if batch_first {
        B::float_swap_dims(out_seq, 0, 1)
    } else {
        out_seq
    };
    let z_state = if save_z {
        Some(if dirs == 1 {
            zs.pop().unwrap()
        } else {
            B::float_cat(zs, 2)
        })
    } else {
        None
    };

    (output, z_state)
}

#[allow(clippy::too_many_arguments)]
pub fn gru_backward_ref<B: Backend>(
    x: FloatTensor<B>,
    w_ih: FloatTensor<B>,
    w_hh: FloatTensor<B>,
    _b_ih: FloatTensor<B>,
    b_hh: FloatTensor<B>,
    h0: FloatTensor<B>,
    output_fwd: FloatTensor<B>,
    z_state: FloatTensor<B>,
    grad_output: FloatTensor<B>,
    batch_first: bool,
    reset_after: bool,
    bidirectional: bool,
    has_bias: bool,
) -> GruBackwardOutput<B> {
    let x_seq = if batch_first {
        B::float_swap_dims(x, 0, 1)
    } else {
        x
    };
    let out_fwd_seq = if batch_first {
        B::float_swap_dims(output_fwd, 0, 1)
    } else {
        output_fwd
    };
    let grad_out_seq = if batch_first {
        B::float_swap_dims(grad_output, 0, 1)
    } else {
        grad_output
    };

    let dirs = if bidirectional { 2 } else { 1 };
    let hidden = w_hh.shape()[2];
    let z_mult = if reset_after { 4 } else { 3 };

    let mut grad_x_acc: Option<FloatTensor<B>> = None;
    let mut grad_w_ih_dirs = Vec::with_capacity(dirs);
    let mut grad_w_hh_dirs = Vec::with_capacity(dirs);
    let mut grad_b_ih_dirs = Vec::with_capacity(dirs);
    let mut grad_b_hh_dirs = Vec::with_capacity(dirs);
    let mut grad_h0_dirs = Vec::with_capacity(dirs);

    for d in 0..dirs {
        let w_ih_d = squeeze_dim::<B>(slice_dim::<B>(w_ih.clone(), 0, d, d + 1), 0);
        let w_hh_d = squeeze_dim::<B>(slice_dim::<B>(w_hh.clone(), 0, d, d + 1), 0);
        let b_hh_d =
            has_bias.then(|| squeeze_dim::<B>(slice_dim::<B>(b_hh.clone(), 0, d, d + 1), 0));
        let h0_d = squeeze_dim::<B>(slice_dim::<B>(h0.clone(), 0, d, d + 1), 0);
        let out_d = slice_dim::<B>(out_fwd_seq.clone(), 2, d * hidden, (d + 1) * hidden);
        let z_d = slice_dim::<B>(
            z_state.clone(),
            2,
            d * z_mult * hidden,
            (d + 1) * z_mult * hidden,
        );
        let dy_d = slice_dim::<B>(grad_out_seq.clone(), 2, d * hidden, (d + 1) * hidden);

        let (gx, gw_ih, gw_hh, gb_ih, gb_hh, gh0) = gru_dir_backward::<B>(
            x_seq.clone(),
            w_ih_d,
            w_hh_d,
            b_hh_d,
            h0_d,
            out_d,
            z_d,
            dy_d,
            reset_after,
            has_bias,
            d == 1,
        );

        grad_x_acc = Some(match grad_x_acc {
            Some(prev) => B::float_add(prev, gx),
            None => gx,
        });
        grad_w_ih_dirs.push(unsqueeze_dim::<B>(gw_ih, 0));
        grad_w_hh_dirs.push(unsqueeze_dim::<B>(gw_hh, 0));
        grad_b_ih_dirs.push(unsqueeze_dim::<B>(gb_ih, 0));
        grad_b_hh_dirs.push(unsqueeze_dim::<B>(gb_hh, 0));
        grad_h0_dirs.push(unsqueeze_dim::<B>(gh0, 0));
    }

    let grad_x_seq = grad_x_acc.unwrap();
    let grad_x = if batch_first {
        B::float_swap_dims(grad_x_seq, 0, 1)
    } else {
        grad_x_seq
    };

    GruBackwardOutput {
        grad_x,
        grad_w_ih: B::float_cat(grad_w_ih_dirs, 0),
        grad_w_hh: B::float_cat(grad_w_hh_dirs, 0),
        grad_b_ih: B::float_cat(grad_b_ih_dirs, 0),
        grad_b_hh: B::float_cat(grad_b_hh_dirs, 0),
        grad_h0: B::float_cat(grad_h0_dirs, 0),
    }
}
