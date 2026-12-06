//! Demonstrates both native `F16` execution and AMP-style mixed precision
//! (`F32` master weights cast to `F16` for Apple's fused MPSGraph GRU forward +
//! backward, with gradients flowing back into the `F32` master weights).
//!
//! Run with:
//! ```sh
//! cargo run --example f16_and_amp
//! ```

#![forbid(unsafe_code)]

use burn::tensor::{DType, Device, Distribution, FloatDType, Tensor};
use burn_mps_gru::{FusedGruConfig, GruOptions, gru, is_mps_gru_available};

fn main() {
    let device = Device::metal();
    let ad_device = device.clone().autodiff();
    ad_device.seed(123);

    println!(
        "Device: {:?} | MPSGraph fused GRU active: {}",
        ad_device,
        is_mps_gru_available(&ad_device)
    );

    let (batch, seq_len, d_input, d_hidden) = (16, 64, 64, 128);

    // 1. Native F16: configure the device's default float dtype to F16, or pass F16 tensors directly.
    let w_ih_f16 = Tensor::<2>::random(
        [3 * d_hidden, d_input],
        Distribution::Uniform(-0.2, 0.2),
        (&ad_device, DType::F16),
    )
    .require_grad();
    let w_hh_f16 = Tensor::<2>::random(
        [3 * d_hidden, d_hidden],
        Distribution::Uniform(-0.2, 0.2),
        (&ad_device, DType::F16),
    )
    .require_grad();
    let b_ih_f16 = Tensor::<1>::zeros([3 * d_hidden], (&ad_device, DType::F16)).require_grad();
    let b_hh_f16 = Tensor::<1>::zeros([3 * d_hidden], (&ad_device, DType::F16)).require_grad();
    let x_f16 = Tensor::<3>::random(
        [batch, seq_len, d_input],
        Distribution::Uniform(-0.5, 0.5),
        (&ad_device, DType::F16),
    )
    .require_grad();

    let (out_f16, hn_f16) = gru(
        x_f16.clone(),
        w_ih_f16.clone(),
        w_hh_f16.clone(),
        Some(b_ih_f16.clone()),
        Some(b_hh_f16.clone()),
        None,
        GruOptions::default(),
    );
    assert_eq!(out_f16.dtype(), DType::F16);
    assert_eq!(hn_f16.dtype(), DType::F16);
    let grads_f16 = out_f16.clone().sum().backward();
    let grad_w_f16 = w_hh_f16.grad(&grads_f16).expect("f16 grad_w_hh");
    println!(
        "Native F16: out={:?} ({:?}), grad_w_hh={:?} ({:?})",
        out_f16.dims(),
        out_f16.dtype(),
        grad_w_f16.dims(),
        grad_w_f16.dtype()
    );

    // 2. AMP-style mixed precision: F32 master weights on `FusedGru`, cast to F16 for compute.
    //    Autodiff casts gradients back to F32 for the master weights automatically.
    let master_gru = FusedGruConfig::new(d_input, d_hidden).init(&ad_device);
    let x_f32 = Tensor::<3>::random(
        [batch, seq_len, d_input],
        Distribution::Uniform(-0.5, 0.5),
        &ad_device,
    )
    .require_grad();

    let (out_amp, _) = gru(
        x_f32.clone().cast(FloatDType::F16),
        master_gru.weight_ih.val().cast(FloatDType::F16),
        master_gru.weight_hh.val().cast(FloatDType::F16),
        master_gru
            .bias_ih
            .as_ref()
            .map(|b| b.val().cast(FloatDType::F16)),
        master_gru
            .bias_hh
            .as_ref()
            .map(|b| b.val().cast(FloatDType::F16)),
        None,
        GruOptions::default(),
    );
    let loss_f32 = out_amp.cast(FloatDType::F32).powf_scalar(2.0).mean();
    let grads_amp = loss_f32.backward();
    let master_grad = master_gru
        .weight_hh
        .grad(&grads_amp)
        .expect("F32 master weight_hh grad");
    assert_eq!(master_grad.dtype(), DType::F32);
    println!(
        "AMP (F32 master -> F16 MPSGraph -> F32 grad): master_grad={:?} ({:?})",
        master_grad.dims(),
        master_grad.dtype()
    );
}
