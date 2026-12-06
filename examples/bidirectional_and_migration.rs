//! Demonstrates bidirectional `FusedBiGru` and migrating existing `burn::nn::Gru`
//! and `burn::nn::BiGru` models onto Apple's fused MPSGraph GRU kernel.
//!
//! Run with:
//! ```sh
//! cargo run --example bidirectional_and_migration
//! ```

#![forbid(unsafe_code)]

use burn::nn::{BiGruConfig, GruConfig};
use burn::tensor::{Device, Distribution, Tensor};
use burn_mps_gru::{
    FusedBiGru, FusedBiGruConfig, FusedGru, is_mps_gru_available, run_burn_bigru, run_burn_gru,
};

fn max_diff(a: Tensor<3>, b: Tensor<3>) -> f32 {
    (a - b).abs().max().into_data().as_slice::<f32>().unwrap()[0]
}

fn main() {
    let device = Device::metal();
    let ad_device = device.clone().autodiff();
    device.seed(7);

    println!(
        "Device: {:?} | MPSGraph fused GRU active: {}",
        device,
        is_mps_gru_available(&device)
    );

    let (batch, seq_len, d_input, d_hidden) = (4, 24, 16, 32);
    let x = Tensor::<3>::random(
        [batch, seq_len, d_input],
        Distribution::Uniform(-0.5, 0.5),
        &device,
    );

    // 1. Standalone FusedBiGru with forward + backward on Metal autodiff.
    let bigru = FusedBiGruConfig::new(d_input, d_hidden).init(&ad_device);
    let x_ad = Tensor::<3>::random(
        [batch, seq_len, d_input],
        Distribution::Uniform(-0.5, 0.5),
        &ad_device,
    )
    .require_grad();
    let (bi_out, bi_hn) = bigru.forward(x_ad.clone(), None);
    let grads = (bi_out.clone().sum() + bi_hn.clone().sum()).backward();
    let grad_x = x_ad.grad(&grads).expect("grad_x");
    println!(
        "FusedBiGru: output={:?}, h_n={:?}, grad_x={:?}",
        bi_out.dims(),
        bi_hn.dims(),
        grad_x.dims()
    );

    // 2. Converting an existing `burn::nn::Gru` to `FusedGru` once (packed weights).
    let burn_gru = GruConfig::new(d_input, d_hidden, true).init(&device);
    let fused_gru = FusedGru::from_burn_gru(&burn_gru);
    let ref_out = burn_gru.forward(x.clone(), None);
    let fused_out = fused_gru.forward(x.clone(), None);
    let adapter_out = run_burn_gru(&burn_gru, x.clone(), None);
    println!(
        "Unidir max diff vs burn::nn::Gru: from_burn_gru={:.2e}, run_burn_gru={:.2e}",
        max_diff(fused_out, ref_out.clone()),
        max_diff(adapter_out, ref_out),
    );

    // 3. Converting or running an existing `burn::nn::BiGru` directly.
    let burn_bigru = BiGruConfig::new(d_input, d_hidden, true).init(&device);
    let fused_bigru = FusedBiGru::from_burn_bigru(&burn_bigru);
    let (bi_ref_out, bi_ref_hn) = burn_bigru.forward(x.clone(), None);
    let (bi_fused_out, bi_fused_hn) = fused_bigru.forward(x.clone(), None);
    let (bi_adapter_out, bi_adapter_hn) = run_burn_bigru(&burn_bigru, x, None);
    println!(
        "Bidir max diff vs burn::nn::BiGru: from_burn_bigru(out={:.2e}, h_n={:.2e}), run_burn_bigru(out={:.2e}, h_n={:.2e})",
        max_diff(bi_fused_out, bi_ref_out.clone()),
        max_diff(bi_fused_hn, bi_ref_hn.clone()),
        max_diff(bi_adapter_out, bi_ref_out),
        max_diff(bi_adapter_hn, bi_ref_hn),
    );
}
