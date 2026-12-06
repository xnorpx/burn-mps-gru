#![forbid(unsafe_code)]

use std::time::Instant;

use burn::nn::GruConfig;
use burn::tensor::{Device, Distribution, Tensor};
use burn_mps_gru::{FusedGruConfig, is_mps_gru_available};

fn median_ms(samples: &mut [f64]) -> (f64, f64) {
    samples.sort_by(|a, b| a.total_cmp(b));
    let min = samples[0];
    let med = samples[samples.len() / 2];
    (med, min)
}

fn bench_case(batch: usize, seq_len: usize, d_input: usize, d_hidden: usize, iters: usize) {
    let metal = Device::metal();
    let metal_ad = metal.clone().autodiff();

    let burn_gru_inf = GruConfig::new(d_input, d_hidden, true).init(&metal);
    let fused_gru_inf = FusedGruConfig::new(d_input, d_hidden).init(&metal);
    let x_inf = Tensor::<3>::random(
        [batch, seq_len, d_input],
        Distribution::Uniform(-0.5, 0.5),
        &metal,
    );

    // Warmup inference (compiles Metal pipelines & MPSGraphExecutable once)
    for _ in 0..3 {
        let _ = burn_gru_inf.forward(x_inf.clone(), None);
        let _ = fused_gru_inf.forward(x_inf.clone(), None);
    }
    metal.sync().unwrap();

    let mut burn_inf = Vec::with_capacity(iters);
    for _ in 0..iters {
        let t0 = Instant::now();
        let _ = burn_gru_inf.forward(x_inf.clone(), None);
        metal.sync().unwrap();
        burn_inf.push(t0.elapsed().as_secs_f64() * 1000.0);
    }
    let (burn_inf_med, _) = median_ms(&mut burn_inf);

    let mut mps_inf = Vec::with_capacity(iters);
    for _ in 0..iters {
        let t0 = Instant::now();
        let _ = fused_gru_inf.forward(x_inf.clone(), None);
        metal.sync().unwrap();
        mps_inf.push(t0.elapsed().as_secs_f64() * 1000.0);
    }
    let (mps_inf_med, mps_inf_min) = median_ms(&mut mps_inf);

    // Training (forward + backward)
    let burn_gru_tr = GruConfig::new(d_input, d_hidden, true).init(&metal_ad);
    let fused_gru_tr = FusedGruConfig::new(d_input, d_hidden).init(&metal_ad);
    let x_tr = Tensor::<3>::random(
        [batch, seq_len, d_input],
        Distribution::Uniform(-0.5, 0.5),
        &metal_ad,
    )
    .require_grad();

    // Warmup training
    for _ in 0..2 {
        let _ = burn_gru_tr.forward(x_tr.clone(), None).sum().backward();
        let _ = fused_gru_tr.forward(x_tr.clone(), None).sum().backward();
    }
    metal_ad.sync().unwrap();

    let mut burn_tr = Vec::with_capacity(iters);
    for _ in 0..iters {
        let t0 = Instant::now();
        let _ = burn_gru_tr.forward(x_tr.clone(), None).sum().backward();
        metal_ad.sync().unwrap();
        burn_tr.push(t0.elapsed().as_secs_f64() * 1000.0);
    }
    let (burn_tr_med, _) = median_ms(&mut burn_tr);

    let mut mps_tr = Vec::with_capacity(iters);
    for _ in 0..iters {
        let t0 = Instant::now();
        let _ = fused_gru_tr.forward(x_tr.clone(), None).sum().backward();
        metal_ad.sync().unwrap();
        mps_tr.push(t0.elapsed().as_secs_f64() * 1000.0);
    }
    let (mps_tr_med, mps_tr_min) = median_ms(&mut mps_tr);

    println!(
        "B={batch:3} T={seq_len:3} I={d_input:3} H={d_hidden:3} | \
         inf: burn={burn_inf_med:7.2}ms mps={mps_inf_med:6.2}ms (min {mps_inf_min:5.2}ms, {:5.1}x) | \
         fwd+bwd: burn={burn_tr_med:7.2}ms mps={mps_tr_med:6.2}ms (min {mps_tr_min:5.2}ms, {:5.1}x)",
        burn_inf_med / mps_inf_med,
        burn_tr_med / mps_tr_med,
    );
}

fn main() {
    let metal = Device::metal();
    println!(
        "Device: {:?} | MPSGraph GRU available: {}",
        metal,
        is_mps_gru_available(&metal)
    );
    bench_case(32, 100, 128, 128, 10);
    bench_case(64, 150, 128, 128, 10);
    bench_case(128, 100, 128, 256, 10);
}
