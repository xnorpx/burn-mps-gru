//! End-to-end training example using stacked `FusedGru` layers with `AdamW`
//! on Burn's native Metal backend (`Device::metal()`).
//!
//! Run with:
//! ```sh
//! cargo run --example basic_training
//! ```

#![forbid(unsafe_code)]

use burn::module::Module;
use burn::nn::{Linear, LinearConfig};
use burn::optim::{AdamWConfig, GradientsParams};
use burn::tensor::{Device, Distribution, Tensor};
use burn_mps_gru::{FusedGru, FusedGruConfig, is_mps_gru_available};

#[derive(Module, Debug)]
struct SequenceModel {
    gru1: FusedGru,
    gru2: FusedGru,
    head: Linear,
}

impl SequenceModel {
    fn new(d_input: usize, d_hidden: usize, d_output: usize, device: &Device) -> Self {
        Self {
            gru1: FusedGruConfig::new(d_input, d_hidden).init(device),
            gru2: FusedGruConfig::new(d_hidden, d_hidden).init(device),
            head: LinearConfig::new(d_hidden, d_output).init(device),
        }
    }

    fn forward(&self, x: Tensor<3>) -> Tensor<3> {
        let h = self.gru1.forward(x, None);
        let h = self.gru2.forward(h, None);
        self.head.forward(h)
    }
}

fn main() {
    let device = Device::metal();
    let train_device = device.clone().autodiff();
    train_device.seed(42);

    println!(
        "Device: {:?} | MPSGraph fused GRU active: {}",
        train_device,
        is_mps_gru_available(&train_device)
    );

    let (batch, seq_len, d_input, d_hidden, d_output) = (16, 40, 32, 64, 8);

    // Fixed synthetic input/target pair to verify convergence.
    let x = Tensor::<3>::random(
        [batch, seq_len, d_input],
        Distribution::Uniform(-0.5, 0.5),
        &train_device,
    );
    let target = Tensor::<3>::random(
        [batch, seq_len, d_output],
        Distribution::Uniform(-0.5, 0.5),
        &train_device,
    );

    let mut model = SequenceModel::new(d_input, d_hidden, d_output, &train_device);
    let mut optim = AdamWConfig::new().init();

    let mut first_loss = 0.0f32;
    let mut last_loss = 0.0f32;

    for step in 0..15 {
        let pred = model.forward(x.clone());
        let diff = pred - target.clone();
        let loss = (diff.clone() * diff).mean();
        let loss_val = loss.clone().into_data().as_slice::<f32>().unwrap()[0];

        if step == 0 {
            first_loss = loss_val;
        }
        last_loss = loss_val;

        if step == 0 || (step + 1) % 5 == 0 {
            println!("step {:2}: mse_loss = {:.6}", step + 1, loss_val);
        }

        let grads = loss.backward();
        let grads = GradientsParams::from_grads(grads, &model);
        model = optim.step(1e-2, model, grads);
    }

    assert!(
        last_loss < first_loss,
        "expected training loss to decrease ({first_loss:.6} -> {last_loss:.6})"
    );

    // Switch to inference mode (`valid()` strips autodiff tracking, so MPSGraph skips zState).
    let eval_model = model.valid();
    let x_eval = Tensor::<3>::zeros([2, seq_len, d_input], &device);
    let out_eval = eval_model.forward(x_eval);
    println!("Eval output shape: {:?}", out_eval.dims());
}
