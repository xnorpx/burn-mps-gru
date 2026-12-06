#![forbid(unsafe_code)]

use burn::module::Param;
use burn::nn::{BiGru, BiGruConfig, Gru, GruConfig};
use burn::tensor::{DType, Device, Tensor, TensorData};
use burn_mps_gru::{FusedBiGru, FusedBiGruConfig, FusedGru, FusedGruConfig, is_mps_gru_available};
#[cfg(all(feature = "metal", target_vendor = "apple"))]
use burn_mps_gru::{GruOptions, bigru, gru, run_burn_bigru, run_burn_gru};

/// Deterministic non-symmetric LCG values in `[-0.5, 0.5]` so wrong transposes,
/// gate swaps, or sign flips always fail numerical assertions.
fn det_values(len: usize, seed: u64) -> Vec<f32> {
    let mut s = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    (0..len)
        .map(|_| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let u = ((s >> 33) as f32) / (u32::MAX as f32 * 0.5);
            (u - 0.5) * 0.8
        })
        .collect()
}

fn det_tensor<const D: usize>(
    shape: [usize; D],
    seed: u64,
    device: &Device,
    dtype: DType,
) -> Tensor<D> {
    let n: usize = shape.iter().product();
    let data = TensorData::new(det_values(n, seed), shape);
    Tensor::<D>::from_data(data, (device, dtype))
}

fn max_abs_diff(a: &TensorData, b: &TensorData) -> f32 {
    let a = a.clone().convert::<f32>();
    let b = b.clone().convert::<f32>();
    let av = a.as_slice::<f32>().expect("f32 slice a");
    let bv = b.as_slice::<f32>().expect("f32 slice b");
    assert_eq!(av.len(), bv.len(), "tensor length mismatch");
    av.iter()
        .zip(bv.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

fn assert_close(actual: &TensorData, expected: &TensorData, tol: f32, label: &str) {
    let err = max_abs_diff(actual, expected);
    if err > tol {
        let a = actual.clone().convert::<f32>();
        let b = expected.clone().convert::<f32>();
        let av = a.as_slice::<f32>().unwrap();
        let bv = b.as_slice::<f32>().unwrap();
        panic!(
            "{label}: max abs diff {err:.6e} exceeded tolerance {tol:.6e}\n  actual[..min(12)]: {:?}\n  expect[..min(12)]: {:?}",
            &av[..av.len().min(12)],
            &bv[..bv.len().min(12)]
        );
    }
}

fn make_burn_gru(
    d_input: usize,
    d_hidden: usize,
    bias: bool,
    reset_after: bool,
    seed: u64,
    device: &Device,
) -> Gru {
    let mut g = GruConfig::new(d_input, d_hidden, bias)
        .with_reset_after(reset_after)
        .init(device);

    let set_gate = |gate: &mut burn::nn::GateController, base_seed: u64| {
        gate.input_transform.weight = Param::from_tensor(det_tensor(
            [d_input, d_hidden],
            base_seed,
            device,
            DType::F32,
        ));
        gate.hidden_transform.weight = Param::from_tensor(det_tensor(
            [d_hidden, d_hidden],
            base_seed + 1,
            device,
            DType::F32,
        ));
        if bias {
            gate.input_transform.bias = Some(Param::from_tensor(det_tensor(
                [d_hidden],
                base_seed + 2,
                device,
                DType::F32,
            )));
            gate.hidden_transform.bias = Some(Param::from_tensor(det_tensor(
                [d_hidden],
                base_seed + 3,
                device,
                DType::F32,
            )));
        }
    };

    set_gate(&mut g.reset_gate, seed);
    set_gate(&mut g.update_gate, seed + 10);
    set_gate(&mut g.new_gate, seed + 20);
    g
}

fn make_burn_bigru(
    d_input: usize,
    d_hidden: usize,
    bias: bool,
    reset_after: bool,
    batch_first: bool,
    seed: u64,
    device: &Device,
) -> BiGru {
    let mut bg = BiGruConfig::new(d_input, d_hidden, bias)
        .with_reset_after(reset_after)
        .with_batch_first(batch_first)
        .init(device);
    bg.forward = make_burn_gru(d_input, d_hidden, bias, reset_after, seed, device);
    bg.reverse = make_burn_gru(d_input, d_hidden, bias, reset_after, seed + 100, device);
    bg
}

/// Checks unidirectional forward & all 6 gradients against `burn::nn::Gru` on `device`.
#[allow(clippy::too_many_arguments)]
fn check_unidir_parity(
    device: &Device,
    batch: usize,
    seq_len: usize,
    d_input: usize,
    d_hidden: usize,
    bias: bool,
    reset_after: bool,
    batch_first: bool,
    with_init_state: bool,
    tol: f32,
) {
    let ad_dev = device.clone().autodiff();

    // Build Burn reference Gru on Flex autodiff (always exact reference) and FusedGru on `ad_dev`.
    let ref_dev = Device::flex().autodiff();
    let burn_gru_ref = make_burn_gru(d_input, d_hidden, bias, reset_after, 42, &ref_dev);

    // Build FusedGru from the same weights on `ad_dev`.
    let burn_gru_target = make_burn_gru(d_input, d_hidden, bias, reset_after, 42, &ad_dev);
    let fused_gru_init = FusedGru::from_burn_gru(&burn_gru_target);
    let mut fused_gru = FusedGruConfig::new(d_input, d_hidden)
        .with_bias(bias)
        .with_batch_first(batch_first)
        .with_reset_after(reset_after)
        .init(&ad_dev);
    fused_gru.weight_ih =
        Param::from_tensor(fused_gru_init.weight_ih.val().detach().require_grad());
    fused_gru.weight_hh =
        Param::from_tensor(fused_gru_init.weight_hh.val().detach().require_grad());
    fused_gru.bias_ih = fused_gru_init
        .bias_ih
        .map(|b| Param::from_tensor(b.val().detach().require_grad()));
    fused_gru.bias_hh = fused_gru_init
        .bias_hh
        .map(|b| Param::from_tensor(b.val().detach().require_grad()));

    // Non-uniform upstream weight tensors for both output and final hidden state.
    let x_bf_ref = det_tensor([batch, seq_len, d_input], 777, &ref_dev, DType::F32).require_grad();
    let h0_ref = with_init_state
        .then(|| det_tensor([batch, d_hidden], 888, &ref_dev, DType::F32).require_grad());
    let w_out_ref = det_tensor([batch, seq_len, d_hidden], 999, &ref_dev, DType::F32);
    let w_hn_ref = det_tensor([batch, d_hidden], 1001, &ref_dev, DType::F32);

    let out_ref = burn_gru_ref.forward(x_bf_ref.clone(), h0_ref.clone());
    let hn_ref = out_ref
        .clone()
        .slice([0..batch, (seq_len - 1)..seq_len, 0..d_hidden])
        .squeeze_dim::<2>(1);
    let loss_ref = (out_ref.clone() * w_out_ref).sum() + (hn_ref.clone() * w_hn_ref).sum();
    let grads_ref = loss_ref.backward();

    // Fused pass
    let x_bf_tgt = det_tensor([batch, seq_len, d_input], 777, &ad_dev, DType::F32);
    let x_tgt = if batch_first {
        x_bf_tgt.require_grad()
    } else {
        x_bf_tgt.swap_dims(0, 1).detach().require_grad()
    };
    let h0_tgt = with_init_state
        .then(|| det_tensor([batch, d_hidden], 888, &ad_dev, DType::F32).require_grad());
    let w_out_bf_tgt = det_tensor([batch, seq_len, d_hidden], 999, &ad_dev, DType::F32);
    let w_out_tgt = if batch_first {
        w_out_bf_tgt
    } else {
        w_out_bf_tgt.swap_dims(0, 1)
    };
    let w_hn_tgt = det_tensor([batch, d_hidden], 1001, &ad_dev, DType::F32);

    let (out_tgt, hn_tgt) = fused_gru.forward_with_state(x_tgt.clone(), h0_tgt.clone());
    let loss_tgt = (out_tgt.clone() * w_out_tgt).sum() + (hn_tgt.clone() * w_hn_tgt).sum();
    let grads_tgt = loss_tgt.backward();

    let out_tgt_bf = if batch_first {
        out_tgt
    } else {
        out_tgt.swap_dims(0, 1)
    };
    assert_close(&out_tgt_bf.into_data(), &out_ref.into_data(), tol, "output");
    assert_close(&hn_tgt.into_data(), &hn_ref.into_data(), tol, "h_n");

    // grad_x
    let gx_tgt = x_tgt.grad(&grads_tgt).expect("grad_x");
    let gx_tgt_bf = if batch_first {
        gx_tgt
    } else {
        gx_tgt.swap_dims(0, 1)
    };
    let gx_ref = x_bf_ref.grad(&grads_ref).expect("grad_x_ref");
    assert_close(&gx_tgt_bf.into_data(), &gx_ref.into_data(), tol, "grad_x");

    // grad_h0
    if let (Some(h_t), Some(h_r)) = (h0_tgt, h0_ref) {
        assert_close(
            &h_t.grad(&grads_tgt).expect("grad_h0").into_data(),
            &h_r.grad(&grads_ref).expect("grad_h0_ref").into_data(),
            tol,
            "grad_h0",
        );
    }

    // Pack reference weight/bias grads in [r, z, n] order and transpose weights [I, H] -> [H, I].
    let pack_w_grad = |g_r: Tensor<2>, g_z: Tensor<2>, g_n: Tensor<2>| -> Tensor<2> {
        Tensor::cat(vec![g_r.transpose(), g_z.transpose(), g_n.transpose()], 0)
    };
    let gw_ih_ref = pack_w_grad(
        burn_gru_ref
            .reset_gate
            .input_transform
            .weight
            .grad(&grads_ref)
            .unwrap(),
        burn_gru_ref
            .update_gate
            .input_transform
            .weight
            .grad(&grads_ref)
            .unwrap(),
        burn_gru_ref
            .new_gate
            .input_transform
            .weight
            .grad(&grads_ref)
            .unwrap(),
    );
    let gw_hh_ref = pack_w_grad(
        burn_gru_ref
            .reset_gate
            .hidden_transform
            .weight
            .grad(&grads_ref)
            .unwrap(),
        burn_gru_ref
            .update_gate
            .hidden_transform
            .weight
            .grad(&grads_ref)
            .unwrap(),
        burn_gru_ref
            .new_gate
            .hidden_transform
            .weight
            .grad(&grads_ref)
            .unwrap(),
    );
    assert_close(
        &fused_gru.weight_ih.grad(&grads_tgt).unwrap().into_data(),
        &gw_ih_ref.into_data(),
        tol,
        "grad_w_ih",
    );
    assert_close(
        &fused_gru.weight_hh.grad(&grads_tgt).unwrap().into_data(),
        &gw_hh_ref.into_data(),
        tol,
        "grad_w_hh",
    );

    if bias {
        let gb_ih_ref = Tensor::cat(
            vec![
                burn_gru_ref
                    .reset_gate
                    .input_transform
                    .bias
                    .as_ref()
                    .unwrap()
                    .grad(&grads_ref)
                    .unwrap(),
                burn_gru_ref
                    .update_gate
                    .input_transform
                    .bias
                    .as_ref()
                    .unwrap()
                    .grad(&grads_ref)
                    .unwrap(),
                burn_gru_ref
                    .new_gate
                    .input_transform
                    .bias
                    .as_ref()
                    .unwrap()
                    .grad(&grads_ref)
                    .unwrap(),
            ],
            0,
        );
        let gb_hh_ref = Tensor::cat(
            vec![
                burn_gru_ref
                    .reset_gate
                    .hidden_transform
                    .bias
                    .as_ref()
                    .unwrap()
                    .grad(&grads_ref)
                    .unwrap(),
                burn_gru_ref
                    .update_gate
                    .hidden_transform
                    .bias
                    .as_ref()
                    .unwrap()
                    .grad(&grads_ref)
                    .unwrap(),
                burn_gru_ref
                    .new_gate
                    .hidden_transform
                    .bias
                    .as_ref()
                    .unwrap()
                    .grad(&grads_ref)
                    .unwrap(),
            ],
            0,
        );
        assert_close(
            &fused_gru
                .bias_ih
                .as_ref()
                .unwrap()
                .grad(&grads_tgt)
                .unwrap()
                .into_data(),
            &gb_ih_ref.into_data(),
            tol,
            "grad_b_ih",
        );
        assert_close(
            &fused_gru
                .bias_hh
                .as_ref()
                .unwrap()
                .grad(&grads_tgt)
                .unwrap()
                .into_data(),
            &gb_hh_ref.into_data(),
            tol,
            &format!(
                "grad_b_hh (reset_after={reset_after}, batch_first={batch_first}, bias={bias})"
            ),
        );
    }
}

/// Checks bidirectional forward & all 6 gradients against `burn::nn::BiGru` on `device`.
#[allow(clippy::too_many_arguments)]
fn check_bidir_parity(
    device: &Device,
    batch: usize,
    seq_len: usize,
    d_input: usize,
    d_hidden: usize,
    bias: bool,
    reset_after: bool,
    batch_first: bool,
    with_init_state: bool,
    tol: f32,
) {
    let ad_dev = device.clone().autodiff();
    let ref_dev = Device::flex().autodiff();

    let burn_bg_ref = make_burn_bigru(
        d_input,
        d_hidden,
        bias,
        reset_after,
        batch_first,
        55,
        &ref_dev,
    );
    let burn_bg_tgt = make_burn_bigru(
        d_input,
        d_hidden,
        bias,
        reset_after,
        batch_first,
        55,
        &ad_dev,
    );
    let fused_init = FusedBiGru::from_burn_bigru(&burn_bg_tgt);
    let mut fused_bg = FusedBiGruConfig::new(d_input, d_hidden)
        .with_bias(bias)
        .with_batch_first(batch_first)
        .with_reset_after(reset_after)
        .init(&ad_dev);
    fused_bg.weight_ih = Param::from_tensor(fused_init.weight_ih.val().detach().require_grad());
    fused_bg.weight_hh = Param::from_tensor(fused_init.weight_hh.val().detach().require_grad());
    fused_bg.bias_ih = fused_init
        .bias_ih
        .map(|b| Param::from_tensor(b.val().detach().require_grad()));
    fused_bg.bias_hh = fused_init
        .bias_hh
        .map(|b| Param::from_tensor(b.val().detach().require_grad()));

    let x_shape = if batch_first {
        [batch, seq_len, d_input]
    } else {
        [seq_len, batch, d_input]
    };
    let out_shape = if batch_first {
        [batch, seq_len, 2 * d_hidden]
    } else {
        [seq_len, batch, 2 * d_hidden]
    };

    let x_ref = det_tensor(x_shape, 321, &ref_dev, DType::F32).require_grad();
    let h0_ref = with_init_state
        .then(|| det_tensor([2, batch, d_hidden], 654, &ref_dev, DType::F32).require_grad());
    let w_out_ref = det_tensor(out_shape, 987, &ref_dev, DType::F32);
    let w_hn_ref = det_tensor([2, batch, d_hidden], 1234, &ref_dev, DType::F32);

    let (out_ref, hn_ref) = burn_bg_ref.forward(x_ref.clone(), h0_ref.clone());
    let loss_ref = (out_ref.clone() * w_out_ref).sum() + (hn_ref.clone() * w_hn_ref).sum();
    let grads_ref = loss_ref.backward();

    let x_tgt = det_tensor(x_shape, 321, &ad_dev, DType::F32).require_grad();
    let h0_tgt = with_init_state
        .then(|| det_tensor([2, batch, d_hidden], 654, &ad_dev, DType::F32).require_grad());
    let w_out_tgt = det_tensor(out_shape, 987, &ad_dev, DType::F32);
    let w_hn_tgt = det_tensor([2, batch, d_hidden], 1234, &ad_dev, DType::F32);

    let (out_tgt, hn_tgt) = fused_bg.forward(x_tgt.clone(), h0_tgt.clone());
    let loss_tgt = (out_tgt.clone() * w_out_tgt).sum() + (hn_tgt.clone() * w_hn_tgt).sum();
    let grads_tgt = loss_tgt.backward();

    assert_close(
        &out_tgt.into_data(),
        &out_ref.into_data(),
        tol,
        "bidir output",
    );
    assert_close(&hn_tgt.into_data(), &hn_ref.into_data(), tol, "bidir h_n");
    assert_close(
        &x_tgt.grad(&grads_tgt).unwrap().into_data(),
        &x_ref.grad(&grads_ref).unwrap().into_data(),
        tol,
        "bidir grad_x",
    );
    if let (Some(h_t), Some(h_r)) = (h0_tgt, h0_ref) {
        assert_close(
            &h_t.grad(&grads_tgt).unwrap().into_data(),
            &h_r.grad(&grads_ref).unwrap().into_data(),
            tol,
            "bidir grad_h0",
        );
    }

    let pack_dir_w = |g: &Gru, input_side: bool| -> Tensor<2> {
        let get = |gate: &burn::nn::GateController| {
            let lin = if input_side {
                &gate.input_transform
            } else {
                &gate.hidden_transform
            };
            lin.weight.grad(&grads_ref).unwrap().transpose()
        };
        Tensor::cat(
            vec![get(&g.reset_gate), get(&g.update_gate), get(&g.new_gate)],
            0,
        )
    };
    let gw_ih_ref: Tensor<3> = Tensor::stack(
        vec![
            pack_dir_w(&burn_bg_ref.forward, true),
            pack_dir_w(&burn_bg_ref.reverse, true),
        ],
        0,
    );
    let gw_hh_ref: Tensor<3> = Tensor::stack(
        vec![
            pack_dir_w(&burn_bg_ref.forward, false),
            pack_dir_w(&burn_bg_ref.reverse, false),
        ],
        0,
    );
    assert_close(
        &fused_bg.weight_ih.grad(&grads_tgt).unwrap().into_data(),
        &gw_ih_ref.into_data(),
        tol,
        "bidir grad_w_ih",
    );
    assert_close(
        &fused_bg.weight_hh.grad(&grads_tgt).unwrap().into_data(),
        &gw_hh_ref.into_data(),
        tol,
        "bidir grad_w_hh",
    );

    if bias {
        let pack_dir_b = |g: &Gru, input_side: bool| -> Tensor<1> {
            let get = |gate: &burn::nn::GateController| {
                let lin = if input_side {
                    &gate.input_transform
                } else {
                    &gate.hidden_transform
                };
                lin.bias.as_ref().unwrap().grad(&grads_ref).unwrap()
            };
            Tensor::cat(
                vec![get(&g.reset_gate), get(&g.update_gate), get(&g.new_gate)],
                0,
            )
        };
        let gb_ih_ref: Tensor<2> = Tensor::stack(
            vec![
                pack_dir_b(&burn_bg_ref.forward, true),
                pack_dir_b(&burn_bg_ref.reverse, true),
            ],
            0,
        );
        let gb_hh_ref: Tensor<2> = Tensor::stack(
            vec![
                pack_dir_b(&burn_bg_ref.forward, false),
                pack_dir_b(&burn_bg_ref.reverse, false),
            ],
            0,
        );
        assert_close(
            &fused_bg
                .bias_ih
                .as_ref()
                .unwrap()
                .grad(&grads_tgt)
                .unwrap()
                .into_data(),
            &gb_ih_ref.into_data(),
            tol,
            "bidir grad_b_ih",
        );
        assert_close(
            &fused_bg
                .bias_hh
                .as_ref()
                .unwrap()
                .grad(&grads_tgt)
                .unwrap()
                .into_data(),
            &gb_hh_ref.into_data(),
            tol,
            "bidir grad_b_hh",
        );
    }
}

#[test]
fn device_capability_detection() {
    #[cfg(feature = "flex")]
    {
        let flex = Device::flex();
        assert!(!is_mps_gru_available(&flex));
        assert!(!is_mps_gru_available(&flex.autodiff()));
    }
    #[cfg(all(feature = "metal", target_vendor = "apple"))]
    {
        let metal = Device::metal();
        assert!(is_mps_gru_available(&metal));
        assert!(is_mps_gru_available(&metal.autodiff()));
    }
}

#[cfg(feature = "flex")]
#[test]
fn flex_unidir_and_bidir_parity() {
    let dev = Device::flex();
    check_unidir_parity(&dev, 3, 7, 5, 6, true, true, true, true, 1e-5);
    check_unidir_parity(&dev, 2, 5, 4, 7, false, true, false, false, 1e-5);
    check_unidir_parity(&dev, 3, 6, 5, 4, true, false, true, true, 1e-5);
    check_bidir_parity(&dev, 2, 6, 5, 4, true, true, true, true, 1e-5);
    check_bidir_parity(&dev, 2, 5, 4, 5, true, false, false, false, 1e-5);
}

#[cfg(all(feature = "metal", target_vendor = "apple"))]
#[test]
fn metal_mps_unidir_all_modes_parity() {
    let dev = Device::metal();
    // reset_after = true, bias = true, batch_first = true, explicit h0
    check_unidir_parity(&dev, 4, 12, 7, 9, true, true, true, true, 1e-4);
    // reset_after = true, bias = false, batch_first = true, h0 = None
    check_unidir_parity(&dev, 3, 10, 6, 8, false, true, true, false, 1e-4);
    // reset_after = false, bias = true, batch_first = true, explicit h0
    check_unidir_parity(&dev, 3, 9, 5, 7, true, false, true, true, 1e-4);
    // reset_after = false, bias = false, batch_first = false, explicit h0
    check_unidir_parity(&dev, 2, 8, 6, 5, false, false, false, true, 1e-4);
}

#[cfg(all(feature = "metal", target_vendor = "apple"))]
#[test]
fn metal_mps_bidir_all_modes_parity() {
    let dev = Device::metal();
    check_bidir_parity(&dev, 3, 11, 6, 8, true, true, true, true, 1e-4);
    check_bidir_parity(&dev, 2, 9, 5, 7, false, true, false, false, 1e-4);
    check_bidir_parity(&dev, 3, 8, 5, 6, true, false, true, true, 1e-4);
    check_bidir_parity(&dev, 2, 7, 4, 6, false, false, false, true, 1e-4);
}

#[cfg(all(feature = "metal", target_vendor = "apple"))]
#[test]
fn metal_mps_inference_and_burn_gru_adapters() {
    let metal = Device::metal();
    let flex = Device::flex();

    // Test inference (no autodiff) + run_burn_gru & run_burn_bigru.
    let g_flex = make_burn_gru(8, 12, true, true, 101, &flex);
    let g_metal = make_burn_gru(8, 12, true, true, 101, &metal);
    let x_flex = det_tensor([4, 16, 8], 202, &flex, DType::F32);
    let x_metal = det_tensor([4, 16, 8], 202, &metal, DType::F32);
    let h_flex = det_tensor([4, 12], 303, &flex, DType::F32);
    let h_metal = det_tensor([4, 12], 303, &metal, DType::F32);

    let out_ref = g_flex.forward(x_flex, Some(h_flex));
    let out_mps = run_burn_gru(&g_metal, x_metal, Some(h_metal));
    assert_close(
        &out_mps.into_data(),
        &out_ref.into_data(),
        1e-4,
        "run_burn_gru inference",
    );

    let bg_flex = make_burn_bigru(6, 10, true, true, true, 404, &flex);
    let bg_metal = make_burn_bigru(6, 10, true, true, true, 404, &metal);
    let bx_flex = det_tensor([3, 14, 6], 505, &flex, DType::F32);
    let bx_metal = det_tensor([3, 14, 6], 505, &metal, DType::F32);
    let (bo_ref, bh_ref) = bg_flex.forward(bx_flex, None);
    let (bo_mps, bh_mps) = run_burn_bigru(&bg_metal, bx_metal, None);
    assert_close(
        &bo_mps.into_data(),
        &bo_ref.into_data(),
        1e-4,
        "run_burn_bigru out",
    );
    assert_close(
        &bh_mps.into_data(),
        &bh_ref.into_data(),
        1e-4,
        "run_burn_bigru hn",
    );
}

#[cfg(all(feature = "metal", target_vendor = "apple"))]
#[test]
fn metal_mps_half_and_bfloat16_forward_backward() {
    let metal = Device::metal().autodiff();
    let flex = Device::flex().autodiff();

    for (dtype, tol) in [(DType::F16, 2e-2), (DType::BF16, 6e-2)] {
        let (b, t, i, h) = (3, 8, 6, 8);
        let x_ref = det_tensor([b, t, i], 11, &flex, DType::F32).require_grad();
        let w_ih_ref = det_tensor([3 * h, i], 22, &flex, DType::F32).require_grad();
        let w_hh_ref = det_tensor([3 * h, h], 33, &flex, DType::F32).require_grad();
        let b_ih_ref = det_tensor([3 * h], 44, &flex, DType::F32).require_grad();
        let b_hh_ref = det_tensor([3 * h], 55, &flex, DType::F32).require_grad();
        let h0_ref = det_tensor([b, h], 66, &flex, DType::F32).require_grad();

        let (out_ref, _) = gru(
            x_ref.clone(),
            w_ih_ref.clone(),
            w_hh_ref.clone(),
            Some(b_ih_ref.clone()),
            Some(b_hh_ref.clone()),
            Some(h0_ref.clone()),
            GruOptions::default(),
        );
        let grads_ref = out_ref.clone().sum().backward();

        let x_m = det_tensor([b, t, i], 11, &metal, dtype).require_grad();
        let w_ih_m = det_tensor([3 * h, i], 22, &metal, dtype).require_grad();
        let w_hh_m = det_tensor([3 * h, h], 33, &metal, dtype).require_grad();
        let b_ih_m = det_tensor([3 * h], 44, &metal, dtype).require_grad();
        let b_hh_m = det_tensor([3 * h], 55, &metal, dtype).require_grad();
        let h0_m = det_tensor([b, h], 66, &metal, dtype).require_grad();

        let (out_m, _) = gru(
            x_m.clone(),
            w_ih_m.clone(),
            w_hh_m.clone(),
            Some(b_ih_m.clone()),
            Some(b_hh_m.clone()),
            Some(h0_m.clone()),
            GruOptions::default(),
        );
        let grads_m = out_m.clone().sum().backward();

        assert_eq!(out_m.dtype(), dtype);
        assert_close(
            &out_m.into_data(),
            &out_ref.into_data(),
            tol,
            &format!("{dtype:?} out"),
        );
        assert_close(
            &x_m.grad(&grads_m).unwrap().into_data(),
            &x_ref.grad(&grads_ref).unwrap().into_data(),
            tol,
            &format!("{dtype:?} grad_x"),
        );
        assert_close(
            &w_ih_m.grad(&grads_m).unwrap().into_data(),
            &w_ih_ref.grad(&grads_ref).unwrap().into_data(),
            tol,
            &format!("{dtype:?} grad_w_ih"),
        );
        assert_close(
            &w_hh_m.grad(&grads_m).unwrap().into_data(),
            &w_hh_ref.grad(&grads_ref).unwrap().into_data(),
            tol,
            &format!("{dtype:?} grad_w_hh"),
        );
        assert_close(
            &b_ih_m.grad(&grads_m).unwrap().into_data(),
            &b_ih_ref.grad(&grads_ref).unwrap().into_data(),
            tol,
            &format!("{dtype:?} grad_b_ih"),
        );
        assert_close(
            &b_hh_m.grad(&grads_m).unwrap().into_data(),
            &b_hh_ref.grad(&grads_ref).unwrap().into_data(),
            tol,
            &format!("{dtype:?} grad_b_hh"),
        );
    }
}

#[cfg(all(feature = "metal", target_vendor = "apple"))]
#[test]
fn metal_mps_stacked_two_layer_gru_autodiff() {
    let metal = Device::metal().autodiff();
    let flex = Device::flex().autodiff();

    let (b, t, i, h) = (3, 10, 6, 8);
    let g1_ref = make_burn_gru(i, h, true, true, 10, &flex);
    let g2_ref = make_burn_gru(h, h, true, true, 200, &flex);
    let g1_m = FusedGru::from_burn_gru(&make_burn_gru(i, h, true, true, 10, &metal));
    let g2_m = FusedGru::from_burn_gru(&make_burn_gru(h, h, true, true, 200, &metal));

    let x_ref = det_tensor([b, t, i], 300, &flex, DType::F32).require_grad();
    let x_m = det_tensor([b, t, i], 300, &metal, DType::F32).require_grad();
    let w_loss_ref = det_tensor([b, t, h], 400, &flex, DType::F32);
    let w_loss_m = det_tensor([b, t, h], 400, &metal, DType::F32);

    let y_ref = g2_ref.forward(g1_ref.forward(x_ref.clone(), None), None);
    let grads_ref = (y_ref.clone() * w_loss_ref).sum().backward();

    let y_m = g2_m.forward(g1_m.forward(x_m.clone(), None), None);
    let grads_m = (y_m.clone() * w_loss_m).sum().backward();

    assert_close(&y_m.into_data(), &y_ref.into_data(), 1e-4, "2-layer out");
    assert_close(
        &x_m.grad(&grads_m).unwrap().into_data(),
        &x_ref.grad(&grads_ref).unwrap().into_data(),
        1e-4,
        "2-layer grad_x",
    );
}

#[cfg(all(feature = "metal", target_vendor = "apple"))]
#[test]
fn metal_mps_non_contiguous_and_suballocated_pool_offsets() {
    let metal = Device::metal().autodiff();
    let flex = Device::flex().autodiff();

    // Allocate several dummy buffers on Metal first so subsequent GRU inputs/outputs
    // land at non-zero suballocation offsets within CubeCL's pooled MTLBuffers.
    let _keep_alive: Vec<Tensor<1>> = (0..8)
        .map(|k| det_tensor([512 + k * 64], 700 + k as u64, &metal, DType::F32))
        .collect();

    let (b, t, i, h) = (4, 15, 10, 12);
    // Construct a non-contiguous input via swap_dims (forcing into_contiguous + non-zero offset).
    let x_raw_m = det_tensor([t, b, i], 123, &metal, DType::F32);
    let x_m = x_raw_m.swap_dims(0, 1).detach().require_grad();
    let w_ih_m = det_tensor([2, 3 * h, i], 234, &metal, DType::F32).require_grad();
    let w_hh_m = det_tensor([2, 3 * h, h], 345, &metal, DType::F32).require_grad();
    let b_ih_m = det_tensor([2, 3 * h], 456, &metal, DType::F32).require_grad();
    let b_hh_m = det_tensor([2, 3 * h], 567, &metal, DType::F32).require_grad();

    let x_raw_f = det_tensor([t, b, i], 123, &flex, DType::F32);
    let x_f = x_raw_f.swap_dims(0, 1).detach().require_grad();
    let w_ih_f = det_tensor([2, 3 * h, i], 234, &flex, DType::F32).require_grad();
    let w_hh_f = det_tensor([2, 3 * h, h], 345, &flex, DType::F32).require_grad();
    let b_ih_f = det_tensor([2, 3 * h], 456, &flex, DType::F32).require_grad();
    let b_hh_f = det_tensor([2, 3 * h], 567, &flex, DType::F32).require_grad();

    // Run 3 iterations to exercise cached MPSGraph reuse across distinct buffers/offsets.
    for _ in 0..3 {
        let (out_m, hn_m) = bigru(
            x_m.clone(),
            w_ih_m.clone(),
            w_hh_m.clone(),
            Some(b_ih_m.clone()),
            Some(b_hh_m.clone()),
            None,
            GruOptions::default(),
        );
        let grads_m = (out_m.clone().sum() + hn_m.clone().sum()).backward();

        let (out_f, hn_f) = bigru(
            x_f.clone(),
            w_ih_f.clone(),
            w_hh_f.clone(),
            Some(b_ih_f.clone()),
            Some(b_hh_f.clone()),
            None,
            GruOptions::default(),
        );
        let grads_f = (out_f.clone().sum() + hn_f.clone().sum()).backward();

        assert_close(&out_m.into_data(), &out_f.into_data(), 1e-4, "suballoc out");
        assert_close(&hn_m.into_data(), &hn_f.into_data(), 1e-4, "suballoc hn");
        assert_close(
            &w_hh_m.grad(&grads_m).unwrap().into_data(),
            &w_hh_f.grad(&grads_f).unwrap().into_data(),
            1e-4,
            "suballoc grad_w_hh",
        );
    }
}

#[cfg(all(feature = "metal", target_vendor = "apple"))]
#[test]
fn metal_mps_amp_f32_master_weights_to_f16_compute() {
    use burn::tensor::FloatDType;

    let metal = Device::metal().autodiff();
    let flex = Device::flex().autodiff();
    let (b, t, i, h) = (3, 8, 6, 8);

    let g_ref = FusedGruConfig::new(i, h).init(&flex);
    let mut g_m = FusedGruConfig::new(i, h).init(&metal);
    g_m.weight_ih = Param::from_tensor(
        Tensor::<2>::from_data(g_ref.weight_ih.val().into_data(), &metal).require_grad(),
    );
    g_m.weight_hh = Param::from_tensor(
        Tensor::<2>::from_data(g_ref.weight_hh.val().into_data(), &metal).require_grad(),
    );
    g_m.bias_ih = Some(Param::from_tensor(
        Tensor::<1>::from_data(g_ref.bias_ih.as_ref().unwrap().val().into_data(), &metal)
            .require_grad(),
    ));
    g_m.bias_hh = Some(Param::from_tensor(
        Tensor::<1>::from_data(g_ref.bias_hh.as_ref().unwrap().val().into_data(), &metal)
            .require_grad(),
    ));

    let x_ref = det_tensor([b, t, i], 51, &flex, DType::F32).require_grad();
    let x_m = det_tensor([b, t, i], 51, &metal, DType::F32).require_grad();

    let (out_ref, _) = g_ref.forward_with_state(x_ref.clone(), None);
    let grads_ref = out_ref.clone().sum().backward();

    let (out_m_f16, _) = gru(
        x_m.clone().cast(FloatDType::F16),
        g_m.weight_ih.val().cast(FloatDType::F16),
        g_m.weight_hh.val().cast(FloatDType::F16),
        g_m.bias_ih.as_ref().map(|b| b.val().cast(FloatDType::F16)),
        g_m.bias_hh.as_ref().map(|b| b.val().cast(FloatDType::F16)),
        None,
        GruOptions::default(),
    );
    assert_eq!(out_m_f16.dtype(), DType::F16);
    let grads_m = out_m_f16.clone().cast(FloatDType::F32).sum().backward();

    let master_gw = g_m.weight_hh.grad(&grads_m).expect("F32 master grad_w_hh");
    assert_eq!(master_gw.dtype(), DType::F32);
    assert_close(
        &out_m_f16.into_data(),
        &out_ref.into_data(),
        2e-2,
        "amp f16 out",
    );
    assert_close(
        &master_gw.into_data(),
        &g_ref.weight_hh.grad(&grads_ref).unwrap().into_data(),
        2e-2,
        "amp f32 master grad_w_hh",
    );
}

#[cfg(all(feature = "metal", target_vendor = "apple"))]
#[test]
#[should_panic(expected = "must match input dtype")]
fn gru_rejects_mismatched_input_and_weight_dtypes() {
    let dev = Device::metal();
    let x = det_tensor([2, 4, 6], 1, &dev, DType::F16);
    let w_ih = det_tensor([24, 6], 2, &dev, DType::F32);
    let w_hh = det_tensor([24, 8], 3, &dev, DType::F32);
    let _ = gru(x, w_ih, w_hh, None, None, None, GruOptions::default());
}

#[cfg(all(feature = "metal", target_vendor = "apple"))]
#[test]
fn metal_zero_length_sequence_fallback() {
    let dev = Device::metal();
    let fused = FusedGruConfig::new(4, 6).init(&dev);
    let x = Tensor::<3>::zeros([2, 0, 4], &dev);
    let h0 = det_tensor([2, 6], 9, &dev, DType::F32);
    let (out, hn) = fused.forward_with_state(x, Some(h0.clone()));
    assert_eq!(out.dims(), [2, 0, 6]);
    assert_eq!(hn.dims(), [2, 6]);
    assert_close(&hn.into_data(), &h0.into_data(), 0.0, "empty seq h_n == h0");
}
