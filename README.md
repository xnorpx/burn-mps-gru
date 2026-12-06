# burn-mps-gru

Apple `MPSGraph` fused GRU backend extension for [Burn](https://burn.dev)'s native Metal backend (`Device::metal()`).

Replaces Burn's per-timestep GRU loop (~30 ops × sequence length per layer, plus ~30 × T autodiff tape nodes) with a single precompiled Apple `MPSGraphExecutable` Metal dispatch for forward (`GRUWithSourceTensor`) and a single fused dispatch for backward (`GRUGradientsWithSourceTensor`), operating directly on CubeCL's `MTLBuffer` allocations with zero host copies.

## Highlights

- **Zero extra ObjC crate dependencies:** Uses a thin `objc2::msg_send!` wrapper over `objc2`, `objc2-foundation`, and `objc2-metal` (the exact crates already pulled in by `cubecl-metal`), linking Apple's `MetalPerformanceShaders` and `MetalPerformanceShadersGraph` frameworks directly.
- **`#![forbid(unsafe_code)]`-friendly public API:** All Objective-C / Metal FFI is encapsulated inside this crate.
- **Full feature parity:**
  - Unidirectional (`FusedGru` / `gru`) and bidirectional (`FusedBiGru` / `bigru`)
  - Drop-in adapters for existing `burn::nn::Gru` / `burn::nn::BiGru` (`FusedGru::from_burn_gru`, `FusedBiGru::from_burn_bigru`, `run_burn_gru`, `run_burn_bigru`)
  - `F32`, `F16`, and `BF16` forward and backward on Apple Silicon
  - `batch_first` (`true`/`false`), `reset_after` (`true`/`false`), `bias` (`true`/`false`), optional `h0`, and loss gradients flowing through both `output` and `h_n`
  - Works with Burn `Fusion` and `Autodiff` (single `Backward` node per GRU layer)
- **Zero-copy suballocation support:** Wraps CubeCL's pooled `MTLBuffer` slices at arbitrary non-zero offsets via `MPSNDArray -initWithBuffer:offset:descriptor:` with `preferPackedRows = YES` (macOS 15+), with an automatic dedicated-buffer fallback on macOS 13–14.
- **Automatic cross-platform fallback:** On non-Metal devices (`Flex`, CUDA, WGPU, CPU) or non-Apple hosts, transparently falls back to a batched-input-GEMM reference forward + analytical BPTT backward.

## Usage

Add the crate to your `Cargo.toml`:

```toml
[dependencies]
burn-mps-gru = { git = "https://github.com/xnorpx/burn-mps-gru" }
```

Use `Device::metal()` (Burn's native `metal` backend — **not** `wgpu-msl`) to activate the fused `MPSGraph` path:

```rust
use burn::tensor::{Device, Tensor};
use burn_mps_gru::{FusedGruConfig, is_mps_gru_available};

let device = Device::metal().autodiff();
assert!(is_mps_gru_available(&device));

let gru = FusedGruConfig::new(128, 256).init(&device);
let x = Tensor::<3>::zeros([32, 100, 128], &device).require_grad();

let (output, h_n) = gru.forward_with_state(x, None);
let grads = output.sum().backward();
```

Weight layout uses packed PyTorch `nn.GRU` gate order `[r, z, n]`:
- `weight_ih`: `[3 * H, I]` (or `[2, 3 * H, I]` for `FusedBiGru`)
- `weight_hh`: `[3 * H, H]` (or `[2, 3 * H, H]` for `FusedBiGru`)
- `bias_ih`, `bias_hh`: `[3 * H]` (or `[2, 3 * H]` for `FusedBiGru`)

## Feature Flags

| Feature | Default | Description |
|---|---|---|
| `std` | yes | Standard library support |
| `metal` | yes | Burn native `metal` (`cubecl-metal`) + Apple `MPSGraph` fused GRU |
| `fusion` | yes | Lazy Burn `Fusion` backend registration |
| `autodiff` | yes | Single-node `Autodiff` forward/backward integration |
| `flex` | no | Pure-Rust `Flex` CPU backend support (analytical fallback) |
| `wgpu`, `wgpu-msl`, `vulkan`, `cuda`, `rocm`, `cpu` | no | Additional CubeCL runtimes (use batched-GEMM fallback) |

## Benchmark

Measured on Apple M5 Max (`cargo run --release --example benchmark`, F32, 1-layer unidirectional GRU, median over 10 iterations after warmup):

| Shape `(B, T, I, H)` | `burn::nn::Gru` inf | `FusedGru` (MPS) inf | `burn::nn::Gru` fwd+bwd | `FusedGru` (MPS) fwd+bwd | Fwd+Bwd Speedup |
|---|---:|---:|---:|---:|---:|
| `(32, 100, 128, 128)` | 70.10 ms | 10.50 ms (min 3.94 ms) | 534.52 ms | 14.97 ms (min 12.73 ms) | **35.7×** |
| `(64, 150, 128, 128)` | 118.22 ms | 7.98 ms (min 5.27 ms) | 808.92 ms | 25.79 ms (min 18.26 ms) | **31.4×** |
| `(128, 100, 128, 256)` | 125.85 ms | 9.51 ms (min 7.07 ms) | 562.10 ms | 23.26 ms (min 18.08 ms) | **24.2×** |

## Examples

All examples compile with `#![forbid(unsafe_code)]`:

- [`examples/basic_training.rs`](examples/basic_training.rs) — 2-layer stacked `FusedGru` + `Linear` trained with `AdamW` on `Device::metal().autodiff()`, followed by `model.valid()` inference:
  ```sh
  cargo run --example basic_training
  ```
- [`examples/bidirectional_and_migration.rs`](examples/bidirectional_and_migration.rs) — `FusedBiGru` forward/backward and migrating existing `burn::nn::Gru` / `burn::nn::BiGru` models via `from_burn_gru`, `from_burn_bigru`, `run_burn_gru`, and `run_burn_bigru`:
  ```sh
  cargo run --example bidirectional_and_migration
  ```
- [`examples/f16_and_amp.rs`](examples/f16_and_amp.rs) — native `F16` and AMP-style mixed precision (`F32` master weights cast to `F16` for MPSGraph compute with gradients flowing back to `F32` master weights):
  ```sh
  cargo run --example f16_and_amp
  ```
- [`examples/benchmark.rs`](examples/benchmark.rs) — inference and forward+backward timings comparing `burn::nn::Gru` against `FusedGru`:
  ```sh
  cargo run --release --example benchmark
  ```

See [`AGENTS.md`](AGENTS.md) for an agent-focused integration and architecture reference (Cargo `[patch]` setup, weight layouts, feature flags, and `MPSGraph` invariants).

## Testing

```sh
cargo test --features flex
cargo clippy --features flex --all-targets -- -D warnings
cargo run --release --example benchmark
```

## License

Dual-licensed under MIT or Apache-2.0, matching Burn.
