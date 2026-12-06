# burn-mps-gru — Agent & Contributor Guide

This crate is a Burn backend extension that accelerates unidirectional and bidirectional GRU layers
on Apple Silicon using Apple's native fused `MPSGraph` Metal kernel (`MPSGraphExecutable`), while
providing a transparent fallback on non-Metal backends (`Flex`, CUDA, WGPU, CPU, Linux, Windows).

## Integrating into a Burn Application

### 1. Dependency and Feature Flags

```toml
[dependencies]
burn-mps-gru = { git = "https://github.com/xnorpx/burn-mps-gru" }
```

Default features are `["std", "metal", "fusion", "autodiff"]`.

- If your workspace uses a different `burn` revision or path, unify the `burn` crates with Cargo's
  `[patch]` table (Burn's `#[backend_extension]` requires a single `burn` crate version in the
  dependency graph):
  ```toml
  [patch."https://github.com/xnorpx/burn"]
  burn = { path = "../burn/crates/burn" }
  burn-cubecl = { path = "../burn/crates/burn-cubecl" }
  ```
- For non-macOS or CPU-only builds, disable default features and pick the backends you use:
  ```toml
  burn-mps-gru = { git = "https://github.com/xnorpx/burn-mps-gru", default-features = false, features = ["std", "flex", "autodiff"] }
  ```
- **No extra ObjC crates needed:** Only `objc2`, `objc2-foundation`, and `objc2-metal` (already
  pulled in by `cubecl-metal`) are used on Apple targets; `MetalPerformanceShaders` and
  `MetalPerformanceShadersGraph` are linked directly as system frameworks.
- **`#![forbid(unsafe_code)]` safe:** All `unsafe` FFI is internal to `src/mps/`.

### 2. Device Requirement (Critical)

- **Use `Device::metal()` (or `Device::metal().autodiff()`), NOT `Device::wgpu_msl()` / `Device::wgpu()`.**
  - `Device::metal()` uses `cubecl-metal`, which exposes `MTLBuffer` + byte offset zero-copy.
  - `wgpu-msl` (`wgpu-hal 30`) keeps `MTLBuffer` handles private, so WGPU devices automatically
    fall back to the batched-GEMM reference implementation.
- Check at runtime with `burn_mps_gru::is_mps_gru_available(&device)`.

### 3. Choosing the Right API

| Need | API | Notes |
|---|---|---|
| New model / PyTorch-compatible packed weights (fastest) | `FusedGruConfig` / `FusedGru`, `FusedBiGruConfig` / `FusedBiGru` | Weights stored packed as `[3H, I]` / `[3H, H]` (`[2, 3H, ...]` for bidir) in PyTorch `[r, z, n]` gate order |
| Convert existing `burn::nn::Gru` or `BiGru` once | `FusedGru::from_burn_gru(&gru)`, `FusedBiGru::from_burn_bigru(&bigru)` | Transposes & packs Burn's 3 `GateController`s into packed `Param`s |
| Keep existing `burn::nn::Gru` / `BiGru` struct & checkpoint format | `run_burn_gru(&gru, x, h0)`, `run_burn_bigru(&bigru, x, h0)` | Packs per call while preserving autodiff into original `burn::nn::Gru` params |
| Low-level functional call | `gru(...)`, `bigru(...)` with `GruOptions` | Accepts raw `Tensor`s directly |

### 4. Shapes & Semantics

- Gate order is PyTorch `[r, z, n]` (reset, update, new).
- `batch_first = true` (default): `input` is `[B, T, I]`, `output` is `[B, T, D * H]`.
- `batch_first = false`: `input` is `[T, B, I]`, `output` is `[T, B, D * H]`.
- `h0` / `h_n`: `[B, H]` for unidirectional, `[2, B, H]` for bidirectional.
- `reset_after = true` (default): matches PyTorch `nn.GRU` and Burn `GruConfig` default.
- Supported `MPSGraph` dtypes: `F32`, `F16`, `BF16` (other dtypes, empty sequences, or tensors with
  `> i32::MAX` elements automatically fall back to `src/reference.rs`).
- Standard Sigmoid (gates) + Tanh (candidate) activations only; hidden state clipping is not
  supported by `MPSGraph`.

## Repository Layout

- `src/lib.rs` — Safe public functional APIs (`gru`, `bigru`, `is_mps_gru_available`) and re-exports.
- `src/module.rs` — `FusedGru`, `FusedBiGru`, configs, and `burn::nn::{Gru, BiGru}` adapters.
- `src/extension.rs` — `#[backend_extension]` `GruBackend` trait, Fusion metadata, `CubeBackend` & `Flex` impls.
- `src/autodiff.rs` — Single-node `Backward<B, 6>` implementation for `Autodiff<B, C>`.
- `src/mps/ffi.rs` — Minimal `objc2::msg_send!` wrappers for `MPSGraph`, `MPSGraphExecutable`, `MPSNDArray`, `MPSGraphTensorData`.
- `src/mps/mod.rs` — Executable & command-queue caches, zero-copy `MTLBuffer` offset wrapping, MPSGraph forward/backward execution.
- `src/reference.rs` — Batched-input-GEMM forward + analytical BPTT backward fallback.
- `tests/gru_parity.rs` — Forward & 6-gradient parity tests vs `burn::nn::{Gru, BiGru}` across Metal & Flex.
- `examples/` — Runnable examples: `basic_training.rs`, `bidirectional_and_migration.rs`, `f16_and_amp.rs`, `benchmark.rs`.

## Critical `MPSGraph` Invariants (Do Not Break)

If you modify `src/mps/`, preserve these verified Apple `MPSGraph` behaviors:

1. **`flipZ = NO`:** Apple's `MPSGraphRNNOps.h` property comment on `flipZ` contradicts its method
   docstring. `flipZ = NO` produces Burn/PyTorch's `h_t = (1 - z_t) * n_t + z_t * h_{t-1}`.
2. **`zState` training shape:** Despite Apple's header saying `[T, N, 3H]`, with `resetAfter = YES`
   `MPSGraph` actually produces `[T, B, D * 4 * H]` (and `[T, B, D * 3 * H]` with `resetAfter = NO`).
   Keep `gru_train_meta` in `src/extension.rs`, `src/reference.rs`, and `src/mps/mod.rs` in sync.
3. **`MPSNDArray` packed rows:** When wrapping non-zero CubeCL pool offsets via
   `MPSNDArray -initWithBuffer:offset:descriptor:` (macOS 15+), always set `preferPackedRows = YES`
   on `MPSNDArrayDescriptor`.
4. **No aliased `concat(slice(out), ...)` targets in `resultsArray`:** `MPSGraph` silently leaves
   an output buffer unwritten if it concatenates a slice of another target tensor. Emit `grad_b_sec`
   (`[D, H]`) directly and assemble `grad_b_hh` from `grad_b_ih` + `grad_b_sec` in unified memory
   after execution completes.
5. **Respect `executable.feedTensors` order:** `compileWithDevice:feeds:` accepts an unordered
   `NSDictionary`; always permute `inputsArray` using `feed_order` recorded from `exec.feedTensors`.
6. **Guard `ManagedResource` lifetimes and sync before MPS:** Call `block_on(client.sync())` before
   MPSGraph reads CubeCL buffers and keep all `ManagedResource<MetalResource>` guards alive until
   `run_executable_with_results` returns.

## Verification Commands

```sh
cargo test --features flex
cargo clippy --features flex --all-targets -- -D warnings
cargo run --example basic_training
cargo run --example bidirectional_and_migration
cargo run --example f16_and_amp
cargo run --release --example benchmark
```
