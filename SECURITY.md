# Security Policy

## Reporting a Vulnerability

Please report security vulnerabilities privately using GitHub Security Advisories:

- https://github.com/xnorpx/burn-mps-gru/security/advisories/new

Do **not** open a public GitHub issue for security bugs.

## Scope & Unsafe Code Boundary

The public API of `burn-mps-gru` is 100% safe Rust and compatible with `#![forbid(unsafe_code)]`
downstream crates. All `unsafe` code in this repository is confined to `src/mps/`, where it
interfaces with Apple's `Metal`, `MetalPerformanceShaders`, and `MetalPerformanceShadersGraph`
frameworks via `objc2`.

Security reports covering memory safety, Objective-C retain/release issues, buffer bounds/offset
handling in `src/mps/`, or dependency supply-chain concerns are especially welcome.

## Supported Versions

Security fixes are applied to the `main` branch.
