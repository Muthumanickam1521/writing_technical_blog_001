# Zero-Rewrite Python-to-Rust AI Workload via Codon

## The Idea

Python is the standard language for prototyping AI algorithms, while Rust/Cargo is preferred for fast, self-contained production binaries. Traditionally, bridging the two requires either manually rewriting Python math in Rust or shipping a Python interpreter runtime.

This experiment tests a **zero-rewrite pipeline**:
1. Write a real AI workload once in pure Python (`codontool/task.py`): a 3-layer Multi-Layer Perceptron (`32 -> 64 -> 32 -> 1`) trained from scratch with forward pass, ReLU/Sigmoid activations, binary cross-entropy loss, backpropagation, and 200 epochs of gradient descent.
2. Use **Codon** inside Cargo's `build.rs` to compile `task.py` directly into a native PIC object (`libtask_codon.a`) at build time.
3. Link that object into a minimal 15-line Rust FFI entrypoint (`rslang/src/main.rs`) with **zero handwritten Rust AI code**.

---

## Results

All execution modes run the exact same deterministic workload (`256` samples, `200` epochs) and produce identical numerical outputs:
`Initial Loss: 0.696319 | Final Loss: 0.359543 | Accuracy: 88.28%`

*(Tested on Linux x86_64, 4-vCPU AMD EPYC 7R13)*

| Runner | Mode | Execution Time | Speedup vs Python |
| :--- | :--- | :---: | :---: |
| **Python 3.15** | Interpreted (`uv` venv) | `31.553 s` | `1.0x` |
| **Cargo (`build.rs` + Codon)** | Debug (`cargo run`) | `9.137 s` | `3.5x` |
| **Cargo (`build.rs` + Codon)** | Release (`cargo run --release`) | `0.281 s` | **`112.3x`** |
| **Codon CLI** | Direct Release (`codon run -release`) | `0.203 s` | **`155.4x`** |

*(For reference, an explicit handwritten Rust implementation in `--release` ran in `0.169 s` / `186.7x`.)*

---

## Key Observations & Findings

1. **Near-Rust speed without writing Rust logic**: Compiling `task.py` through Codon into Cargo `--release` achieves a **>112x speedup** over Python 3.15 (`0.281 s` vs `31.553 s`), landing within the same sub-second order of magnitude as native handwritten Rust (`0.169 s`).
2. **Codon compiles to LLVM native code, not Rust source**: Rather than transpiling `.py` text to `.rs` text, Codon lowers Python directly to LLVM machine code. Linking the generated object file (`--obj --relocation-model=pic`) into Cargo gives Rust binaries native speed via C ABI FFI.
3. **Compiler optimizations matter more than language syntax**: Unoptimized debug builds (`cargo run` at `9.14 s` and `codon run` at `8.03 s`) only give a ~3.5x–4x speedup over CPython. Enabling LLVM release optimizations (`--release`) unlocks the remaining **~32x–40x** leap via loop vectorization and inlining.
4. **Bit-for-bit numerical parity**: Because Python `float` and Codon `float` both map to IEEE-754 `f64`, losses and accuracy match to 6 decimal places across interpreted Python, Codon, and Cargo builds.
5. **Minor PIC/FFI overhead**: Linking into a PIE Rust binary requires position-independent code (`--relocation-model=pic`), adding a small overhead (`0.281 s` in Cargo release vs `0.203 s` in standalone `codon run -release`).

---

## Project Layout

```text
.
├── codontool/
│   └── task.py          # Pure Python 3-layer MLP forward + backprop workload
├── pylang/              # Python 3.15 virtual environment (managed via uv)
└── rslang/
    ├── Cargo.toml       # Rust package manifest
    ├── build.rs         # Invokes `codon build --obj` on task.py & links libcodonrt
    └── src/main.rs      # Minimal FFI entrypoint calling compiled Python entrypoint
```

---

## Minimal Setup & Reproduction

### 1. High-Level Prerequisites
Install `uv` (for Python 3.15), `rustup`/`cargo` (plus standard `binutils` for `objcopy`/`ar`), and `codon`:

```bash
# 1. Python 3.15 via uv
curl -LsSf https://astral.sh/uv/install.sh | sh
cd pylang && uv venv --python 3.15 && cd ..

# 2. Rust toolchain (Cargo)
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y

# 3. Codon compiler (installs to ~/.codon)
/bin/bash -c "$(curl -fsSL https://exaloop.io/install.sh)"

export PATH="$HOME/.codon/bin:$HOME/.cargo/bin:$HOME/.local/bin:$PATH"
```

### 2. Run & Compare

```bash
# Baseline: Pure Python 3.15
./pylang/.venv/bin/python codontool/task.py

# Cargo Debug (auto-compiles task.py via Codon in debug mode)
cargo run --manifest-path rslang/Cargo.toml

# Cargo Release (auto-compiles task.py via Codon with --release optimizations)
cargo run --release --manifest-path rslang/Cargo.toml

# Direct Codon Release
codon run -release codontool/task.py
```
