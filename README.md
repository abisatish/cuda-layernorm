# CUDA LayerNorm — PyTorch Extension (Forward + Backward)

**What**: Fused LayerNorm forward/backward implemented in CUDA with:
- Welford-style stable stats (fp32 math for fp16/bf16 inputs)
- Block reductions + warp-shuffle tail
- `float4` vectorized I/O (alignment-guarded) with scalar fallback
- Fused affine (gamma, beta)
- PyTorch extension glue + tests + microbenchmarks

**Tested on**: NVIDIA T4 (cloud GPU), CUDA 12.x, PyTorch 2.x

## Build

```bash
pip install torch --extra-index-url https://download.pytorch.org/whl/cu124   # pick a CUDA build matching your driver
python setup.py build_ext --inplace
```

## Quick correctness test

```bash
python tests/test_layernorm.py
```

## Microbench

```bash
python bench/bench_layernorm.py
```

## API

```python
import cuda_layernorm as cln

y, mean, invvar = cln.forward(x, gamma, beta, eps)        # x: [rows,H], gamma/beta: [H]
dx, dgamma, dbeta = cln.backward(x, dy, gamma, mean, invvar)
```

> Note: `dgamma`/`dbeta` are accumulated in `float` for atomicAdd safety.

## Notes

- Vectorization path requires 16-byte alignment and `H % 4 == 0`; otherwise the kernel uses a scalar path.
- This extension expects **contiguous** tensors with layout `[rows, H]` for `x` and 1D `[H]` for `gamma`, `beta`.
- Benchmarks print median and p95 times with proper warmups; report your GPU model with results.# cuda-layernorm
