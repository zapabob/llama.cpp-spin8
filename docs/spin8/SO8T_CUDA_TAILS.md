# SO8T CUDA tails and single-token execution

This change applies to the standalone SO8T API introduced by [PR #1](https://github.com/zapabob/llama.cpp-spin8/pull/1), based on commit `ccbb41e7488b91d2f8ea9a4f5e5dd3887f1c1f78`.

## Supported shapes

The API accepts contiguous tensors with these shapes:

| Tensor | Shape | Element type |
| --- | --- | --- |
| Input | `[M, K]` | FP16 |
| Octonion weights | `[out_groups, in_groups, 8]` | FP16 |
| Each of the three outputs | `[M, N]` | FP32 |
| Dense weights for projection | `[N, K]` | FP16 |

`K = 8 * in_groups` and `N = 8 * out_groups`. The group-based API still requires complete eight-component octonions. It does not represent an arbitrary feature dimension such as `K = 10`.

`M` can be any integer from zero to `64 * 65535` (4,194,240), inclusive. The upper bound follows the two-dimensional launch's CUDA `grid.y` limit. Each group count must be non-negative and at most `INT_MAX / 8`; their product must be at most `INT_MAX`. Invalid dimensions throw `std::invalid_argument` before submitting work to CUDA.

There is no requirement for `M` or `N` to be divisible by 64, or for `K` to be divisible by 32. The caller allocates the logical tensor sizes without padding. The input base address must be 16-byte aligned and output base addresses must be 8-byte aligned; `cudaMalloc` satisfies both requirements.

The supplied stream controls all device work. Calls remain asynchronous. Inputs, weights, scratch space and outputs must remain valid until the stream has finished using them.

## Execution paths

- `M == 0` or `out_groups == 0`: no work is submitted. Null data pointers are allowed for these empty operations.
- `in_groups == 0` with non-empty outputs: all three outputs are set to zero on the supplied stream.
- `M == 1`: a dedicated GEMV kernel accumulates all three products in FP32. Each warp computes one output octonion; four sets of eight lanes divide the input groups and reduce their partial sums.
- `M > 1`: the existing 64-by-64-by-32 Tensor Core kernel uses ceiling tile counts. Invalid input chunks are zero-filled with `cp.async`, invalid weight groups load zero while every shuffle lane participates, and output stores check their logical row and column bounds. Compile this path for SM80 or newer and run it on a compatible GPU.

The Tensor Core path retains its FP16 accumulation with periodic FP32 promotion. The GEMV path has a different summation order and FP32 accumulation, so arbitrary floating-point inputs need not produce bitwise identical results between the two paths. No speedup is asserted without device measurements.

For token-by-token execution, project or dequantise unchanged weights once, retain the resulting octonion buffer, then call `ggml_so8t_triality_triple_tc_gemm_cuda` with `M = 1` for each input. Calling `ggml_so8t_safetensors_triple_infer_cuda` repeats projection on every call.

## NVFP4 tails

`ggml_so8t_dequantize_nvfp4_to_oct_f16_cuda` accepts odd octonion counts. The input contains `ceil(num_octonions / 2)` complete blocks, and the output contains exactly `num_octonions * 8` FP16 elements. For an odd count, only the first octonion in the final block is written. The unused second octonion is ignored.

Zero octonions is a no-op; a negative count throws `std::invalid_argument`.

## Regression tests

`tests/test-so8t-triality.cu` is a standalone CUDA test. The test covers single-token GEMV, short and partial Tensor Core tiles, the short final swizzle group, reduction lengths spanning the FP32 promotion boundary, safetensors projection/inference, odd NVFP4 counts, zero dimensions and invalid dimensions.

Every output element is checked against an independent FP64 CPU reference. Exact dyadic input cases isolate indexing defects from FP16 rounding. Separate random-FP16 projection/inference cases retain a tolerance for the Tensor Core accumulation. Outputs start with non-finite sentinels and have guards on both sides; input allocations use their exact logical sizes. CUDA API and launch errors cause a test failure.

Build and run from the repository root. For an RTX 5060 Ti, use a CUDA toolkit supporting `sm_120`:

```sh
mkdir -p build-so8t
nvcc -std=c++17 -O2 -lineinfo -arch=sm_120 -extended-lambda -Iggml/include tests/test-so8t-triality.cu ggml/src/ggml-cuda/so8t-triality.cu -o build-so8t/test-so8t-triality
./build-so8t/test-so8t-triality --host-only
./build-so8t/test-so8t-triality
compute-sanitizer --tool memcheck --error-exitcode 1 ./build-so8t/test-so8t-triality
compute-sanitizer --tool racecheck --error-exitcode 1 ./build-so8t/test-so8t-triality
compute-sanitizer --tool synccheck --error-exitcode 1 ./build-so8t/test-so8t-triality
```

Use `-arch=sm_86` for an RTX 3080. On Windows, run `nvcc` in a configured Visual Studio developer shell, create `build-so8t` beforehand and give the output an `.exe` suffix. The compile invocation is otherwise the same. The test is not registered in the project's CTest configuration; the commands above run it directly.

`--host-only` checks dimension rejection and empty-call behaviour without querying or requiring a GPU. It does not execute kernels. A successful compilation, host-only run or address-model check does not establish device numerical correctness or the absence of GPU races. Run the normal test and Compute Sanitizer on a supported GPU before treating the patch as validated for deployment.

## Integration boundary

PR #1 exposes these functions as a standalone API. It does not wire them into the normal llama.cpp graph or token-decoding path. This patch adds shape support to that API; using it in `llama-cli` or `llama-server` still requires graph/backend integration and model-level validation.

Dense-to-octonion projection retains its original semantics. Exact recovery in a structured synthetic fixture does not imply lossless conversion of arbitrary dense model weights.

## Implementation references

- [NVIDIA CUTLASS SM80 memory primitives](https://github.com/NVIDIA/cutlass/blob/main/include/cutlass/arch/memory_sm80.h): predicated zero-fill with a zero `src-size` in `cp.async`.
- [CUDA C++ Programming Guide, warp shuffle functions](https://docs.nvidia.com/cuda/archive/12.5.1/cuda-c-programming-guide/index.html#warp-shuffle-functions): participation and mask requirements for synchronised shuffle instructions.
