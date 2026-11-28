#include "ggml-so8t.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr int kSign[8][8] = {
    { 1, -1, -1, -1, -1, -1, -1, -1},
    { 1,  1, -1,  1, -1,  1,  1, -1},
    { 1,  1,  1, -1, -1, -1,  1,  1},
    { 1, -1,  1,  1, -1,  1, -1,  1},
    { 1,  1,  1,  1,  1, -1, -1, -1},
    { 1, -1,  1, -1,  1,  1,  1, -1},
    { 1, -1, -1,  1,  1, -1,  1,  1},
    { 1,  1, -1, -1,  1,  1, -1,  1},
};

constexpr size_t kGuard = 16; // Keep device data aligned for vector loads and stores.
constexpr float kCanary = 123456.0f;

void require(bool condition, const std::string& message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

void check_cuda(cudaError_t status, const char* expression, int line) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(expression) + " at line " + std::to_string(line) + ": " + cudaGetErrorString(status));
    }
}

#define CUDA_CHECK(expression) check_cuda((expression), #expression, __LINE__)

template <typename T>
class device_buffer {
public:
    explicit device_buffer(size_t count) : count_(count) {
        if (count_ != 0) {
            CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&data_), count_ * sizeof(T)));
        }
    }
    ~device_buffer() { if (data_) cudaFree(data_); }
    device_buffer(const device_buffer&) = delete;
    device_buffer& operator=(const device_buffer&) = delete;

    T* data() const { return data_; }
    void upload(const std::vector<T>& values) {
        require(values.size() == count_, "device buffer size mismatch");
        if (count_ != 0) {
            CUDA_CHECK(cudaMemcpy(data_, values.data(), count_ * sizeof(T), cudaMemcpyHostToDevice));
            // Kernels use a nonblocking stream, so finish default-stream uploads first.
            CUDA_CHECK(cudaStreamSynchronize(nullptr));
        }
    }
    std::vector<T> download() const {
        std::vector<T> values(count_);
        if (count_ != 0) {
            CUDA_CHECK(cudaMemcpy(values.data(), data_, count_ * sizeof(T), cudaMemcpyDeviceToHost));
        }
        return values;
    }

private:
    size_t count_;
    T* data_ = nullptr;
};

template <typename T>
class guarded_output {
public:
    guarded_output(size_t count, T sentinel, T canary) : count_(count), canary_(canary), storage_(count + 2 * kGuard) {
        std::vector<T> initial(count + 2 * kGuard, canary);
        std::fill(initial.begin() + kGuard, initial.end() - kGuard, sentinel);
        storage_.upload(initial);
    }
    T* data() const { return storage_.data() + kGuard; }
    std::vector<T> download(const std::string& label) const {
        const auto values = storage_.download();
        for (size_t i = 0; i < kGuard; ++i) {
            require(std::memcmp(&values[i], &canary_, sizeof(T)) == 0, label + ": output prefix overwritten");
            require(std::memcmp(&values[kGuard + count_ + i], &canary_, sizeof(T)) == 0, label + ": output suffix overwritten");
        }
        return std::vector<T>(values.begin() + kGuard, values.end() - kGuard);
    }

private:
    size_t count_;
    T canary_;
    device_buffer<T> storage_;
};

struct cuda_stream {
    cudaStream_t stream = nullptr;
    cuda_stream() { CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking)); }
    ~cuda_stream() { cudaStreamDestroy(stream); }
    cuda_stream(const cuda_stream&) = delete;
    cuda_stream& operator=(const cuda_stream&) = delete;
};

class temporary_directory {
public:
    temporary_directory() {
        const auto base = std::filesystem::temp_directory_path();
        const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
        for (int attempt = 0; attempt < 100; ++attempt) {
            path_ = base / ("test-so8t-triality-" + std::to_string(stamp) + "-" + std::to_string(attempt));
            if (std::filesystem::create_directory(path_)) {
                return;
            }
        }
        throw std::runtime_error("cannot create a temporary test directory");
    }
    ~temporary_directory() {
        std::error_code error;
        std::filesystem::remove_all(path_, error);
    }
    std::string tensor_path() const { return (path_ / "weights.safetensors").string(); }

private:
    std::filesystem::path path_;
};

void write_plain_safetensors(const std::string& path, const std::string& name, int N, int K, const std::vector<__half>& w_nk) {
    const uint64_t nbytes = static_cast<uint64_t>(w_nk.size()) * sizeof(__half);
    const std::string header = "{\"" + name + "\":{\"dtype\":\"F16\",\"shape\":[" +
                               std::to_string(N) + "," + std::to_string(K) +
                               "],\"data_offsets\":[0," + std::to_string(nbytes) + "]}}";
    const uint64_t header_length = header.size();
    std::ofstream output;
    output.exceptions(std::ios::badbit | std::ios::failbit);
    output.open(path, std::ios::binary);
    output.write(reinterpret_cast<const char*>(&header_length), sizeof(header_length));
    output.write(header.data(), static_cast<std::streamsize>(header.size()));
    output.write(reinterpret_cast<const char*>(w_nk.data()), static_cast<std::streamsize>(nbytes));
    output.close();
}

struct shape {
    int m, k, n;
    std::string label() const {
        return "M=" + std::to_string(m) + " K=" + std::to_string(k) + " N=" + std::to_string(n);
    }
};

void fill_input(std::vector<__half>& values, std::mt19937& rng, bool exact) {
    for (auto& value : values) {
        const float x = exact ? (static_cast<int>(rng() % 5) - 2) / 16.0f : (static_cast<int>(rng() % 2049) - 1024) / 4096.0f;
        value = __float2half(x);
    }
}

double check_triality_outputs(const shape& s, const std::vector<__half>& x, const std::vector<__half>& w,
                              const std::vector<float> (&outputs)[3], double tolerance) {
    const char* names[3] = {"V8", "S8+", "S8-"};
    const int in_groups = s.k / 8;
    double max_error = 0.0;
    for (int row = 0; row < s.m; ++row) {
        for (int og = 0; og < s.n / 8; ++og) {
            double expected[3][8] = {};
            for (int ig = 0; ig < in_groups; ++ig) {
                double xv[8], wv[8];
                for (int e = 0; e < 8; ++e) {
                    xv[e] = __half2float(x[static_cast<size_t>(row) * s.k + ig * 8 + e]);
                    wv[e] = __half2float(w[(static_cast<size_t>(og) * in_groups + ig) * 8 + e]);
                }
                for (int c = 0; c < 8; ++c) {
                    for (int b = 0; b < 8; ++b) {
                        const double sign = kSign[c][b];
                        expected[0][c] += sign * xv[c ^ b] * wv[b];
                        expected[1][c] += sign * xv[c ^ b] * (b == 0 ? wv[b] : -wv[b]);
                        expected[2][c] += sign * wv[c ^ b] * xv[b];
                    }
                }
            }
            for (int t = 0; t < 3; ++t) {
                for (int c = 0; c < 8; ++c) {
                    const size_t index = static_cast<size_t>(row) * s.n + og * 8 + c;
                    const double actual = outputs[t][index];
                    const double error = std::fabs(actual - expected[t][c]);
                    if (!std::isfinite(actual) || error > tolerance) {
                        std::ostringstream message;
                        message.precision(17);
                        message << s.label() << " " << names[t] << " [" << row << "," << og * 8 + c << "]"
                                << " expected=" << expected[t][c] << " actual=" << actual << " tolerance=" << tolerance;
                        throw std::runtime_error(message.str());
                    }
                    max_error = std::max(max_error, error);
                }
            }
        }
    }
    return max_error;
}

void run_triality_case(const shape& s, bool roundtrip, cudaStream_t stream) {
    const int in_groups = s.k / 8, out_groups = s.n / 8;
    const size_t output_count = static_cast<size_t>(s.m) * s.n;
    std::mt19937 rng(2026u);
    std::vector<__half> x(static_cast<size_t>(s.m) * s.k);
    std::vector<__half> w(static_cast<size_t>(out_groups) * in_groups * 8);
    fill_input(x, rng, !roundtrip);
    fill_input(w, rng, !roundtrip);

    // Exact input allocations expose tail reads to compute-sanitizer.
    device_buffer<__half> d_x(x.size()), d_w(w.size());
    d_x.upload(x);
    const float nan = std::numeric_limits<float>::quiet_NaN();
    guarded_output<float> yv(output_count, nan, kCanary), ysp(output_count, nan, kCanary), ysm(output_count, nan, kCanary);

    if (roundtrip) {
        std::vector<__half> dense(static_cast<size_t>(s.n) * s.k);
        for (int og = 0; og < out_groups; ++og) {
            for (int ig = 0; ig < in_groups; ++ig) {
                for (int c = 0; c < 8; ++c) {
                    for (int a = 0; a < 8; ++a) {
                        const float component = __half2float(w[(static_cast<size_t>(og) * in_groups + ig) * 8 + (a ^ c)]);
                        dense[static_cast<size_t>(og * 8 + c) * s.k + ig * 8 + a] = __float2half(kSign[c][a ^ c] * component);
                    }
                }
            }
        }
        temporary_directory temporary;
        const std::string name = "model.layers.0.self_attn.qkv_proj.weight";
        write_plain_safetensors(temporary.tensor_path(), name, s.n, s.k, dense);
        ggml_so8t_safetensors_tensor loaded;
        require(ggml_so8t_load_safetensors_f16_tensor(temporary.tensor_path(), name, loaded), "safetensors load failed");
        require(loaded.name == name && loaded.shape == std::vector<int64_t>{s.n, s.k}, "safetensors metadata mismatch");
        require(loaded.data_f16.size() == dense.size(), "safetensors size mismatch");
        require(std::memcmp(loaded.data_f16.data(), dense.data(), dense.size() * sizeof(__half)) == 0, "safetensors payload mismatch");
        device_buffer<uint16_t> d_dense(loaded.data_f16.size());
        d_dense.upload(loaded.data_f16);
        d_w.upload(std::vector<__half>(w.size(), __ushort_as_half(0x7e00u)));
        ggml_so8t_safetensors_triple_infer_cuda(d_x.data(), reinterpret_cast<const __half*>(d_dense.data()), d_w.data(),
                                               yv.data(), ysp.data(), ysm.data(), s.m, in_groups, out_groups, stream);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaStreamSynchronize(stream));
        const auto projected = d_w.download();
        for (size_t i = 0; i < w.size(); ++i) {
            require(__half_as_ushort(projected[i]) == __half_as_ushort(w[i]), s.label() + ": projected octonion mismatch at " + std::to_string(i));
        }
    } else {
        d_w.upload(w);
        ggml_so8t_triality_triple_tc_gemm_cuda(d_x.data(), d_w.data(), yv.data(), ysp.data(), ysm.data(), s.m, in_groups, out_groups, stream);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaStreamSynchronize(stream));
    }
    const std::vector<float> outputs[3] = {yv.download(s.label() + " V8"), ysp.download(s.label() + " S8+"), ysm.download(s.label() + " S8-")};
    // Dyadic inputs keep all TC products and partial sums exact; the roundtrip also tests general FP16 rounding.
    const double max_error = check_triality_outputs(s, x, w, outputs, roundtrip ? 2e-2 : 1e-6);
    std::cout << "[PASS] " << (roundtrip ? "safetensors " : "triality ") << s.label() << " max_abs_err=" << max_error << "\n";
}

void run_zero_k_case(bool combined, cudaStream_t stream) {
    const shape s = {65, 0, 72};
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const size_t count = static_cast<size_t>(s.m) * s.n;
    guarded_output<float> yv(count, nan, kCanary), ysp(count, nan, kCanary), ysm(count, nan, kCanary);
    if (combined) {
        ggml_so8t_safetensors_triple_infer_cuda(nullptr, nullptr, nullptr, yv.data(), ysp.data(), ysm.data(), s.m, 0, s.n / 8, stream);
    } else {
        ggml_so8t_triality_triple_tc_gemm_cuda(nullptr, nullptr, yv.data(), ysp.data(), ysm.data(), s.m, 0, s.n / 8, stream);
    }
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaStreamSynchronize(stream));
    const std::vector<float> outputs[3] = {yv.download("zero K V8"), ysp.download("zero K S8+"), ysm.download("zero K S8-")};
    check_triality_outputs(s, {}, {}, outputs, 0.0);
    std::cout << "[PASS] " << (combined ? "combined" : "direct") << " zero K clears every output\n";
}

void run_nvfp4_case(int num_octonions, int phase, cudaStream_t stream) {
    const float decoded[16] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
                              -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f};
    const float scales[4] = {0.25f, 0.5f, 1.0f, 2.0f};
    std::vector<block_so8t_oct_nvfp4> blocks((num_octonions + 1) / 2);
    for (size_t b = 0; b < blocks.size(); ++b) {
        blocks[b].scale_f16 = __half_as_ushort(__float2half(scales[b % 4]));
        for (int i = 0; i < 8; ++i) {
            const unsigned int low = (2 * i + 3 * b + phase) & 15u;
            const unsigned int high = (low + 1) & 15u;
            blocks[b].qs[i] = static_cast<uint8_t>(low | (high << 4));
        }
    }
    device_buffer<block_so8t_oct_nvfp4> d_blocks(blocks.size());
    d_blocks.upload(blocks);
    const size_t count = static_cast<size_t>(num_octonions) * 8;
    guarded_output<__half> output(count, __ushort_as_half(0x7e00u), __ushort_as_half(0x6badu));
    ggml_so8t_dequantize_nvfp4_to_oct_f16_cuda(d_blocks.data(), output.data(), num_octonions, stream);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaStreamSynchronize(stream));
    const auto values = output.download("NVFP4 count=" + std::to_string(num_octonions));
    for (size_t i = 0; i < count; ++i) {
        const auto& block = blocks[i / 16];
        const uint8_t code = (block.qs[(i % 16) / 2] >> ((i & 1) * 4)) & 15u;
        const __half expected = __float2half(decoded[code] * __half2float(__ushort_as_half(block.scale_f16)));
        require(std::isfinite(__half2float(values[i])) && __half_as_ushort(values[i]) == __half_as_ushort(expected),
                "NVFP4 count=" + std::to_string(num_octonions) + " phase=" + std::to_string(phase) + " mismatch at " + std::to_string(i));
    }
}

template <typename Operation>
void expect_invalid_argument(const std::string& label, Operation operation) {
    try {
        operation();
    } catch (const std::invalid_argument&) {
        return;
    }
    throw std::runtime_error(label + ": expected std::invalid_argument");
}

void test_host_contract() {
    // These calls must return or throw before touching CUDA, including on hosts without a GPU.
    const int empty_gemm[][3] = {{0, 1, 1}, {1, 1, 0}, {0, 0, 0}};
    for (const auto& dims : empty_gemm) {
        ggml_so8t_triality_triple_tc_gemm_cuda(nullptr, nullptr, nullptr, nullptr, nullptr, dims[0], dims[1], dims[2]);
        ggml_so8t_safetensors_triple_infer_cuda(nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, dims[0], dims[1], dims[2]);
    }
    ggml_so8t_project_safetensors_f16_to_oct_cuda(nullptr, nullptr, 0, 1);
    ggml_so8t_project_safetensors_f16_to_oct_cuda(nullptr, nullptr, 1, 0);
    ggml_so8t_project_safetensors_f16_to_oct_cuda(nullptr, nullptr, 0, 0);
    ggml_so8t_dequantize_nvfp4_to_oct_f16_cuda(nullptr, nullptr, 0);

    const int too_many_groups = std::numeric_limits<int>::max() / 8 + 1;
    const int too_many_rows = 64 * 65535 + 1;
    const int invalid_gemm[][3] = {
        {-1, 1, 1}, {1, -1, 1}, {1, 1, -1}, {0, -1, 0},
        {1, too_many_groups, 1}, {1, 1, too_many_groups}, {1, 46341, 46341},
        {0, too_many_groups, 1}, {0, 46341, 46341},
        {too_many_rows, 1, 1}, {too_many_rows, 1, 0},
    };
    for (const auto& dims : invalid_gemm) {
        expect_invalid_argument("invalid GEMM dimensions", [&] {
            ggml_so8t_triality_triple_tc_gemm_cuda(nullptr, nullptr, nullptr, nullptr, nullptr, dims[0], dims[1], dims[2]);
        });
        expect_invalid_argument("invalid combined dimensions", [&] {
            ggml_so8t_safetensors_triple_infer_cuda(nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, dims[0], dims[1], dims[2]);
        });
    }
    const int invalid_projection[][2] = {
        {-1, 1}, {1, -1}, {0, -1}, {too_many_groups, 1}, {1, too_many_groups}, {46341, 46341},
    };
    for (const auto& dims : invalid_projection) {
        expect_invalid_argument("invalid projection dimensions", [&] {
            ggml_so8t_project_safetensors_f16_to_oct_cuda(nullptr, nullptr, dims[0], dims[1]);
        });
    }
    expect_invalid_argument("negative NVFP4 count", [] {
        ggml_so8t_dequantize_nvfp4_to_oct_f16_cuda(nullptr, nullptr, -1);
    });
}

} // namespace

int main(int argc, char** argv) {
    const bool host_only = argc == 2 && std::string(argv[1]) == "--host-only";
    if (argc != 1 && !host_only) {
        std::cerr << "Usage: " << argv[0] << " [--host-only]\n";
        return 1;
    }
    try {
        test_host_contract();
        if (host_only) {
            std::cout << "[PASS] host dimension validation and empty no-op calls (GPU tests not run)\n";
            return 0;
        }
        int device = 0;
        CUDA_CHECK(cudaGetDevice(&device));
        cudaDeviceProp properties;
        CUDA_CHECK(cudaGetDeviceProperties(&properties, device));
        require(properties.major >= 8, "GPU regression tests require compute capability 8.0 or newer");
        CUDA_CHECK(cudaGetLastError());
        cuda_stream stream;
        const shape cases[] = {
            {1, 8, 8}, {1, 24, 24}, {1, 72, 136},
            {2, 8, 8}, {2, 32, 64}, {2, 40, 72},
            {7, 56, 56}, {7, 64, 120}, {31, 72, 128}, {31, 8, 136},
            {63, 24, 64}, {63, 40, 72}, {64, 32, 64}, {64, 56, 120}, {64, 64, 128},
            {65, 8, 8}, {65, 24, 24}, {65, 40, 56}, {65, 72, 136},
            {127, 32, 64}, {127, 56, 72}, {128, 128, 128}, {128, 72, 120},
            {129, 32, 128}, {129, 64, 136}, {129, 264, 72}, {129, 288, 136},
            {513, 72, 136}, {641, 40, 136},
        };
        for (const auto& s : cases) {
            run_triality_case(s, false, stream.stream);
        }
        for (const auto& s : {shape{1, 24, 24}, shape{65, 40, 72}, shape{128, 128, 128}}) {
            run_triality_case(s, true, stream.stream);
        }
        run_zero_k_case(false, stream.stream);
        run_zero_k_case(true, stream.stream);
        for (int count : {1, 2, 3, 5, 17, 511, 512, 513}) {
            for (int phase : {0, 8}) {
                run_nvfp4_case(count, phase, stream.stream);
            }
        }
        std::cout << "[PASS] all CUDA triality, safetensors, zero K, and NVFP4 regressions on " << properties.name << "\n";
    } catch (const std::exception& error) {
        std::cerr << "[FAIL] " << error.what() << "\n";
        return 1;
    }
    return 0;
}
