// Portable HIP (AMD ROCm wave32) / CUDA (NVIDIA warp32) Split-K INT8 GQA FlashDecode kernel.
// Correctness-first kernel supporting head_dim == 128 via vectorized char4 loads and wave32
// warp-shuffle reductions. Verified on AMD ROCm gfx1201 (wave32); CDNA (wave64) and NVIDIA
// CUDA paths are structurally supported and await hardware verification.

#include <torch/extension.h>
#include <c10/core/DeviceGuard.h>
#include <cmath>
#include <cstdint>

#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
#include <hip/hip_runtime.h>
#include <ATen/hip/HIPContext.h>
#include <c10/hip/HIPException.h>
#define HKV_DEVICE_GUARD(dev) const c10::DeviceGuard _hkv_guard(dev)
#define HKV_CURRENT_STREAM() at::hip::getCurrentHIPStream().stream()
#define HKV_KERNEL_CHECK() C10_HIP_CHECK(hipGetLastError())
__device__ __forceinline__ float hkv_warp_sum32(float v) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down(v, offset, 32);
    }
    return v;
}
__device__ __forceinline__ float hkv_warp_bcast0(float v) {
    return __shfl(v, 0, 32);
}
#else
#include <cuda_runtime.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#define HKV_DEVICE_GUARD(dev) const c10::DeviceGuard _hkv_guard(dev)
#define HKV_CURRENT_STREAM() at::cuda::getCurrentCUDAStream().stream()
#define HKV_KERNEL_CHECK() C10_CUDA_KERNEL_LAUNCH_CHECK()
__device__ __forceinline__ float hkv_warp_sum32(float v) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, offset);
    }
    return v;
}
__device__ __forceinline__ float hkv_warp_bcast0(float v) {
    return __shfl_sync(0xffffffffu, v, 0);
}
#endif

constexpr int HKV_D128 = 128;
// Minimum active KV length to dispatch shared-memory GQA KV-reuse (tuned on AMD gfx1201;
// below this threshold, L2 cache already holds K/V and 1-warp-per-Q-head avoids sync overhead).
constexpr int HKV_GQA_REUSE_MIN_ACTIVE = 4096;

// Stage 1: Vectorized char4 + wave32 Split-K INT8 FlashDecode (head_dim == 128)
// Grid: (n_q_heads, split_k), Block: 32 threads (1 wave32; each lane owns 4 dims = 1 char4)
__global__ void hkv_splitk_flash_decode_d128_kernel(
    float* __restrict__ part_out,     // [n_q_heads, split_k, 128]
    float* __restrict__ part_m,       // [n_q_heads, split_k]
    float* __restrict__ part_l,       // [n_q_heads, split_k]
    const float* __restrict__ q,      // [n_q_heads, 128]
    const int8_t* __restrict__ k_q,   // [n_active, n_kv_heads, 128]
    const int8_t* __restrict__ v_q,   // [n_active, n_kv_heads, 128]
    const float* __restrict__ k_sc,   // [n_active, n_kv_heads]
    const float* __restrict__ v_sc,   // [n_active, n_kv_heads]
    int n_kv_heads,
    int gqa_group,
    int n_active,
    int split_k,
    float sm_scale)
{
    const int h = blockIdx.x;
    const int sp = blockIdx.y;
    const int lane = threadIdx.x; // 0..31 -> dims [lane*4 .. lane*4+3]
    const int kv_h = h / gqa_group;

    const float4 q4 = reinterpret_cast<const float4*>(q + (size_t)h * HKV_D128)[lane];

    const int chunk = (n_active + split_k - 1) / split_k;
    const int t_start = sp * chunk;
    const int t_end = min(n_active, t_start + chunk);

    float m_i = -INFINITY;
    float l_i = 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

    for (int t = t_start; t < t_end; ++t) {
        const size_t sc_off = (size_t)t * n_kv_heads + kv_h;
        const size_t kv_base = sc_off * HKV_D128;

        const char4 k4 = reinterpret_cast<const char4*>(k_q + kv_base)[lane];
        const float ks = k_sc[sc_off];
        const float dot_lane = (q4.x * float(k4.x) + q4.y * float(k4.y) +
                                q4.z * float(k4.z) + q4.w * float(k4.w)) * ks;

        float score = hkv_warp_sum32(dot_lane) * sm_scale;
        score = hkv_warp_bcast0(score);

        const float m_new = fmaxf(m_i, score);
        const float alpha = (m_i == -INFINITY) ? 0.0f : expf(m_i - m_new);
        const float beta = expf(score - m_new);

        const char4 v4 = reinterpret_cast<const char4*>(v_q + kv_base)[lane];
        const float bvs = beta * v_sc[sc_off];

        a0 = a0 * alpha + bvs * float(v4.x);
        a1 = a1 * alpha + bvs * float(v4.y);
        a2 = a2 * alpha + bvs * float(v4.z);
        a3 = a3 * alpha + bvs * float(v4.w);
        l_i = l_i * alpha + beta;
        m_i = m_new;
    }

    const size_t po = ((size_t)h * split_k + sp) * HKV_D128 + lane * 4;
    part_out[po + 0] = a0;
    part_out[po + 1] = a1;
    part_out[po + 2] = a2;
    part_out[po + 3] = a3;
    if (lane == 0) {
        part_m[(size_t)h * split_k + sp] = m_i;
        part_l[(size_t)h * split_k + sp] = l_i;
    }
}

// Stage 1b: GQA KV-reuse Split-K INT8 FlashDecode (1 < gqa_group <= 8, head_dim == 128)
// Grid: (n_kv_heads, split_k), Block: 32 * gqa_group threads (gqa_group wave32 warps).
// Warp 0 loads each token's K/V/scales once into shared memory; all gqa_group warps reuse them.
__global__ void hkv_splitk_flash_decode_gqa_d128_kernel(
    float* __restrict__ part_out,     // [n_q_heads, split_k, 128]
    float* __restrict__ part_m,       // [n_q_heads, split_k]
    float* __restrict__ part_l,       // [n_q_heads, split_k]
    const float* __restrict__ q,      // [n_q_heads, 128]
    const int8_t* __restrict__ k_q,   // [n_active, n_kv_heads, 128]
    const int8_t* __restrict__ v_q,   // [n_active, n_kv_heads, 128]
    const float* __restrict__ k_sc,   // [n_active, n_kv_heads]
    const float* __restrict__ v_sc,   // [n_active, n_kv_heads]
    int n_kv_heads,
    int gqa_group,
    int n_active,
    int split_k,
    float sm_scale)
{
    __shared__ char4 sh_k[32];
    __shared__ char4 sh_v[32];
    __shared__ float sh_ks;
    __shared__ float sh_vs;

    const int kv_h = blockIdx.x;
    const int sp = blockIdx.y;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int h = kv_h * gqa_group + warp;

    const float4 q4 = reinterpret_cast<const float4*>(q + (size_t)h * HKV_D128)[lane];

    const int chunk = (n_active + split_k - 1) / split_k;
    const int t_start = sp * chunk;
    const int t_end = min(n_active, t_start + chunk);

    float m_i = -INFINITY;
    float l_i = 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

    for (int t = t_start; t < t_end; ++t) {
        if (warp == 0) {
            const size_t sc_off = (size_t)t * n_kv_heads + kv_h;
            const size_t kv_base = sc_off * HKV_D128;
            sh_k[lane] = reinterpret_cast<const char4*>(k_q + kv_base)[lane];
            sh_v[lane] = reinterpret_cast<const char4*>(v_q + kv_base)[lane];
            if (lane == 0) {
                sh_ks = k_sc[sc_off];
                sh_vs = v_sc[sc_off];
            }
        }
        __syncthreads();

        const char4 k4 = sh_k[lane];
        const float dot_lane = (q4.x * float(k4.x) + q4.y * float(k4.y) +
                                q4.z * float(k4.z) + q4.w * float(k4.w)) * sh_ks;

        float score = hkv_warp_sum32(dot_lane) * sm_scale;
        score = hkv_warp_bcast0(score);

        const float m_new = fmaxf(m_i, score);
        const float alpha = (m_i == -INFINITY) ? 0.0f : expf(m_i - m_new);
        const float beta = expf(score - m_new);

        const char4 v4 = sh_v[lane];
        const float bvs = beta * sh_vs;

        a0 = a0 * alpha + bvs * float(v4.x);
        a1 = a1 * alpha + bvs * float(v4.y);
        a2 = a2 * alpha + bvs * float(v4.z);
        a3 = a3 * alpha + bvs * float(v4.w);
        l_i = l_i * alpha + beta;
        m_i = m_new;
        __syncthreads();
    }

    const size_t po = ((size_t)h * split_k + sp) * HKV_D128 + lane * 4;
    part_out[po + 0] = a0;
    part_out[po + 1] = a1;
    part_out[po + 2] = a2;
    part_out[po + 3] = a3;
    if (lane == 0) {
        part_m[(size_t)h * split_k + sp] = m_i;
        part_l[(size_t)h * split_k + sp] = l_i;
    }
}

// Stage 2: Exact log-sum-exp combine across split_k partials
// Grid: n_q_heads, Block: 128 threads
__global__ void hkv_splitk_combine_d128_kernel(
    float* __restrict__ out,
    const float* __restrict__ part_out,
    const float* __restrict__ part_m,
    const float* __restrict__ part_l,
    int split_k)
{
    const int h = blockIdx.x;
    const int d = threadIdx.x;

    float m_max = -INFINITY;
    for (int sp = 0; sp < split_k; ++sp) {
        m_max = fmaxf(m_max, part_m[(size_t)h * split_k + sp]);
    }

    float l_sum = 0.0f;
    float acc = 0.0f;
    if (m_max > -INFINITY) {
        for (int sp = 0; sp < split_k; ++sp) {
            const float pm = part_m[(size_t)h * split_k + sp];
            if (pm == -INFINITY) continue;
            const float w = expf(pm - m_max);
            l_sum += part_l[(size_t)h * split_k + sp] * w;
            acc += part_out[((size_t)h * split_k + sp) * HKV_D128 + d] * w;
        }
    }
    out[(size_t)h * HKV_D128 + d] = (l_sum > 0.0f) ? (acc / l_sum) : 0.0f;
}

static inline torch::Tensor ensure_aligned(const torch::Tensor& t, size_t alignment) {
    if ((reinterpret_cast<uintptr_t>(t.data_ptr()) % alignment) == 0) {
        return t;
    }
    return t.clone(torch::MemoryFormat::Contiguous);
}

torch::Tensor flash_decode_int8_d128(
    torch::Tensor q,
    torch::Tensor k_q,
    torch::Tensor v_q,
    torch::Tensor k_sc,
    torch::Tensor v_sc,
    double sm_scale,
    int64_t split_k)
{
    TORCH_CHECK(q.is_cuda(), "q must be on CUDA/ROCm device");
    const auto dev = q.device();
    TORCH_CHECK(k_q.device() == dev && v_q.device() == dev && k_sc.device() == dev && v_sc.device() == dev,
                "all input tensors must reside on the same CUDA/ROCm device as q");
    TORCH_CHECK(k_q.scalar_type() == torch::kInt8 && v_q.scalar_type() == torch::kInt8,
                "k_q and v_q must have dtype torch.int8");
    TORCH_CHECK(q.dim() == 2 && q.size(1) == HKV_D128, "q must be [n_q_heads, 128]");
    TORCH_CHECK(k_q.dim() == 3 && k_q.size(2) == HKV_D128, "k_q must be [n_active, n_kv_heads, 128]");
    TORCH_CHECK(v_q.sizes() == k_q.sizes(), "v_q shape must match k_q");
    TORCH_CHECK(k_sc.dim() == 2 && k_sc.size(0) == k_q.size(0) && k_sc.size(1) == k_q.size(1),
                "k_sc must be [n_active, n_kv_heads]");
    TORCH_CHECK(v_sc.sizes() == k_sc.sizes(), "v_sc shape must match k_sc");

    HKV_DEVICE_GUARD(dev);

    const int n_q_heads = static_cast<int>(q.size(0));
    const int n_active = static_cast<int>(k_q.size(0));
    const int n_kv_heads = static_cast<int>(k_q.size(1));
    TORCH_CHECK(n_q_heads > 0 && n_kv_heads > 0 && (n_q_heads % n_kv_heads) == 0,
                "n_q_heads must be a positive multiple of n_kv_heads");
    const int gqa_group = n_q_heads / n_kv_heads;
    const int sk = static_cast<int>(
        std::max<int64_t>(1, std::min<int64_t>({split_k, std::max<int64_t>(1, n_active), int64_t(65535)})));

    auto q_f = ensure_aligned(q.to(torch::kFloat32).contiguous(), 16);
    auto kq_c = ensure_aligned(k_q.contiguous(), 4);
    auto vq_c = ensure_aligned(v_q.contiguous(), 4);
    auto ksc_f = k_sc.to(torch::kFloat32).contiguous();
    auto vsc_f = v_sc.to(torch::kFloat32).contiguous();

    auto opts = q_f.options();
    auto out = torch::empty({n_q_heads, HKV_D128}, opts);
    if (n_active == 0) {
        out.zero_();
        return out;
    }

    auto part_out = torch::empty({n_q_heads, sk, HKV_D128}, opts);
    auto part_m = torch::empty({n_q_heads, sk}, opts);
    auto part_l = torch::empty({n_q_heads, sk}, opts);

    auto stream = HKV_CURRENT_STREAM();
    if (gqa_group > 1 && gqa_group <= 8 && n_active >= HKV_GQA_REUSE_MIN_ACTIVE) {
        dim3 grid(n_kv_heads, sk);
        hkv_splitk_flash_decode_gqa_d128_kernel<<<grid, 32 * gqa_group, 0, stream>>>(
            part_out.data_ptr<float>(),
            part_m.data_ptr<float>(),
            part_l.data_ptr<float>(),
            q_f.data_ptr<float>(),
            kq_c.data_ptr<int8_t>(),
            vq_c.data_ptr<int8_t>(),
            ksc_f.data_ptr<float>(),
            vsc_f.data_ptr<float>(),
            n_kv_heads,
            gqa_group,
            n_active,
            sk,
            static_cast<float>(sm_scale));
    } else {
        dim3 grid(n_q_heads, sk);
        hkv_splitk_flash_decode_d128_kernel<<<grid, 32, 0, stream>>>(
            part_out.data_ptr<float>(),
            part_m.data_ptr<float>(),
            part_l.data_ptr<float>(),
            q_f.data_ptr<float>(),
            kq_c.data_ptr<int8_t>(),
            vq_c.data_ptr<int8_t>(),
            ksc_f.data_ptr<float>(),
            vsc_f.data_ptr<float>(),
            n_kv_heads,
            gqa_group,
            n_active,
            sk,
            static_cast<float>(sm_scale));
    }
    HKV_KERNEL_CHECK();

    hkv_splitk_combine_d128_kernel<<<n_q_heads, HKV_D128, 0, stream>>>(
        out.data_ptr<float>(),
        part_out.data_ptr<float>(),
        part_m.data_ptr<float>(),
        part_l.data_ptr<float>(),
        sk);
    HKV_KERNEL_CHECK();

    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("flash_decode_int8_d128", &flash_decode_int8_d128,
          "Portable HIP/CUDA Split-K INT8 GQA FlashDecode (head_dim=128)");
}
