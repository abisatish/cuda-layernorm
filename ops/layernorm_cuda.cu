#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <stdint.h>

// ---- Helpers: type conversions ----
template <typename T>
__device__ inline float to_float(T x);
template <> __device__ inline float to_float(float x) { return x; }
template <> __device__ inline float to_float(half x) { return __half2float(x); }
template <> __device__ inline float to_float(__nv_bfloat16 x) { return __bfloat162float(x); }

template <typename T>
__device__ inline T from_float(float x);
template <> __device__ inline float from_float(float x) { return x; }
template <> __device__ inline half from_float(float x) { return __float2half(x); }
template <> __device__ inline __nv_bfloat16 from_float(float x) { return __float2bfloat16(x); }

template <typename T>
struct Vec4 { T x,y,z,w; };

template <typename T>
__device__ inline Vec4<T> load4(const T* p) {
  return *reinterpret_cast<const Vec4<T>*>(p);
}
template <typename T>
__device__ inline void store4(T* p, const Vec4<T>& v) {
  *reinterpret_cast<Vec4<T>*>(p) = v;
}

// ---- Forward kernel ----
template <typename T>
__global__ void layernorm_forward_kernel(
    const T* __restrict__ x,      // [rows,H]
    const T* __restrict__ gamma,  // [H] or null
    const T* __restrict__ beta,   // [H] or null
    T* __restrict__ y,            // [rows,H]
    float* __restrict__ mean,     // [rows]
    float* __restrict__ invvar,   // [rows]
    int rows, int H, float eps, bool use_vec4)
{
  int row = blockIdx.x;
  if (row >= rows) return;

  const T* x_row = x + (size_t)row * H;
  T*       y_row = y + (size_t)row * H;

  extern __shared__ float smem[];
  float* s_sum   = smem;
  float* s_sumsq = smem + blockDim.x;

  int tid = threadIdx.x;
  int H4 = H >> 2;

  float local_sum = 0.f, local_sumsq = 0.f;

  if (use_vec4) {
    for (int i = tid; i < H4; i += blockDim.x) {
      int idx = i << 2;
      auto vx = load4(x_row + idx);
      float a = to_float(vx.x), b = to_float(vx.y);
      float c = to_float(vx.z), d = to_float(vx.w);
      local_sum   += (a + b + c + d);
      local_sumsq += (a*a + b*b + c*c + d*d);
    }
    // remainder should be 0 when use_vec4==true (H%4==0), but keep guard
    for (int i = (H4<<2) + tid; i < H; i += blockDim.x) {
      float v = to_float(x_row[i]);
      local_sum += v;
      local_sumsq += v*v;
    }
  } else {
    for (int i = tid; i < H; i += blockDim.x) {
      float v = to_float(x_row[i]);
      local_sum += v;
      local_sumsq += v*v;
    }
  }

  s_sum[tid] = local_sum;
  s_sumsq[tid] = local_sumsq;
  __syncthreads();

  // block reduce to 32
  for (int s = blockDim.x >> 1; s >= 32; s >>= 1) {
    if (tid < s) {
      s_sum[tid]   += s_sum[tid + s];
      s_sumsq[tid] += s_sumsq[tid + s];
    }
    __syncthreads();
  }
  // warp shuffle tail
  float v1 = s_sum[tid];
  float v2 = s_sumsq[tid];
  if (tid < 32) {
    #pragma unroll
    for (int ofs = 16; ofs > 0; ofs >>= 1) {
      v1 += __shfl_down_sync(0xffffffff, v1, ofs);
      v2 += __shfl_down_sync(0xffffffff, v2, ofs);
    }
    if (tid == 0) {
      s_sum[0] = v1;
      s_sumsq[0] = v2;
    }
  }
  __syncthreads();

  float mu = s_sum[0] / H;
  float var = fmaxf(s_sumsq[0] / H - mu*mu, 0.f);
  float inv_std = rsqrtf(var + eps);

  if (tid == 0) {
    mean[row] = mu;
    invvar[row] = inv_std;
  }
  __syncthreads();

  // Normalize + affine
  if (use_vec4) {
    for (int i = tid; i < H4; i += blockDim.x) {
      int idx = i << 2;
      auto vx = load4(x_row + idx);
      float a = (to_float(vx.x) - mu) * inv_std;
      float b = (to_float(vx.y) - mu) * inv_std;
      float c = (to_float(vx.z) - mu) * inv_std;
      float d = (to_float(vx.w) - mu) * inv_std;
      if (gamma) {
        auto vg = load4(gamma + idx);
        a *= to_float(vg.x); b *= to_float(vg.y);
        c *= to_float(vg.z); d *= to_float(vg.w);
      }
      if (beta) {
        auto vb = load4(beta + idx);
        a += to_float(vb.x); b += to_float(vb.y);
        c += to_float(vb.z); d += to_float(vb.w);
      }
      store4(y_row + idx, Vec4<T>{from_float<T>(a), from_float<T>(b), from_float<T>(c), from_float<T>(d)});
    }
    for (int i = (H4<<2) + tid; i < H; i += blockDim.x) {
      float v = (to_float(x_row[i]) - mu) * inv_std;
      if (gamma) v *= to_float(gamma[i]);
      if (beta)  v += to_float(beta[i]);
      y_row[i] = from_float<T>(v);
    }
  } else {
    for (int i = tid; i < H; i += blockDim.x) {
      float v = (to_float(x_row[i]) - mu) * inv_std;
      if (gamma) v *= to_float(gamma[i]);
      if (beta)  v += to_float(beta[i]);
      y_row[i] = from_float<T>(v);
    }
  }
}

// ---- Backward kernel ----
template <typename T>
__global__ void layernorm_backward_kernel(
    const T* __restrict__ x,      // [rows,H]
    const T* __restrict__ dy,     // [rows,H]
    const T* __restrict__ gamma,  // [H] or null
    const float* __restrict__ mean,   // [rows]
    const float* __restrict__ invvar, // [rows]
    T* __restrict__ dx,           // [rows,H]
    float* __restrict__ dgamma,   // [H] or null (fp32)
    float* __restrict__ dbeta,    // [H] or null (fp32)
    int rows, int H, bool use_vec4)
{
  int row = blockIdx.x;
  if (row >= rows) return;

  const T* x_row  = x  + (size_t)row * H;
  const T* dy_row = dy + (size_t)row * H;
  T*       dx_row = dx + (size_t)row * H;

  extern __shared__ float smem[];
  float* s1 = smem;                    // sum(dy)
  float* s2 = smem + blockDim.x;       // sum(dy * xhat)

  int tid = threadIdx.x;
  int H4 = H >> 2;

  float mu  = mean[row];
  float inv = invvar[row];

  float local_sum_dy = 0.f;
  float local_sum_dy_xhat = 0.f;

  if (use_vec4) {
    for (int i = tid; i < H4; i += blockDim.x) {
      int idx = i << 2;
      auto vx  = load4(x_row + idx);
      auto vdy = load4(dy_row + idx);
      float x0 = (to_float(vx.x) - mu) * inv;
      float x1 = (to_float(vx.y) - mu) * inv;
      float x2 = (to_float(vx.z) - mu) * inv;
      float x3 = (to_float(vx.w) - mu) * inv;

      float g0=1.f,g1=1.f,g2=1.f,g3=1.f;
      if (gamma) {
        auto vg = load4(gamma + idx);
        g0 = to_float(vg.x); g1 = to_float(vg.y);
        g2 = to_float(vg.z); g3 = to_float(vg.w);
      }
      float dy0 = to_float(vdy.x) * g0;
      float dy1 = to_float(vdy.y) * g1;
      float dy2 = to_float(vdy.z) * g2;
      float dy3 = to_float(vdy.w) * g3;

      local_sum_dy      += (dy0 + dy1 + dy2 + dy3);
      local_sum_dy_xhat += (dy0*x0 + dy1*x1 + dy2*x2 + dy3*x3);
    }
    for (int i = (H4<<2) + tid; i < H; i += blockDim.x) {
      float xhat = (to_float(x_row[i]) - mu) * inv;
      float g = gamma ? to_float(gamma[i]) : 1.f;
      float d = to_float(dy_row[i]) * g;
      local_sum_dy += d;
      local_sum_dy_xhat += d * xhat;
    }
  } else {
    for (int i = tid; i < H; i += blockDim.x) {
      float xhat = (to_float(x_row[i]) - mu) * inv;
      float g = gamma ? to_float(gamma[i]) : 1.f;
      float d = to_float(dy_row[i]) * g;
      local_sum_dy += d;
      local_sum_dy_xhat += d * xhat;
    }
  }

  s1[tid] = local_sum_dy;
  s2[tid] = local_sum_dy_xhat;
  __syncthreads();

  for (int s = blockDim.x >> 1; s >= 32; s >>= 1) {
    if (tid < s) {
      s1[tid] += s1[tid + s];
      s2[tid] += s2[tid + s];
    }
    __syncthreads();
  }
  float v1 = s1[tid], v2 = s2[tid];
  if (tid < 32) {
    #pragma unroll
    for (int ofs = 16; ofs > 0; ofs >>= 1) {
      v1 += __shfl_down_sync(0xffffffff, v1, ofs);
      v2 += __shfl_down_sync(0xffffffff, v2, ofs);
    }
    if (tid == 0) { s1[0] = v1; s2[0] = v2; }
  }
  __syncthreads();

  float mean_dy = s1[0] / H;
  float mean_dy_xhat = s2[0] / H;

  // write dx and accumulate dgamma/dbeta
  if (use_vec4) {
    for (int i = tid; i < H4; i += blockDim.x) {
      int idx = i << 2;
      auto vx  = load4(x_row + idx);
      auto vdy = load4(dy_row + idx);

      float x0 = (to_float(vx.x) - mu) * inv;
      float x1 = (to_float(vx.y) - mu) * inv;
      float x2 = (to_float(vx.z) - mu) * inv;
      float x3 = (to_float(vx.w) - mu) * inv;

      float g0=1.f,g1=1.f,g2=1.f,g3=1.f;
      if (gamma) {
        auto vg = load4(gamma + idx);
        g0 = to_float(vg.x); g1 = to_float(vg.y);
        g2 = to_float(vg.z); g3 = to_float(vg.w);
      }
      float dy0 = to_float(vdy.x) * g0;
      float dy1 = to_float(vdy.y) * g1;
      float dy2 = to_float(vdy.z) * g2;
      float dy3 = to_float(vdy.w) * g3;

      auto f = [&](float d, float xhat){ return (d - mean_dy - xhat*mean_dy_xhat) * inv; };
      store4(dx_row + idx, Vec4<T>{
        from_float<T>(f(dy0,x0)),
        from_float<T>(f(dy1,x1)),
        from_float<T>(f(dy2,x2)),
        from_float<T>(f(dy3,x3))
      });

      if (dgamma) {
        atomicAdd(&dgamma[idx+0], dy0 * x0);
        atomicAdd(&dgamma[idx+1], dy1 * x1);
        atomicAdd(&dgamma[idx+2], dy2 * x2);
        atomicAdd(&dgamma[idx+3], dy3 * x3);
      }
      if (dbeta) {
        atomicAdd(&dbeta[idx+0], dy0);
        atomicAdd(&dbeta[idx+1], dy1);
        atomicAdd(&dbeta[idx+2], dy2);
        atomicAdd(&dbeta[idx+3], dy3);
      }
    }
    for (int i = (H4<<2) + tid; i < H; i += blockDim.x) {
      float xhat = (to_float(x_row[i]) - mu) * inv;
      float g = gamma ? to_float(gamma[i]) : 1.f;
      float d = to_float(dy_row[i]) * g;
      float val = (d - mean_dy - xhat * mean_dy_xhat) * inv;
      dx_row[i] = from_float<T>(val);
      if (dgamma) atomicAdd(&dgamma[i], d * xhat);
      if (dbeta)  atomicAdd(&dbeta[i], d);
    }
  } else {
    for (int i = tid; i < H; i += blockDim.x) {
      float xhat = (to_float(x_row[i]) - mu) * inv;
      float g = gamma ? to_float(gamma[i]) : 1.f;
      float d = to_float(dy_row[i]) * g;
      float val = (d - mean_dy - xhat * mean_dy_xhat) * inv;
      dx_row[i] = from_float<T>(val);
      if (dgamma) atomicAdd(&dgamma[i], d * xhat);
      if (dbeta)  atomicAdd(&dbeta[i], d);
    }
  }
}

// ---- Launchers ----
template <typename T>
void layernorm_forward_launcher(
    const at::Tensor& x, const at::Tensor& gamma, const at::Tensor& beta,
    at::Tensor& y, at::Tensor& mean, at::Tensor& invvar, float eps)
{
  const int rows = x.size(0);
  const int H    = x.size(1);
  dim3 grid(rows);
  int block = (H >= 2048) ? 512 : 256;
  size_t smem = 2 * block * sizeof(float);

  const T* px = x.data_ptr<T>();
  const T* pg = gamma.defined() ? gamma.data_ptr<T>() : nullptr;
  const T* pb = beta.defined()  ? beta.data_ptr<T>()  : nullptr;
  T* py = y.data_ptr<T>();
  float* pmean = mean.data_ptr<float>();
  float* pinv  = invvar.data_ptr<float>();

  auto addr_aligned_16 = [](const void* p){ return (reinterpret_cast<uintptr_t>(p) & 0xF) == 0; };
  bool can_vec4 = (H % 4 == 0) && addr_aligned_16(px) && addr_aligned_16(py) &&
                  (!pg || addr_aligned_16(pg)) && (!pb || addr_aligned_16(pb));

  layernorm_forward_kernel<T><<<grid, block, smem, at::cuda::getCurrentCUDAStream()>>>(
      px, pg, pb, py, pmean, pinv, rows, H, eps, can_vec4);
}

template <typename T>
void layernorm_backward_launcher(
    const at::Tensor& x, const at::Tensor& dy, const at::Tensor& gamma,
    const at::Tensor& mean, const at::Tensor& invvar,
    at::Tensor& dx, at::Tensor& dgamma, at::Tensor& dbeta)
{
  const int rows = x.size(0);
  const int H    = x.size(1);
  dim3 grid(rows);
  int block = (H >= 2048) ? 512 : 256;
  size_t smem = 2 * block * sizeof(float);

  const T* px  = x.data_ptr<T>();
  const T* pdy = dy.data_ptr<T>();
  const T* pg  = gamma.defined() ? gamma.data_ptr<T>() : nullptr;
  T* pdx       = dx.data_ptr<T>();
  float* pdg   = dgamma.defined() ? dgamma.data_ptr<float>() : nullptr;
  float* pdb   = dbeta.defined()  ? dbeta.data_ptr<float>()  : nullptr;

  auto addr_aligned_16 = [](const void* p){ return (reinterpret_cast<uintptr_t>(p) & 0xF) == 0; };
  bool can_vec4 = (H % 4 == 0) && addr_aligned_16(px) && addr_aligned_16(pdx) &&
                  (!pg || addr_aligned_16(pg));

  layernorm_backward_kernel<T><<<grid, block, smem, at::cuda::getCurrentCUDAStream()>>>(
      px, pdy, pg, mean.data_ptr<float>(), invvar.data_ptr<float>(),
      pdx, pdg, pdb, rows, H, can_vec4);
}

// ---- C wrappers for pybind ----
extern "C" {
void layernorm_forward_cuda(
    const at::Tensor& x, const at::Tensor& gamma, const at::Tensor& beta,
    at::Tensor& y, at::Tensor& mean, at::Tensor& invvar, float eps) {
  if (x.scalar_type() == at::kFloat) {
    layernorm_forward_launcher<float>(x, gamma, beta, y, mean, invvar, eps);
  } else if (x.scalar_type() == at::kHalf) {
    layernorm_forward_launcher<half>(x, gamma, beta, y, mean, invvar, eps);
  } else if (x.scalar_type() == at::kBFloat16) {
    layernorm_forward_launcher<__nv_bfloat16>(x, gamma, beta, y, mean, invvar, eps);
  } else {
    TORCH_CHECK(false, "Unsupported dtype");
  }
}

void layernorm_backward_cuda(
    const at::Tensor& x, const at::Tensor& dy, const at::Tensor& gamma,
    const at::Tensor& mean, const at::Tensor& invvar,
    at::Tensor& dx, at::Tensor& dgamma, at::Tensor& dbeta) {
  if (x.scalar_type() == at::kFloat) {
    layernorm_backward_launcher<float>(x, dy, gamma, mean, invvar, dx, dgamma, dbeta);
  } else if (x.scalar_type() == at::kHalf) {
    layernorm_backward_launcher<half>(x, dy, gamma, mean, invvar, dx, dgamma, dbeta);
  } else if (x.scalar_type() == at::kBFloat16) {
    layernorm_backward_launcher<__nv_bfloat16>(x, dy, gamma, mean, invvar, dx, dgamma, dbeta);
  } else {
    TORCH_CHECK(false, "Unsupported dtype");
  }
}
}