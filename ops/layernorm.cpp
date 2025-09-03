#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>

void layernorm_forward_cuda(
    const at::Tensor& x, const at::Tensor& gamma, const at::Tensor& beta,
    at::Tensor& y, at::Tensor& mean, at::Tensor& invvar, float eps);
void layernorm_backward_cuda(
    const at::Tensor& x, const at::Tensor& dy, const at::Tensor& gamma,
    const at::Tensor& mean, const at::Tensor& invvar,
    at::Tensor& dx, at::Tensor& dgamma, at::Tensor& dbeta);

static void check_forward_inputs(const at::Tensor& x,
                                 const c10::optional<at::Tensor>& gamma_opt,
                                 const c10::optional<at::Tensor>& beta_opt) {
  TORCH_CHECK(x.is_cuda(), "x must be CUDA");
  TORCH_CHECK(x.dim() == 2, "x must be [rows, H]");
  TORCH_CHECK(x.is_contiguous(), "x must be contiguous");
  auto H = x.size(1);
  if (gamma_opt.has_value()) {
    auto g = gamma_opt.value();
    TORCH_CHECK(g.is_cuda() && g.is_contiguous(), "gamma must be CUDA contiguous");
    TORCH_CHECK(g.dim()==1 && g.size(0)==H, "gamma must be [H]");
  }
  if (beta_opt.has_value()) {
    auto b = beta_opt.value();
    TORCH_CHECK(b.is_cuda() && b.is_contiguous(), "beta must be CUDA contiguous");
    TORCH_CHECK(b.dim()==1 && b.size(0)==H, "beta must be [H]");
  }
}

std::vector<at::Tensor> layernorm_forward(
    at::Tensor x, c10::optional<at::Tensor> gamma_opt,
    c10::optional<at::Tensor> beta_opt, double eps)
{
  check_forward_inputs(x, gamma_opt, beta_opt);
  const auto H = x.size(1);
  auto gamma = gamma_opt.has_value() ? gamma_opt.value() : at::Tensor();
  auto beta  = beta_opt.has_value()  ? beta_opt.value()  : at::Tensor();

  auto y      = at::empty_like(x);
  auto mean   = at::empty({x.size(0)}, x.options().dtype(at::kFloat));
  auto invvar = at::empty({x.size(0)}, x.options().dtype(at::kFloat));

  layernorm_forward_cuda(x, gamma, beta, y, mean, invvar, static_cast<float>(eps));
  AT_CUDA_CHECK(cudaGetLastError());
  return {y, mean, invvar};
}

std::vector<at::Tensor> layernorm_backward(
    at::Tensor x, at::Tensor dy, c10::optional<at::Tensor> gamma_opt,
    at::Tensor mean, at::Tensor invvar)
{
  TORCH_CHECK(x.is_cuda() && dy.is_cuda(), "x, dy must be CUDA");
  TORCH_CHECK(x.is_contiguous() && dy.is_contiguous(), "x, dy must be contiguous");
  TORCH_CHECK(x.sizes() == dy.sizes(), "x, dy shape mismatch");
  TORCH_CHECK(mean.is_cuda() && invvar.is_cuda(), "mean/invvar must be CUDA");
  TORCH_CHECK(mean.dtype() == at::kFloat && invvar.dtype() == at::kFloat, "mean/invvar must be float");
  const auto H = x.size(1);

  auto gamma = gamma_opt.has_value() ? gamma_opt.value() : at::Tensor();
  if (gamma.defined()) {
    TORCH_CHECK(gamma.is_cuda() && gamma.is_contiguous(), "gamma must be CUDA contiguous");
    TORCH_CHECK(gamma.dim()==1 && gamma.size(0)==H, "gamma must be [H]");
  }

  auto dx = at::empty_like(x);
  // dgamma/dbeta in float for safe atomics
  at::Tensor dgamma, dbeta;
  if (gamma.defined()) {
    dgamma = at::zeros({H}, x.options().dtype(at::kFloat).device(x.device()));
    dbeta  = at::zeros({H}, x.options().dtype(at::kFloat).device(x.device()));
  }

  layernorm_backward_cuda(x, dy, gamma, mean, invvar, dx, dgamma, dbeta);
  AT_CUDA_CHECK(cudaGetLastError());

  return {dx, dgamma, dbeta};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("forward", &layernorm_forward, "LayerNorm forward (CUDA)");
  m.def("backward", &layernorm_backward, "LayerNorm backward (CUDA)");
}