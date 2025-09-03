import torch
torch.manual_seed(0)
device = "cuda"

import cuda_layernorm as cln

def run_once(rows=32, H=4096, dtype=torch.float16, eps=1e-5):
    x = torch.randn(rows, H, device=device, dtype=dtype, requires_grad=True)
    gamma = torch.randn(H, device=device, dtype=dtype, requires_grad=True)
    beta  = torch.randn(H, device=device, dtype=dtype, requires_grad=True)

    # ours
    y, mean, invvar = cln.forward(x, gamma, beta, eps)
    dy = torch.randn_like(y)
    dx, dgamma, dbeta = cln.backward(x, dy, gamma, mean, invvar)

    # torch baseline
    x_t = x.detach().clone().requires_grad_(True)
    gamma_t = gamma.detach().clone().requires_grad_(True)
    beta_t  = beta.detach().clone().requires_grad_(True)
    y_t = torch.layer_norm(x_t, (H,), weight=gamma_t, bias=beta_t, eps=eps)
    y_t.backward(dy)

    with torch.no_grad():
        def maxdiff(a,b):
            return (a.float() - b.float()).abs().max().item()

        print("fwd max |y - y_ref|:", maxdiff(y, y_t))
        print("bwd max |dx - dx_ref|:", maxdiff(dx, x_t.grad))
        print("bwd max |dgamma - dgamma_ref|:", maxdiff(dgamma, gamma_t.grad))
        print("bwd max |dbeta - dbeta_ref|:", maxdiff(dbeta, beta_t.grad))

        tol = 5e-3 if dtype==torch.float16 or dtype==torch.bfloat16 else 1e-5
        assert maxdiff(y, y_t) < tol
        assert maxdiff(dx, x_t.grad) < tol
        assert maxdiff(dgamma, gamma_t.grad) < tol
        assert maxdiff(dbeta, beta_t.grad) < tol

if __name__ == "__main__":
    for dt in [torch.float16, torch.bfloat16, torch.float32]:
        run_once(dtype=dt)
    print("All good!")