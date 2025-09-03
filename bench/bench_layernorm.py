import torch, time, statistics, os
import cuda_layernorm as cln

device = "cuda"
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

def bench(fn, iters=100, warmup=20):
    for _ in range(warmup):
        fn(); torch.cuda.synchronize()
    times = []
    for _ in range(iters):
        t0 = time.time(); fn(); torch.cuda.synchronize()
        times.append((time.time()-t0)*1000)
    return statistics.median(times), statistics.quantiles(times, n=20)[-1]

def run(rows, H, dtype=torch.float16, eps=1e-5):
    x = torch.randn(rows, H, device=device, dtype=dtype)
    g = torch.randn(H, device=device, dtype=dtype)
    b = torch.randn(H, device=device, dtype=dtype)
    dy = torch.randn(rows, H, device=device, dtype=dtype)

    def f_ref():
        y = torch.layer_norm(x, (H,), weight=g, bias=b, eps=eps)
        (y * 0 + 1).sum().backward()

    def f_ours():
        y, mean, invvar = cln.forward(x, g, b, eps)
        dx, dg, db = cln.backward(x, dy, g, mean, invvar)

    t_ref, p95_ref = bench(f_ref)
    t_ours, p95_ours = bench(f_ours)
    print(f"[rows={rows}, H={H}, {str(dtype).split('.')[-1]}]  torch: {t_ref:.3f} ms (p95 {p95_ref:.3f})  ours: {t_ours:.3f} ms (p95 {p95_ours:.3f})  speedup: {t_ref/t_ours:.2f}x")

if __name__ == "__main__":
    for rows in [32, 64, 128, 256]:
        for H in [1024, 2048, 4096, 8192]:
            run(rows, H, torch.float16)