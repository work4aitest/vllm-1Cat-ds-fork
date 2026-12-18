import torch

print("devices:", torch.cuda.device_count())
for i in range(torch.cuda.device_count()):
    p = torch.cuda.get_device_properties(i)
    print(f"  {i}: {p.name} {p.total_memory // 2**20} MiB")

# A plain large matmul on every GPU: catches a wedged context or a bad card.
for i in range(torch.cuda.device_count()):
    torch.cuda.set_device(i)
    a = torch.randn(2048, 2048, device=f"cuda:{i}", dtype=torch.float16)
    b = torch.randn(2048, 2048, device=f"cuda:{i}", dtype=torch.float16)
    c = a @ b
    torch.cuda.synchronize(i)
    print(f"  gpu{i} matmul ok sum={c.float().abs().mean().item():.3f}")

x = torch.randn(4096, 4096, device="cuda:0", dtype=torch.float16)
for _ in range(200):
    x = x @ x / 100.0
torch.cuda.synchronize(0)
print("sustained loop ok, finite:", bool(torch.isfinite(x).all()))
