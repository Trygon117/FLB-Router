import torch
import torch.nn as nn
from flb_router import FlbRouter

class TinyFLB(nn.Module):
    def __init__(self, d: int) -> None:
        super().__init__()
        self.proj = nn.Linear(d, d)

    def forward(self, f, l, b, idx, tick):
        h = torch.tanh(self.proj(f + 0.5 * l + 0.25 * b))
        return h, h, h


def main() -> None:
    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running on {device}")

    num_layers = 5
    batch_size = 2
    seq_len = 4
    dim = 16

    layers = [TinyFLB(dim) for _ in range(num_layers)]
    router = FlbRouter(layers, seq_dim=1, keepdim=True, debug=True).to(device)
    optimizer = torch.optim.SGD(router.parameters(), lr=0.1)

    x = torch.randn(batch_size, seq_len, dim, device=device, requires_grad=True)

    # First pass compiles layers, caches streams, and runs backward
    out1, lats1 = router(x)
    loss1 = out1.pow(2).mean()
    loss1.backward()

    weight_grad_norms = [layer.proj.weight.grad.norm().item() for layer in router.layers]
    print(f"out shape: {tuple(out1.shape)} | laterals: {len(lats1)}")
    print(f"x grad norm: {x.grad.norm().item():.6f}")
    print(f"layer weight grad norms: {[round(g, 6) for g in weight_grad_norms]}")

    # Step optimizer and run a second pass to confirm C++ uses updated weights
    optimizer.step()
    optimizer.zero_grad()

    with torch.no_grad():
        out2, _ = router(x)
    diff = (out2 - out1.detach()).abs().max().item()
    print(f"max output change after optimizer step: {diff:.6f}")


if __name__ == "__main__":
    main()