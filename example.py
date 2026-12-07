import torch
import torch.nn as nn
from flb_router import FlbRouter


class SampleFLBBlock(nn.Module):
    """Mock FLB layer block taking Forward, Lateral, and Backward inputs."""
    def __init__(self, dim=64):
        super().__init__()
        self.linear = nn.Linear(dim * 3, dim)
        self.f_proj = nn.Linear(dim, dim)
        self.l_proj = nn.Linear(dim, dim)
        self.b_proj = nn.Linear(dim, dim)

    def forward(self, forward_in, lateral_prev, backward_above):
        combined = torch.cat([forward_in, lateral_prev, backward_above], dim=-1)
        h = torch.relu(self.linear(combined))
        
        forward_new = self.f_proj(h)
        lateral_new = self.l_proj(h)
        backward_new = self.b_proj(h)
        
        aux_loss = (forward_new ** 2).mean()
        return forward_new, lateral_new, backward_new, aux_loss


class SampleCheckModule(nn.Module):
    """Pure convergence check and state management module (no task heads here)."""
    def __init__(self):
        super().__init__()

    def forward(self, x_out, b, prev_b):
        # b is stacked as (num_layers, batch, tokens, dim)
        should_halt = False
        
        # Check convergence across layers against previous step
        diff = (b - prev_b).norm(dim=-1).max().item()
        if diff <= 1e-3:
            should_halt = True 

        # Update prev_b for the next tick
        updated_prev_b = b.detach()
        
        # Return boolean halt flag, updated prev_b, and route x_out back to Layer 0 if desired
        return should_halt, updated_prev_b, x_out


# 1. Define layers
depth = 3
dim = 64

vars = [
    ("aux", "sum"),             # Tells model to sum output
    ("b", "index"),             # Tells model to index by layer
    ("x_out"),                  # Single slot
    ("prev_b", "index"),        # Will only be updated in check_module, but needs to be indexed by layers
    # ("c", "index, product")   # Tells model to multiply output and index by layer
]

layers = [
    (SampleFLBBlock(dim), [+1, (0, "b"), -1, "aux"]),
    (SampleFLBBlock(dim), [+1, (0, "b"), -1, "aux"]),
    (SampleFLBBlock(dim), [(+1, "x_out"), (0, "b"), -1, "aux"]),
]

# 2. Define check_module purely for halting and state routing
check_module = (
    SampleCheckModule(),
    ("x_out", "b", "prev_b"),    # Takes final forward output, stacked lateral states, and previous b
    ["prev_b", (-3, 0)]          # Outputs updated prev_b, and routes x_out back to Layer 0 (offset -3, rank 0)
)

# 3. Instantiate FlbRouter
router = FlbRouter(
    layers=layers,
    check_module=check_module,
    variables=vars,
    schedule="wavefront",
    debug=True
)

# 4. Run recurrent forward pass (thinking in circles)
x = torch.randn(2, 16, dim)
outputs = router(
    x, 
    max_steps=5, 
    init_vars={"prev_b": torch.zeros(3, 2, 16, dim)}
)

print("\n--- Execution Complete ---")
print("Collected variables:", list(outputs.keys()))
print("Final settled x_out shape:", outputs["x_out"].shape)
print("Auxiliary loss tensor:", outputs["aux"].item())

# 5. Pass final settled representations into your decoder / task head *after* the loop
# decoder = MyMultiscaleDecoder(dim=dim, num_classes=10)
# logits = decoder(outputs["x_out"], outputs["b"])