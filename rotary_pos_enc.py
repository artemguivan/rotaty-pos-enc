import torch
import torch.nn as nn

class RoPELayer(nn.Module):
    def __init__(
            self,
            dim_model: int,
            n_heads: int,
            max_pos_enc_len: int,
            base: int = 10_000
        ):
        super().__init__()
        assert dim_model % n_heads == 0, "dim_model must be divisible by n_heads"
        
        self.n_heads = n_heads
        self.d_model = dim_model
        self.d_head = dim_model // n_heads
        self.base = base

        # projection q, k, v
        self.multi_head_in_projection = nn.Linear(dim_model, dim_model * 3, bias=False)
        
        self._construct_rope_matrices(max_pos_enc_len)

    def _construct_rope_matrices(self, max_pos_enc_len: int):
        thetas = self.base ** (
            -torch.arange(0, self.d_head, 2).float() / self.d_head
        )
        # [t1, t2] -> [t1, t1, t2, t2]
        thetas = thetas.repeat_interleave(2)

        # [0, 1, 2, ..., T-1]
        positions = torch.arange(max_pos_enc_len).float()
        
        # angles matrix: [T, D]
        args = positions.reshape(-1, 1) @ thetas.reshape(1, -1)
        
        # don't train parameters 
        self.register_buffer("rope_sin", torch.sin(args))
        self.register_buffer("rope_cos", torch.cos(args))

    def _reorder_for_rope_sin(self, x):
        # x: [B, H, T, D]
        x_odd = x[..., ::2] 
        x_even = x[..., 1::2] 
        x_stacked = torch.stack([-x_even, x_odd], dim=-1)
        return x_stacked.flatten(start_dim=-2)
    
    def _apply_rope(self, x):
        T = x.shape[2]
        cos = self.rope_cos[:T, :].view(1, 1, T, self.d_head) # type: ignore
        sin = self.rope_sin[:T, :].view(1, 1, T, self.d_head) # type: ignore
        
        return (x * cos) + (self._reorder_for_rope_sin(x) * sin)
    
    def forward(self, x):
        B, SEQ_LEN, C = x.size()

        q, k, v = self.multi_head_in_projection(x).chunk(3, dim=-1)

        # [B, T, H, D] -> [B, H, T, D]
        q = q.view(B, SEQ_LEN, self.n_heads, self.d_head).transpose(1, 2)
        k = k.view(B, SEQ_LEN, self.n_heads, self.d_head).transpose(1, 2)
        v = v.view(B, SEQ_LEN, self.n_heads, self.d_head).transpose(1, 2)

        q_rope = self._apply_rope(q)
        k_rope = self._apply_rope(k)
        
        return q_rope, k_rope, v
