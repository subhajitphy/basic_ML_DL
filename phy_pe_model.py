import math
import torch
import torch.nn as nn
import torch.nn.functional as F

# --------------------------- Sinusoidal Positional Encodings -----------------
class SinusoidalPE(nn.Module):
    """Classic index-based sinusoidal PE table; you add it to tokens."""
    def __init__(self, d_model: int, max_len: int = 100000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)  # (S,1)
        div = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe)  # (S,d)

class PhaseSinusoidalPE(nn.Module):
    """Phase-based sinusoidal PE using phi instead of index.
       Input: phase_tok (B,S), Output: (B,S,d_model)"""
    def __init__(self, d_model: int):
        super().__init__()
        div = torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        self.register_buffer("div_term", torch.exp(div))  # (d/2,)
        self.d_model = d_model

    def forward(self, phase_tok: torch.Tensor) -> torch.Tensor:
        B, S = phase_tok.shape
        angles = phase_tok.unsqueeze(-1) * self.div_term.unsqueeze(0).unsqueeze(0)  # (B,S,d/2)
        pe = torch.zeros(B, S, self.d_model, device=phase_tok.device)
        pe[:, :, 0::2] = torch.sin(angles)
        pe[:, :, 1::2] = torch.cos(angles)
        return pe

# ------------------------------ Patch Embedding ------------------------------
class PatchEmbed1D(nn.Module):
    """(B,L) -> tokens (B,S,d_model) with Linear(patch->d_model)."""
    def __init__(self, patch: int, d_model: int, dropout: float = 0.1):
        super().__init__()
        self.patch = patch
        self.proj = nn.Linear(patch, d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor):
        if x.ndim == 3: x = x.squeeze(-1)     # (B,L,1) -> (B,L)
        B, L = x.shape
        P = self.patch
        if L % P != 0:
            x = F.pad(x, (0, P - (L % P)))
            L = x.shape[1]
        tok = x.view(B, L // P, P)            # (B,S,P)
        tok = self.proj(tok)                  # (B,S,d)
        return self.drop(F.gelu(tok)), (B, L, P)

# ------------------------------ External Attention ---------------------------
class EAEncoderLayer(nn.Module):
    """External-Attention encoder (per-head memory) + FFN. I/O: (B,S,d)"""
    def __init__(self, d_model: int, dim_ff: int, heads: int = 4,
                 mem_size: int | None = 64, p_drop: float = 0.1):
        super().__init__()
        assert d_model % heads == 0, "d_model must be divisible by heads"
        self.h = heads
        self.dh = d_model // heads
        self.M = mem_size or d_model

        self.q = nn.Linear(d_model, d_model, bias=False)
        self.k = nn.Linear(d_model, d_model, bias=False)
        self.v = nn.Linear(d_model, d_model, bias=False)
        self.o = nn.Linear(d_model, d_model, bias=False)

        self.Mk = nn.Parameter(torch.randn(self.h, self.dh, self.M) / math.sqrt(self.dh))
        self.Mv = nn.Parameter(torch.randn(self.h, self.M, self.dh) / math.sqrt(self.dh))

        self.drop_attn = nn.Dropout(p_drop)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, dim_ff), nn.GELU(), nn.Dropout(p_drop),
            nn.Linear(dim_ff, d_model)
        )
        self.drop_ff = nn.Dropout(p_drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, S, D = x.shape
        h, dh, M = self.h, self.dh, self.M

        q = self.q(x); k = self.k(x); v = self.v(x)
        def split(t): return t.view(B, S, h, dh).transpose(1, 2).contiguous()
        qh, kh, vh = split(q), split(k), split(v)

        q_mem = torch.einsum("bhsd,hdm->bhsm", qh, self.Mk)  # (B,h,S,M)
        k_mem = torch.einsum("bhsd,hdm->bhsm", kh, self.Mk)  # (B,h,S,M)

        attn = torch.matmul(q_mem, k_mem.transpose(-1, -2)) / math.sqrt(dh)  # (B,h,S,S)
        attn = torch.softmax(attn, dim=-1)
        attn = self.drop_attn(attn)

        ctx = torch.matmul(attn, vh)                          # (B,h,S,dh)
        ctx = ctx.transpose(1, 2).contiguous().view(B, S, D)  # (B,S,D)
        x = self.norm1(x + self.o(ctx))
        x = self.norm2(x + self.drop_ff(self.ff(x)))
        return x

# ----------------------------- Unified EA model ------------------------------
class EAUnifiedPE(nn.Module):
    """
    One model, three modes:
      weighting = "manual"  -> z = tokens + alpha_pos*PEpos + alpha_phase*PEphi
      weighting = "learned" -> z = tokens + w_pos*PEpos + w_phase*PEphi  (learnable)
      weighting = "hybrid"  -> like 'learned' but init w_* from alpha_* you pass
    Only X is used as input features; phase is used ONLY to build Phase-PE.
    """
    def __init__(self, seq_len: int, out_dim: int, *,
                 patch: int = 16, d_model: int = 128, depth: int = 4, dim_ff: int = 256,
                 heads: int = 4, mem_size: int | None = 64, p_drop: float = 0.1,
                 use_posenc: bool = True, use_phasepe: bool = True,
                 weighting: str = "learned",           # "manual" | "learned" | "hybrid"
                 alpha_pos: float = 1.0, alpha_phase: float = 1.0,
                 phase_pool: str = "mean"):            # "mean" | "center"
        super().__init__()
        assert weighting in {"manual", "learned", "hybrid"}
        self.patch = patch
        self.phase_pool = phase_pool
        self.use_pos, self.use_phase = use_posenc, use_phasepe
        self.weighting = weighting
        self.alpha_pos, self.alpha_phase = float(alpha_pos), float(alpha_phase)

        # tokens
        self.embed = PatchEmbed1D(patch, d_model, dropout=p_drop)

        # PEs
        max_tokens = (seq_len + patch - 1) // patch + 8
        if self.use_pos:
            self.pos_pe = SinusoidalPE(d_model, max_len=max_tokens)
        if self.use_phase:
            self.phase_pe = PhaseSinusoidalPE(d_model)

        # weights
        if self.use_pos:
            self.w_pos = nn.Parameter(torch.tensor(self.alpha_pos)) if weighting in {"learned","hybrid"} \
                         else torch.tensor(self.alpha_pos)  # plain tensor for manual
        else:
            self.w_pos = None
        if self.use_phase:
            self.w_phase = nn.Parameter(torch.tensor(self.alpha_phase)) if weighting in {"learned","hybrid"} \
                           else torch.tensor(self.alpha_phase)
        else:
            self.w_phase = None

        # encoder + head
        self.blocks = nn.ModuleList([
            EAEncoderLayer(d_model, dim_ff, heads=heads, mem_size=mem_size, p_drop=p_drop)
            for _ in range(depth)
        ])
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Sequential(
            nn.Linear(d_model, d_model), nn.GELU(), nn.Dropout(p_drop),
            nn.Linear(d_model, out_dim)
        )

    # ----- helpers -----
    def _pool_phase_to_tokens(self, phase: torch.Tensor, P: int) -> torch.Tensor:
        if phase.ndim == 3: phase = phase.squeeze(-1)
        if phase.size(1) % P != 0:
            phase = F.pad(phase, (0, P - (phase.size(1) % P)))
        chunks = phase.view(phase.size(0), -1, P)  # (B,S,P)
        return chunks.mean(-1) if self.phase_pool == "mean" else chunks[:, :, P//2]

    # ----- forward -----
    def forward(self, x: torch.Tensor, phase: torch.Tensor | None = None) -> torch.Tensor:
        tokens, (_B, L, P) = self.embed(x)   # (B,S,d)
        S = tokens.size(1)
        z = tokens

        # index PE
        if self.use_pos:
            pos_term = self.pos_pe.pe[:S].unsqueeze(0)          # (1,S,d)
            if isinstance(self.w_pos, nn.Parameter):            # learned/hybrid
                z = z + self.w_pos * pos_term
            else:                                               # manual
                z = z + float(self.w_pos) * pos_term

        # phase PE
        if self.use_phase:
            assert phase is not None, "phase tensor is required when use_phasepe=True"
            phase_tok = self._pool_phase_to_tokens(phase, P)    # (B,S)
            phi_term = self.phase_pe(phase_tok)                 # (B,S,d)
            if isinstance(self.w_phase, nn.Parameter):
                z = z + self.w_phase * phi_term
            else:
                z = z + float(self.w_phase) * phi_term

        # EA encoder
        for blk in self.blocks:
            z = blk(z)
        z = self.norm(z).mean(1)
        return self.head(z)

