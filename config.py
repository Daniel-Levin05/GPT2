GPT_CONFIG_124M: dict
GPT_CONFIG_124M = {
    "vocab_size": 50257, "context_length": 1024, "emb_dim": 768,
    "n_heads": 12, "n_layers": 12, "drop_rate": 0.1, "qkv_bias": True,

    # ---- Qwen3 components. All off = the original GPT-2. ----
    # Code reads these with cfg.get(name, default), so configs without them still work.
    "use_rope": False,       # Portfolio 1: rotary position embedding instead of learned positions
    "rope_base": 10_000,     # Portfolio 1: RoPE frequency base (Qwen3 uses 1_000_000)
    "use_gqa": False,        # Portfolio 2: grouped-query attention
    "n_kv_heads": 12,        # Portfolio 2: number of K/V heads (used only when use_gqa is True)
    "use_qk_norm": False,    # Portfolio 2: RMSNorm on q and k, per head, before RoPE
    "use_rmsnorm": False,    # Portfolio 3: RMSNorm instead of LayerNorm
    "use_swiglu": False,     # Portfolio 3: SwiGLU feed-forward instead of GELU MLP
    "ff_hidden_dim": None,   # Portfolio 3: SwiGLU hidden size; None -> chosen in layers.py
}
