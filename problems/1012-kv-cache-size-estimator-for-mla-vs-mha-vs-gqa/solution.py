def kv_cache_bytes(batch: int, seqlen: int, n_layers: int, n_heads: int, head_dim: int, n_kv_groups: int, latent_dim: int, attn_type: str, bytes_per_elem: int = 2) -> int:
    """Return KV cache memory in bytes for the given attention type."""
    
    mha = 2 * batch * seqlen * n_layers * n_heads * head_dim * bytes_per_elem
    
    gqa = 2 * batch * seqlen * n_layers * n_kv_groups * head_dim * bytes_per_elem

    mla = batch * seqlen * n_layers * latent_dim * bytes_per_elem

    d = {"mla": mla, "gqa": gqa, "mha": mha}

    return int(d[attn_type])
