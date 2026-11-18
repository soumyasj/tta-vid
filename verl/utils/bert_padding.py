"""index_first_axis / pad_input / unpad_input / rearrange, from flash_attn when it is installed.

flash_attn has no wheel for every torch version (e.g. the Qwen3-VL env: torch 2.9 + vLLM 0.11), and verl only
needs these pure-torch padding helpers from it, so fall back to equivalent implementations
(same signatures and return values as flash_attn.bert_padding 2.7).
"""

try:
    from flash_attn.bert_padding import index_first_axis, pad_input, rearrange, unpad_input  # noqa: F401
except ImportError:
    import torch
    import torch.nn.functional as F
    from einops import rearrange  # noqa: F401

    def index_first_axis(input, indices):
        return input[indices]

    def unpad_input(hidden_states, attention_mask, unused_mask=None):
        """hidden_states (batch, seqlen, ...), attention_mask (batch, seqlen) 1 = valid.

        Returns (hidden_states[valid] (total_nnz, ...), indices (total_nnz) into the flattened batch,
        cu_seqlens (batch + 1), max_seqlen_in_batch, seqused (batch)).
        """
        all_masks = (attention_mask + unused_mask) if unused_mask is not None else attention_mask
        seqlens_in_batch = all_masks.sum(dim=-1, dtype=torch.int32)
        used_seqlens_in_batch = attention_mask.sum(dim=-1, dtype=torch.int32)
        indices = torch.nonzero(all_masks.flatten(), as_tuple=False).flatten()
        max_seqlen_in_batch = seqlens_in_batch.max().item()
        cu_seqlens = F.pad(torch.cumsum(seqlens_in_batch, dim=0, dtype=torch.int32), (1, 0))
        return (
            rearrange(hidden_states, "b s ... -> (b s) ...")[indices],
            indices,
            cu_seqlens,
            max_seqlen_in_batch,
            used_seqlens_in_batch,
        )

    def pad_input(hidden_states, indices, batch, seqlen):
        """hidden_states (total_nnz, ...) -> (batch, seqlen, ...), zeros at the padded positions."""
        output = torch.zeros(
            batch * seqlen, *hidden_states.shape[1:], device=hidden_states.device, dtype=hidden_states.dtype
        )
        output[indices] = hidden_states
        return rearrange(output, "(b s) ... -> b s ...", b=batch)
