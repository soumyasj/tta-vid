"""lmms_eval `internvl3`, with the LLM's attention switched from eager to SDPA.

InternVLChatModel's remote code sets the LLM to 'eager' whenever flash_attn is missing
(modeling_internvl_chat.py:57). Eager builds the full fp32 attention matrix and OOMs on long
VideoMMMU items. SDPA computes the same attention without materialising it. Everything else
(video loading, prompt, generation, scoring) is the in-tree wrapper.
"""

from lmms_eval.models.simple.internvl3 import InternVL3


class InternVL3SDPA(InternVL3):
    def __init__(self, *args, attn_implementation: str = "sdpa", **kwargs):
        super().__init__(*args, **kwargs)
        # Shared by every Qwen2 attention layer and read at each forward.
        self._model.language_model.config._attn_implementation = attn_implementation
