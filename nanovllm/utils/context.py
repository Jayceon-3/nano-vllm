from dataclasses import dataclass
import torch


@dataclass(slots=True)
class Context:
    is_prefill: bool = False
    cu_seqlens_q: torch.Tensor | None = None
    cu_seqlens_k: torch.Tensor | None = None
    max_seqlen_q: int = 0
    max_seqlen_k: int = 0
    slot_mapping: torch.Tensor | None = None
    context_lens: torch.Tensor | None = None
    prefill_block_tables: torch.Tensor | None = None
    decode_block_tables: torch.Tensor | None = None
    prefill_num_tokens: int = 0

_CONTEXT = Context()

def get_context():
    return _CONTEXT

def set_context(ctx: Context) -> None:
    global _CONTEXT
    _CONTEXT = ctx

def reset_context():
    global _CONTEXT
    _CONTEXT = Context()
