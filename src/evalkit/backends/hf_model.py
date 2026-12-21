"""lm-eval model ``evalkit-hf``: lm-eval's ``hf`` model with a configurable ``max_gen_toks``
and neutral generation defaults.

* lm-eval's HFLM hard-codes 256 as the default generation limit; evalkit takes it
  from the model profile, like the vLLM backend does.
* A model folder's ``generation_config.json`` is the default for every
  ``model.generate`` call and WINS over lm-eval's arguments where they do not
  set the same field: Qwen2.5-0.5B's ``max_new_tokens: 2048`` overrides the
  task/profile token limit, and Qwen2.5-0.5B-Instruct's ``repetition_penalty: 1.1``
  and ``top_k: 20`` change even greedy decoding. evalkit therefore replaces it
  with a neutral config that keeps only the special token ids, so decoding is
  exactly what the task, profile and suite say (the same as the vLLM profiles,
  which send neutral penalties explicitly). The dropped values are logged.

Generation parameters reach ``generate_until`` already combined (task YAML, then
profile / suite / task_gen_kwargs, see evalkit.generation). lm-eval's
``normalize_gen_kwargs`` then prefers ``max_gen_toks`` over ``max_tokens`` (the API
backends do the opposite) and uses ``do_sample`` to choose greedy or sampling:
configs should therefore name the limit ``max_gen_toks`` and set a temperature
(evalkit derives ``do_sample`` from it).

Everything else is lm-eval's. Kept separate from lm_models.py so that importing
the API models never imports torch.
"""

from __future__ import annotations

import logging
from typing import Any

from lm_eval.api.registry import register_model
from lm_eval.models.huggingface import HFLM

log = logging.getLogger(__name__)

TOKEN_ID_FIELDS = ("bos_token_id", "eos_token_id", "pad_token_id", "decoder_start_token_id")


def neutral_generation_config(model: Any) -> dict[str, Any]:
    """Replace ``model.generation_config`` with token ids only; return the dropped settings."""
    from transformers import GenerationConfig

    current = getattr(model, "generation_config", None)
    if current is None:
        return {}
    defaults = GenerationConfig().to_diff_dict()
    kept = {k: getattr(current, k, None) for k in TOKEN_ID_FIELDS if getattr(current, k, None) is not None}
    dropped = {k: v for k, v in current.to_diff_dict().items()
               if k not in TOKEN_ID_FIELDS and k != "transformers_version" and defaults.get(k) != v}
    model.generation_config = GenerationConfig(**kept)
    return dropped


@register_model("evalkit-hf")
class EvalkitHF(HFLM):
    """HFLM with ``max_gen_toks`` from the model profile and no hidden generation defaults."""

    def __init__(self, *args: Any, max_gen_toks: int = 256, **kwargs: Any) -> None:
        self._evalkit_max_gen_toks = max_gen_toks
        super().__init__(*args, **kwargs)
        dropped = neutral_generation_config(self.model)
        if dropped:
            log.info("ignoring the model folder's generation_config.json defaults %s: decoding comes only "
                     "from the task, profile and suite", dropped)

    @property
    def max_gen_toks(self) -> int:
        return self._evalkit_max_gen_toks
