"""Vendored RULER synthetic-benchmark generator (NVIDIA/RULER, Apache-2.0).

The task generators (niah, variable_tracking, common_words_extraction,
freq_words_extraction, qa), the prompt templates, the per-task configs from
``synthetic.yaml`` and the official metrics are ported 1:1 so that, for a given
tokenizer and seed, the samples are the ones the official ``prepare.py`` produces.
External data (Paul Graham essays, SQuAD, HotpotQA, the english word list) is
fetched from the official sources into ``$LOFAR_DATA/ruler/src`` (``python -m lofar.data prepare``,
or on first use).
"""
from .constants import TASKS, SYNTHETIC, metric_for, string_match_all, string_match_part  # noqa: F401
from .prepare import prepare_task  # noqa: F401
