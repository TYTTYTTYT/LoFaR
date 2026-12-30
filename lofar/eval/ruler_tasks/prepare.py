# Ported from NVIDIA/RULER scripts/data/prepare.py (in-process instead of subprocess).  Apache-2.0.
"""prepare_task(): build the official jsonl for one RULER task at one sequence length.

Record format (one per line): {"index", "input", "outputs", "length", "answer_prefix", ...}.
The model prompt is ``input + answer_prefix`` (RULER pred/call_api.py).
"""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

from . import common_words_extraction, freq_words_extraction, niah, qa, variable_tracking
from .constants import SYNTHETIC, TASKS, TEMPLATES
from .tokenizer import HFTokenizer

GENERATORS = {
    'niah': niah.generate,
    'variable_tracking': variable_tracking.generate,
    'common_words_extraction': common_words_extraction.generate,
    'freq_words_extraction': freq_words_extraction.generate,
    'qa': qa.generate,
}

# argparse defaults of the official task scripts that synthetic.yaml does not set
_DEFAULTS = {
    'niah': dict(num_needle_k=1, num_needle_v=1, num_needle_q=1, type_haystack='essay',
                 type_needle_k='words', type_needle_v='numbers'),
    'variable_tracking': dict(type_haystack='noise', num_chains=1, num_hops=4, add_fewshot=False),
    'common_words_extraction': dict(freq_cw=30, freq_ucw=3, num_cw=10, num_fewshot=1),
    'freq_words_extraction': dict(coded_wordlen=6, vocab_size=-1, alpha=2.0, add_fewshot=False),
    'qa': dict(pre_samples=0),
}


def prepare_task(task: str, tokenizer_path: str, max_seq_length: int, num_samples: int,
                 save_path: str | Path, random_seed: int = 42, model_template_type: str = 'base',
                 remove_newline_tab: bool = False, progress: bool = False, tokenizer=None, qa_offset: int = 0) -> Path:
    """Generate ``num_samples`` samples of ``task`` and write them to ``save_path`` (jsonl)."""
    if task not in SYNTHETIC:
        raise ValueError(f'{task} is not a RULER synthetic task')
    config = {k: v for k, v in SYNTHETIC[task].items()}
    config.update(TASKS[config['task']])
    model_template = TEMPLATES[model_template_type]
    answer_prefix = config.get('answer_prefix', '')
    template = model_template.format(task_template=config['template']) + answer_prefix

    fields = dict(_DEFAULTS[config['task']])
    fields.update(config['args'])
    if config['task'] == 'qa' and qa_offset:        # QA questions are taken in order whatever the seed: an offset gives unseen questions
        fields['pre_samples'] = qa_offset
    args = SimpleNamespace(save_name=task, max_seq_length=max_seq_length,
                           tokens_to_generate=config['tokens_to_generate'], num_samples=num_samples,
                           random_seed=random_seed, template=template, remove_newline_tab=remove_newline_tab,
                           model_template_token=0, progress=progress, **fields)
    TOKENIZER = tokenizer if tokenizer is not None else HFTokenizer(tokenizer_path)
    samples = GENERATORS[config['task']](args, TOKENIZER)

    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = save_path.with_suffix(save_path.suffix + '.tmp')
    with open(tmp, 'w', encoding='utf-8') as f:
        for s in samples:
            s['task'] = task
            json.dump(s, f, ensure_ascii=True)
            f.write('\n')
    tmp.replace(save_path)
    return save_path


def load_jsonl(path: str | Path):
    with open(path, encoding='utf-8') as f:
        return [json.loads(line) for line in f if line.strip()]
