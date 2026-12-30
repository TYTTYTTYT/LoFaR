# Ported from NVIDIA/RULER (scripts/data/synthetic/constants.py, scripts/synthetic.yaml,
# scripts/data/template.py, scripts/eval/synthetic/constants.py).  Apache-2.0.
"""Task templates, per-task configs and the official metrics."""

TASKS = {
    'niah': {
        'tokens_to_generate': 128,
        'template': """Some special magic {type_needle_v} are hidden within the following text. Make sure to memorize it. I will quiz you about the {type_needle_v} afterwards.\n{context}\nWhat are all the special magic {type_needle_v} for {query} mentioned in the provided text?""",
        'answer_prefix': """ The special magic {type_needle_v} for {query} mentioned in the provided text are"""
    },

    'variable_tracking': {
        'tokens_to_generate': 30,
        'template': """Memorize and track the chain(s) of variable assignment hidden in the following text.\n\n{context}\nQuestion: Find all variables that are assigned the value {query} in the text above.""",
        'answer_prefix': """ Answer: According to the chain(s) of variable assignment in the text above, {num_v} variables are assigned the value {query}, they are: """
    },

    'common_words_extraction': {
        'tokens_to_generate': 120,
        'template': """Below is a numbered list of words. In these words, some appear more often than others. Memorize the ones that appear most often.\n{context}\nQuestion: What are the 10 most common words in the above list?""",
        'answer_prefix': """ Answer: The top 10 words that appear most often in the list are:"""
    },

    'freq_words_extraction': {
        'tokens_to_generate': 50,
        'template': """Read the following coded text and track the frequency of each coded word. Find the three most frequently appeared coded words. {context}\nQuestion: Do not provide any explanation. Please ignore the dots '....'. What are the three most frequently appeared words in the above coded text?""",
        'answer_prefix': """ Answer: According to the coded text above, the three most frequently appeared words are:"""
    },

    'qa': {
        'tokens_to_generate': 32,
        'template': """Answer the question based on the given documents. Only give me the answer and do not output any other words.\n\nThe following are given documents.\n\n{context}\n\nAnswer the question based on the given documents. Only give me the answer and do not output any other words.\n\nQuestion: {query}""",
        'answer_prefix': """ Answer:""",
    },
}

# synthetic.yaml — the 13 official tasks and their generator arguments
SYNTHETIC = {
    'niah_single_1': {'task': 'niah', 'args': {'type_haystack': 'noise', 'type_needle_k': 'words', 'type_needle_v': 'numbers', 'num_needle_k': 1, 'num_needle_v': 1, 'num_needle_q': 1}},
    'niah_single_2': {'task': 'niah', 'args': {'type_haystack': 'essay', 'type_needle_k': 'words', 'type_needle_v': 'numbers', 'num_needle_k': 1, 'num_needle_v': 1, 'num_needle_q': 1}},
    'niah_single_3': {'task': 'niah', 'args': {'type_haystack': 'essay', 'type_needle_k': 'words', 'type_needle_v': 'uuids', 'num_needle_k': 1, 'num_needle_v': 1, 'num_needle_q': 1}},
    'niah_multikey_1': {'task': 'niah', 'args': {'type_haystack': 'essay', 'type_needle_k': 'words', 'type_needle_v': 'numbers', 'num_needle_k': 4, 'num_needle_v': 1, 'num_needle_q': 1}},
    'niah_multikey_2': {'task': 'niah', 'args': {'type_haystack': 'needle', 'type_needle_k': 'words', 'type_needle_v': 'numbers', 'num_needle_k': 1, 'num_needle_v': 1, 'num_needle_q': 1}},
    'niah_multikey_3': {'task': 'niah', 'args': {'type_haystack': 'needle', 'type_needle_k': 'uuids', 'type_needle_v': 'uuids', 'num_needle_k': 1, 'num_needle_v': 1, 'num_needle_q': 1}},
    'niah_multivalue': {'task': 'niah', 'args': {'type_haystack': 'essay', 'type_needle_k': 'words', 'type_needle_v': 'numbers', 'num_needle_k': 1, 'num_needle_v': 4, 'num_needle_q': 1}},
    'niah_multiquery': {'task': 'niah', 'args': {'type_haystack': 'essay', 'type_needle_k': 'words', 'type_needle_v': 'numbers', 'num_needle_k': 1, 'num_needle_v': 1, 'num_needle_q': 4}},
    'vt': {'task': 'variable_tracking', 'args': {'type_haystack': 'noise', 'num_chains': 1, 'num_hops': 4}},
    'cwe': {'task': 'common_words_extraction', 'args': {'freq_cw': 30, 'freq_ucw': 3, 'num_cw': 10}},
    'fwe': {'task': 'freq_words_extraction', 'args': {'alpha': 2.0}},
    'qa_1': {'task': 'qa', 'args': {'dataset': 'squad'}},
    'qa_2': {'task': 'qa', 'args': {'dataset': 'hotpotqa'}},
}

TASK_ORDER = list(SYNTHETIC.keys())

TEMPLATES = {
    'base': "{task_template}",
}


def string_match_part(preds, refs):
    score = sum([max([1.0 if r.lower() in pred.lower() else 0.0 for r in ref]) for pred, ref in zip(preds, refs)]) / len(preds) * 100
    return round(score, 2)


def string_match_all(preds, refs):
    score = sum([sum([1.0 if r.lower() in pred.lower() else 0.0 for r in ref]) / len(ref) for pred, ref in zip(preds, refs)]) / len(preds) * 100
    return round(score, 2)


METRICS = {
    'niah': string_match_all,
    'variable_tracking': string_match_all,
    'common_words_extraction': string_match_all,
    'freq_words_extraction': string_match_all,
    'qa': string_match_part,
}


def metric_for(task_name: str):
    return METRICS[SYNTHETIC[task_name]['task']]


def sample_score(task_name: str, pred: str, refs) -> float:
    """Per-sample score in [0,1] (the official metric is the mean of these x100)."""
    hits = [1.0 if r.lower() in pred.lower() else 0.0 for r in refs]
    if SYNTHETIC[task_name]['task'] == 'qa':
        return max(hits)
    return sum(hits) / len(hits)
