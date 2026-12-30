# Ported from NVIDIA/RULER scripts/data/synthetic/qa.py.  Apache-2.0.
"""QA generator (qa_1 = SQuAD, qa_2 = HotpotQA)."""
import json
import logging
import random

import numpy as np
from tqdm import tqdm

from .cache import hotpotqa_path, squad_path
from .constants import TASKS

logger = logging.getLogger(__name__)


# Read SQuAD QA dataset
def read_squad(file):
    with open(file) as f:
        data = json.load(f)

    total_docs = [p['context'] for d in data['data'] for p in d['paragraphs']]
    total_docs = sorted(list(set(total_docs)))
    total_docs_dict = {c: idx for idx, c in enumerate(total_docs)}

    total_qas = []
    for d in data['data']:
        more_docs = [total_docs_dict[p['context']] for p in d['paragraphs']]
        for p in d['paragraphs']:
            for qas in p['qas']:
                if not qas['is_impossible']:
                    total_qas.append({
                        'query': qas['question'],
                        'outputs': [a['text'] for a in qas['answers']],
                        'context': [total_docs_dict[p['context']]],
                        'more_context': [idx for idx in more_docs if idx != total_docs_dict[p['context']]]
                    })

    return total_qas, total_docs


# Read Hotpot QA dataset
def read_hotpotqa(file):
    with open(file) as f:
        data = json.load(f)

    total_docs = [f"{t}\n{''.join(p)}" for d in data for t, p in d['context']]
    total_docs = sorted(list(set(total_docs)))
    total_docs_dict = {c: idx for idx, c in enumerate(total_docs)}

    total_qas = []
    for d in data:
        total_qas.append({
            'query': d['question'],
            'outputs': [d['answer']],
            'context': [total_docs_dict[f"{t}\n{''.join(p)}"] for t, p in d['context']],
        })

    return total_qas, total_docs


DOCUMENT_PROMPT = "Document {i}:\n{document}"


def generate(args, TOKENIZER):
    random.seed(args.random_seed)
    np.random.seed(args.random_seed)

    if args.dataset == 'squad':
        QAS, DOCS = read_squad(squad_path())
    elif args.dataset == 'hotpotqa':
        QAS, DOCS = read_hotpotqa(hotpotqa_path())
    else:
        raise NotImplementedError(f'{args.dataset} is not implemented.')

    def generate_input_output(index, num_docs):
        curr_q = QAS[index]['query']
        curr_a = QAS[index]['outputs']
        curr_docs = QAS[index]['context']
        curr_more = QAS[index].get('more_context', [])
        if num_docs < len(DOCS):
            if (num_docs - len(curr_docs)) > len(curr_more):
                addition_docs = [i for i, d in enumerate(DOCS) if i not in curr_docs + curr_more]
                all_docs = curr_docs + curr_more + random.sample(addition_docs, max(0, num_docs - len(curr_docs) - len(curr_more)))
            else:
                all_docs = curr_docs + random.sample(curr_more, num_docs - len(curr_docs))

            all_docs = [DOCS[idx] for idx in all_docs]
        else:
            # Repeat DOCS as many times as needed and slice to num_docs
            repeats = (num_docs + len(DOCS) - 1) // len(DOCS)  # Ceiling division
            all_docs = (DOCS * repeats)[:num_docs]

        random.Random(args.random_seed).shuffle(all_docs)

        context = '\n\n'.join([DOCUMENT_PROMPT.format(i=i+1, document=d) for i, d in enumerate(all_docs)])
        input_text = args.template.format(
            context=context,
            query=curr_q
        )
        return input_text, curr_a

    def generate_samples(num_samples: int, max_seq_length: int, incremental: int = 10):
        write_jsons = []
        tokens_to_generate = args.tokens_to_generate
        max_seq_length -= args.model_template_token

        # Estimate tokens per question to determine reasonable upper bound
        sample_input_text, _ = generate_input_output(0, incremental)
        sample_tokens = len(TOKENIZER.text_to_tokens(sample_input_text))
        tokens_per_doc = sample_tokens / incremental

        estimated_max_docs = int((max_seq_length / tokens_per_doc) * 3)

        # Binary search for optimal haystack size
        lower_bound = incremental
        upper_bound = max(estimated_max_docs, incremental * 2)  # Ensure upper_bound is reasonable

        optimal_num_docs = None

        logger.info(f"Estimated {tokens_per_doc:.1f} tokens per doc")
        logger.info(f"Starting binary search with bounds: {lower_bound} to {upper_bound}")

        while lower_bound <= upper_bound:
            mid = (lower_bound + upper_bound) // 2
            input_text, answer = generate_input_output(0, mid)
            total_tokens = len(TOKENIZER.text_to_tokens(input_text)) + tokens_to_generate

            logger.info(f"Testing haystack size: {mid}, resulting tokens: {total_tokens}/{max_seq_length}")

            if total_tokens <= max_seq_length:
                optimal_num_docs = mid
                lower_bound = mid + 1
            else:
                upper_bound = mid - 1

        num_docs = optimal_num_docs if optimal_num_docs is not None else incremental
        logger.info(f'Final optimal haystack size (number of docs): {num_docs}')

        # Generate samples
        for index in tqdm(range(num_samples), disable=not args.progress):
            used_docs = num_docs
            while True:
                try:
                    input_text, answer = generate_input_output(index + args.pre_samples, used_docs)
                    length = len(TOKENIZER.text_to_tokens(input_text)) + tokens_to_generate
                    assert length <= max_seq_length, f"{length} exceeds max_seq_length."
                    break
                except Exception:  # noqa: BLE001  (official: bare except)
                    if used_docs > incremental:
                        used_docs -= incremental

            if args.remove_newline_tab:
                input_text = ' '.join(input_text.replace('\n', ' ').replace('\t', ' ').strip().split())
            answer_prefix_index = input_text.rfind(TASKS['qa']['answer_prefix'][:10])  # use first 10 char of answer prefix to locate it
            answer_prefix = input_text[answer_prefix_index:]
            input_text = input_text[:answer_prefix_index]
            formatted_output = {
                "index": index,
                "input": input_text,
                "outputs": answer,
                "length": length,
                'length_w_model_temp': length + args.model_template_token,
                'answer_prefix': answer_prefix,
            }
            write_jsons.append(formatted_output)

        return write_jsons

    return generate_samples(num_samples=args.num_samples, max_seq_length=args.max_seq_length)
