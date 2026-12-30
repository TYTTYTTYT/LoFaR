# Ported from NVIDIA/RULER scripts/data/synthetic/variable_tracking.py.  Apache-2.0.
"""Variable tracking (vt) generator."""
import heapq
import logging
import random
import re
import string

import numpy as np
from nltk.tokenize import sent_tokenize
from tqdm import tqdm

from .cache import essays_path, load_json
from .constants import TASKS

logger = logging.getLogger(__name__)


def generate(args, TOKENIZER):
    random.seed(args.random_seed)
    np.random.seed(args.random_seed)

    # Define Needle/Haystack Format
    if args.type_haystack == 'essay':
        essay = load_json(essays_path())['text']
        haystack = re.sub(r'\s+', " ", essay).split(" ")
    elif args.type_haystack == 'noise':
        haystack = "The grass is green. The sky is blue. The sun is yellow. Here we go. There and back again."
    else:
        raise NotImplementedError(f'{args.type_haystack} is not implemented.')

    # Positions
    DEPTHS = list(np.round(np.linspace(0, 100, num=40, endpoint=True)).astype(int))

    def generate_chains(num_chains, num_hops, is_icl=False):
        vars_all = []
        k = 5 if not is_icl else 3
        num_hops = num_hops if not is_icl else min(10, num_hops)
        vars_all = [''.join(random.choices(string.ascii_uppercase, k=k)).upper() for _ in range((num_hops+1) * num_chains)]
        while len(set(vars_all)) < num_chains * (num_hops+1):
            vars_all.append(''.join(random.choices(string.ascii_uppercase, k=k)).upper())

        vars_ret = []
        chains_ret = []
        for i in range(0, len(vars_all), num_hops+1):
            this_vars = vars_all[i:i+num_hops+1]
            vars_ret.append(this_vars)
            if is_icl:
                this_chain = [f"VAR {this_vars[0]} = 12345"]
            else:
                this_chain = [f"VAR {this_vars[0]} = {str(np.random.randint(10000, 99999))}"]
            for j in range(num_hops):
                this_chain.append(f"VAR {this_vars[j+1]} = VAR {this_vars[j]} ")
            chains_ret.append(this_chain)
        return vars_ret, chains_ret

    def shuffle_sublists_heap(lst):
        heap = []
        for i in range(len(lst)):
            heapq.heappush(heap, (random.random(), i, 0))  # Push first element of each list with random priority
        shuffled_result = []
        while heap:
            _, list_idx, elem_idx = heapq.heappop(heap)  # Get the lowest random priority element
            shuffled_result.append(lst[list_idx][elem_idx])

            # If there are more elements in the same sublist, add the next one
            if elem_idx + 1 < len(lst[list_idx]):
                heapq.heappush(heap, (random.random(), list_idx, elem_idx + 1))
        return shuffled_result

    def generate_input_output(num_noises, num_chains, num_hops, is_icl=False):
        vars, chains = generate_chains(num_chains, num_hops, is_icl=is_icl)
        value = chains[0][0].split("=")[-1].strip()

        if args.type_haystack == 'essay':
            text = " ".join(haystack[:num_noises])
            document_sents = sent_tokenize(text.strip())
            chains_flat = shuffle_sublists_heap(chains)
            insertion_positions = [0] + \
                                  sorted([int(len(document_sents) * (depth / 100)) for depth in random.sample(DEPTHS, len(chains_flat))]) + \
                                  [len(document_sents)]
            document_sents_list = []
            for i in range(1, len(insertion_positions)):
                last_pos = insertion_positions[i-1]
                next_pos = insertion_positions[i]
                document_sents_list.append(" ".join(document_sents[last_pos:next_pos]))
                if i-1 < len(chains_flat):
                    document_sents_list.append(chains_flat[i-1].strip() + ".")
            context = " ".join(document_sents_list)

        elif args.type_haystack == 'noise':
            sentences = [haystack] * num_noises
            for chain in chains:
                positions = list(sorted(random.sample(range(len(sentences)), len(chain))))
                for insert_pi, j in zip(positions, range(len(chain))):
                    sentences.insert(insert_pi+j, chain[j])
            context = "\n".join(sentences)

        context = context.replace(". \n", ".\n")

        template = args.template
        if is_icl and template != TASKS['variable_tracking']['template'] + TASKS['variable_tracking']['answer_prefix']:
            # remove model template
            new_template = ""
            if len(TASKS['variable_tracking']['template']) > 0:
                new_template = TASKS['variable_tracking']['template']
            if len(TASKS['variable_tracking']['answer_prefix']) > 0:
                new_template += TASKS['variable_tracking']['answer_prefix']
            template = new_template

        input_text = template.format(
            context=context,
            query=value,
            num_v=num_hops+1
        )

        return input_text, vars[0]

    def randomize_icl(icl_example):
        icl_tgt = icl_example.strip().split()[-args.num_hops-1:]
        for item in icl_tgt:
            new_item = ''.join(random.choices(string.ascii_uppercase, k=len(item))).upper()
            icl_example = icl_example.replace(item, new_item)

        old_value = "12345"
        new_value = str(np.random.randint(10000, 99999))
        icl_example = icl_example.replace(old_value, new_value)

        return icl_example

    def sys_vartrack_w_noise_random(num_samples: int, max_seq_length: int, incremental: int = 10,
                                    num_chains: int = 1, num_hops: int = 4,
                                    add_fewshot: bool = True,
                                    icl_example: str = None,
                                    final_output: bool = False):
        write_jsons = []
        tokens_to_generate = args.tokens_to_generate if icl_example is not None else 0
        max_seq_length -= args.model_template_token

        # Find the perfect num_noises
        if icl_example:
            if args.type_haystack == 'essay':
                incremental = 500
            elif args.type_haystack == 'noise':
                incremental = 10

            if args.type_haystack != 'essay' and args.max_seq_length < 4096:
                incremental = 5
        else:
            if args.type_haystack == 'essay':
                incremental = 50
            elif args.type_haystack == 'noise':
                incremental = 5

        example_tokens = 0
        if add_fewshot and (icl_example is not None):
            icl_example_out = ' '.join(icl_example['outputs'])
            icl_example = icl_example['input'] + " " + icl_example_out + '\n'
            example_tokens = len(TOKENIZER.text_to_tokens(icl_example))

        # Estimate tokens per question to determine reasonable upper bound
        sample_input_text, _ = generate_input_output(incremental, num_chains, num_hops, is_icl=add_fewshot & (icl_example is None))
        sample_tokens = len(TOKENIZER.text_to_tokens(sample_input_text))
        tokens_per_haystack = sample_tokens / incremental

        estimated_max_noises = int((max_seq_length / tokens_per_haystack) * 3)

        # Binary search for optimal haystack size
        lower_bound = incremental
        upper_bound = max(estimated_max_noises, incremental * 2)  # Ensure upper_bound is reasonable

        optimal_num_noises = None

        logger.info(f"Estimated {tokens_per_haystack:.1f} tokens per haystack")
        logger.info(f"Starting binary search with bounds: {lower_bound} to {upper_bound}")
        while lower_bound <= upper_bound:
            mid = (lower_bound + upper_bound) // 2
            input_text, answer = generate_input_output(mid, num_chains, num_hops, is_icl=add_fewshot & (icl_example is None))
            total_tokens = len(TOKENIZER.text_to_tokens(input_text)) + example_tokens + tokens_to_generate

            logger.info(f"Testing haystack size: {mid}, resulting tokens: {total_tokens}/{max_seq_length}")

            if total_tokens <= max_seq_length:
                optimal_num_noises = mid
                lower_bound = mid + 1
            else:
                upper_bound = mid - 1

        num_noises = optimal_num_noises if optimal_num_noises is not None else incremental
        logger.info(f'Final optimal haystack size (number of haystack): {num_noises}')

        # Generate samples
        for index in tqdm(range(num_samples), disable=not args.progress):
            used_noises = num_noises
            while True:
                try:
                    input_text, answer = generate_input_output(used_noises, num_chains, num_hops, is_icl=add_fewshot & (icl_example is None))
                    if add_fewshot and (icl_example is not None):
                        # insert icl_example between model template and input
                        cutoff = input_text.index(TASKS['variable_tracking']['template'][:20])
                        input_text = input_text[:cutoff] + randomize_icl(icl_example) + '\n' + input_text[cutoff:]
                    if args.remove_newline_tab:
                        input_text = ' '.join(input_text.replace('\n', ' ').replace('\t', ' ').strip().split())
                    length = len(TOKENIZER.text_to_tokens(input_text)) + tokens_to_generate
                    assert length <= max_seq_length, f"{length} exceeds max_seq_length."
                    break
                except Exception:  # noqa: BLE001  (official: bare except)
                    if used_noises > incremental:
                        used_noises -= incremental

            if final_output:
                answer_prefix_index = input_text.rfind(TASKS['variable_tracking']['answer_prefix'][:10])  # use first 10 char of answer prefix to locate it
                answer_prefix = input_text[answer_prefix_index:]
                input_text = input_text[:answer_prefix_index]
                formatted_output = {
                    'index': index,
                    "input": input_text,
                    "outputs": answer,
                    "length": length,
                    'length_w_model_temp': length + args.model_template_token,
                    'answer_prefix': answer_prefix,
                }
            else:
                formatted_output = {
                    'index': index,
                    "input": input_text,
                    "outputs": answer,
                    "length": length,
                }
            write_jsons.append(formatted_output)

        return write_jsons

    icl_example = sys_vartrack_w_noise_random(num_samples=1,
                                              max_seq_length=500,
                                              incremental=5,
                                              num_chains=args.num_chains,
                                              num_hops=args.num_hops)[0]
    logger.info(icl_example)
    return sys_vartrack_w_noise_random(num_samples=args.num_samples,
                                       max_seq_length=args.max_seq_length,
                                       num_chains=args.num_chains,
                                       num_hops=args.num_hops,
                                       icl_example=icl_example,
                                       final_output=True)
