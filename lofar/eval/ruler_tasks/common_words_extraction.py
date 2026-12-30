# Ported from NVIDIA/RULER scripts/data/synthetic/common_words_extraction.py.  Apache-2.0.
"""Common words extraction (cwe) generator."""
import logging
import random

import wonderwords
from tqdm import tqdm

from .cache import english_words_path, load_json
from .constants import TASKS

logger = logging.getLogger(__name__)


def generate(args, TOKENIZER):
    random.seed(args.random_seed)

    nouns = wonderwords.random_word._get_words_from_text_file("nounlist.txt")
    adjs = wonderwords.random_word._get_words_from_text_file("adjectivelist.txt")
    verbs = wonderwords.random_word._get_words_from_text_file("verblist.txt")
    words = nouns + adjs + verbs
    words = sorted(list(set(words)))
    random.Random(args.random_seed).shuffle(words)
    logger.info(f'loaded {len(words)} wonderwords')

    # Randleword english words
    randle_words = list(load_json(english_words_path()).values())
    logger.info(f'loaded {len(randle_words)} randle words')

    def get_example(num_words, common_repeats=30, uncommon_repeats=3, common_nums=10):
        if num_words <= len(words):
            word_list_full = random.sample(words, num_words)
        else:
            word_list_full = random.sample(randle_words, num_words)

        common, uncommon = word_list_full[:common_nums], word_list_full[common_nums:]
        word_list = common * int(common_repeats) + uncommon * int(uncommon_repeats)
        random.Random(args.random_seed).shuffle(word_list)

        # Formatting the word list as "1. word1 2. word2 3. word3 ..."
        context = ' '.join([f"{i + 1}. {word}" for i, word in enumerate(word_list)])

        return context, common

    def generate_input_output(num_words):
        few_shots = []
        if args.max_seq_length < 4096:
            for _ in range(args.num_fewshot):
                context_example, answer_example = get_example(20, 3, 1, args.num_cw)
                few_shots.append((context_example, answer_example))
            context, answer = get_example(num_words, 6, 1, args.num_cw)
        else:
            for _ in range(args.num_fewshot):
                context_example, answer_example = get_example(40, 10, 3, args.num_cw)
                few_shots.append((context_example, answer_example))
            context, answer = get_example(num_words, args.freq_cw, args.freq_ucw, args.num_cw)

        template = args.template

        for n in range(len(few_shots)):
            few_shots[n] = template.format(
                num_cw=args.num_cw,
                context=few_shots[n][0],
                query='',
            ) + ' ' + ' '.join([f"{i + 1}. {word}" for i, word in enumerate(few_shots[n][1])])

        few_shots = "\n".join(few_shots)
        input_text = template.format(
            num_cw=args.num_cw,
            context=context,
            query='',
        )

        return few_shots + "\n" + input_text, answer

    def sys_word_pair_random(num_samples: int, max_seq_length: int, incremental: int = 10):
        write_jsons = []
        tokens_to_generate = args.tokens_to_generate
        max_seq_length -= args.model_template_token

        # Estimate tokens per question to determine reasonable upper bound
        sample_input_text, _ = generate_input_output(4096)
        sample_tokens = len(TOKENIZER.text_to_tokens(sample_input_text))
        tokens_per_words = sample_tokens / 4096

        estimated_max_words = int(max_seq_length // tokens_per_words) * 2

        # Binary search for optimal haystack size
        lower_bound = incremental
        upper_bound = max(estimated_max_words, incremental * 2)  # Ensure upper_bound is reasonable

        optimal_num_words = None

        logger.info(f"Estimated {tokens_per_words:.1f} tokens per haystack")
        logger.info(f"Starting binary search with bounds: {lower_bound} to {upper_bound}")
        while lower_bound <= upper_bound:
            mid = (lower_bound + upper_bound) // 2
            input_text, answer = generate_input_output(mid)
            total_tokens = len(TOKENIZER.text_to_tokens(input_text)) + tokens_to_generate

            logger.info(f"Testing haystack size: {mid}, resulting tokens: {total_tokens}/{max_seq_length}")

            if total_tokens <= max_seq_length:
                optimal_num_words = mid
                lower_bound = mid + 1
            else:
                upper_bound = mid - 1

        num_words = optimal_num_words if optimal_num_words is not None else incremental
        logger.info(f'Final optimal haystack size (number of haystack): {num_words}')

        # Generate samples
        for index in tqdm(range(num_samples), disable=not args.progress):
            used_words = num_words
            while True:
                try:
                    input_text, answer = generate_input_output(used_words)
                    length = len(TOKENIZER.text_to_tokens(input_text)) + tokens_to_generate
                    assert length <= max_seq_length, f"{length} exceeds max_seq_length."
                    break
                except Exception:  # noqa: BLE001  (official: bare except)
                    if used_words > incremental:
                        used_words -= incremental

            if args.remove_newline_tab:
                input_text = ' '.join(input_text.replace('\n', ' ').replace('\t', ' ').strip().split())

            answer_prefix_index = input_text.rfind(TASKS['common_words_extraction']['answer_prefix'][:10])  # use first 10 char of answer prefix to locate it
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
            write_jsons.append(formatted_output)

        return write_jsons

    return sys_word_pair_random(num_samples=args.num_samples, max_seq_length=args.max_seq_length)
