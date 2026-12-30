# Ported from NVIDIA/RULER scripts/data/synthetic/niah.py.  Apache-2.0.
"""Needle-in-a-haystack generator (all 8 niah_* tasks).  Same RNG call order as the
official script so that (tokenizer, seed) -> identical samples."""
import logging
import random
import re
import uuid

import numpy as np
import wonderwords
from nltk.tokenize import sent_tokenize
from tqdm import tqdm

from .cache import essays_path, load_json
from .constants import TASKS

logger = logging.getLogger(__name__)


def generate(args, TOKENIZER):
    random.seed(args.random_seed)
    np.random.seed(args.random_seed)
    args.num_needle_k = max(args.num_needle_k, args.num_needle_q)

    # Define Needle/Haystack Format
    needle = "One of the special magic {type_needle_v} for {key} is: {value}."
    if args.type_haystack == 'essay':
        essay = load_json(essays_path())['text']
        haystack = re.sub(r'\s+', " ", essay).split(" ")
    elif args.type_haystack == 'noise':
        haystack = "The grass is green. The sky is blue. The sun is yellow. Here we go. There and back again."
    elif args.type_haystack == 'needle':
        haystack = needle
    else:
        raise NotImplementedError(f'{args.type_haystack} is not implemented.')

    # Words
    nouns = wonderwords.random_word._get_words_from_text_file("nounlist.txt")
    adjs = wonderwords.random_word._get_words_from_text_file("adjectivelist.txt")
    words = [f"{adj}-{noun}" for adj in adjs for noun in nouns]
    words = sorted(list(set(words)))

    # Positions
    DEPTHS = list(np.round(np.linspace(0, 100, num=40, endpoint=True)).astype(int))

    def generate_random_number(num_digits=7):
        lower_bound = 10**(num_digits - 1)
        upper_bound = 10**num_digits - 1
        return str(random.randint(lower_bound, upper_bound))

    def generate_random_word():
        word = random.choice(words)
        return word

    def generate_random_uuid():
        return str(uuid.UUID(int=random.getrandbits(128), version=4))

    def generate_random(type_needle: str):
        if type_needle == 'numbers':
            return generate_random_number()
        elif type_needle == 'words':
            return generate_random_word()
        elif type_needle == 'uuids':
            return generate_random_uuid()
        else:
            raise NotImplementedError(f'{type_needle} is not implemented.')

    def generate_input_output(num_haystack):
        keys, values, needles = [], [], []
        for _ in range(args.num_needle_k):
            keys.append(generate_random(args.type_needle_k))
            value = []
            for _ in range(args.num_needle_v):
                value.append(generate_random(args.type_needle_v))
                needles.append(needle.format(
                    type_needle_v=args.type_needle_v,
                    key=keys[-1],
                    value=value[-1],
                ))
            values.append(value)

        random.Random(args.random_seed).shuffle(needles)

        # Context
        if args.type_haystack == 'essay':
            text = " ".join(haystack[:num_haystack])
            if num_haystack <= len(haystack):
                text = " ".join(haystack[:num_haystack])
            else:
                # Repeat haystack as many times as needed and slice to num_haystack
                repeats = (num_haystack + len(haystack) - 1) // len(haystack)  # Ceiling division
                text = " ".join((haystack * repeats)[:num_haystack])
            document_sents = sent_tokenize(text.strip())
            insertion_positions = [0] + \
                                  sorted([int(len(document_sents) * (depth / 100)) for depth in random.sample(DEPTHS, len(needles))]) + \
                                  [len(document_sents)]
            document_sents_list = []
            for i in range(1, len(insertion_positions)):
                last_pos = insertion_positions[i-1]
                next_pos = insertion_positions[i]
                document_sents_list.append(" ".join(document_sents[last_pos:next_pos]))
                if i-1 < len(needles):
                    document_sents_list.append(needles[i-1])
            context = " ".join(document_sents_list)

        else:
            if args.type_haystack == 'noise':
                sentences = [haystack] * num_haystack
            elif args.type_haystack == 'needle':
                sentences = [haystack.format(
                    type_needle_v=args.type_needle_v,
                    key=generate_random(args.type_needle_k),
                    value=generate_random(args.type_needle_v),
                ) for _ in range(num_haystack)]

            indexes = sorted(random.sample(range(num_haystack), len(needles)), reverse=True)
            for index, element in zip(indexes, needles):
                sentences.insert(index, element)
            context = "\n".join(sentences)

        # Query and Answer
        indices = random.sample(range(args.num_needle_k), args.num_needle_q)
        queries = [keys[i] for i in indices]
        answers = [a for i in indices for a in values[i]]
        query = ', '.join(queries[:-1]) + ', and ' + queries[-1] if len(queries) > 1 else queries[0]

        template = args.template
        type_needle_v = args.type_needle_v
        if args.num_needle_q * args.num_needle_v == 1:
            template = template.replace('Some', 'A')
            template = template.replace('are all', 'is')
            template = template.replace('are', 'is')
            template = template.replace('answers', 'answer')
            type_needle_v = type_needle_v[:-1]  # remove "s"

        input_text = template.format(
            type_needle_v=type_needle_v,
            context=context,
            query=query,
        )

        return input_text, answers

    def generate_samples(num_samples: int, max_seq_length: int, incremental: int = 500):
        write_jsons = []
        tokens_to_generate = args.tokens_to_generate
        max_seq_length -= args.model_template_token

        if args.type_haystack == 'essay':
            incremental = 500
        elif args.type_haystack == 'noise':
            incremental = 25
        elif args.type_haystack == 'needle':
            incremental = 25

        if args.type_haystack != 'essay' and args.max_seq_length < 4096:
            incremental = 5

        # Estimate tokens per question to determine reasonable upper bound
        sample_input_text, _ = generate_input_output(incremental)
        sample_tokens = len(TOKENIZER.text_to_tokens(sample_input_text))
        tokens_per_haystack = sample_tokens / incremental

        # Let's do 3x to allow for some slack since we can get unlucky due to sampling.
        estimated_max_questions = int((max_seq_length / tokens_per_haystack) * 3)

        # Binary search for optimal haystack size
        lower_bound = incremental
        upper_bound = max(estimated_max_questions, incremental * 2)  # Ensure upper_bound is reasonable

        optimal_num_haystack = None

        logger.info(f"Estimated {tokens_per_haystack:.1f} tokens per haystack")
        logger.info(f"Starting binary search with bounds: {lower_bound} to {upper_bound}")

        while lower_bound <= upper_bound:
            mid = (lower_bound + upper_bound) // 2
            input_text, answer = generate_input_output(mid)
            total_tokens = len(TOKENIZER.text_to_tokens(input_text)) + tokens_to_generate

            logger.info(f"Testing haystack size: {mid}, resulting tokens: {total_tokens}/{max_seq_length}")

            if total_tokens <= max_seq_length:
                # This size works, can we go larger?
                optimal_num_haystack = mid
                lower_bound = mid + 1
            else:
                # Too large, need to go smaller
                upper_bound = mid - 1

        num_haystack = optimal_num_haystack if optimal_num_haystack is not None else incremental
        logger.info(f'Final optimal haystack size (number of haystack): {num_haystack}')

        # Generate samples
        for index in tqdm(range(num_samples), disable=not args.progress):
            used_haystack = num_haystack
            while True:
                try:
                    input_text, answer = generate_input_output(used_haystack)
                    length = len(TOKENIZER.text_to_tokens(input_text)) + tokens_to_generate
                    assert length <= max_seq_length, f"{length} exceeds max_seq_length."
                    break
                except Exception:  # noqa: BLE001  (official: bare except)
                    if used_haystack > incremental:
                        used_haystack -= incremental

            if args.remove_newline_tab:
                input_text = ' '.join(input_text.replace('\n', ' ').replace('\t', ' ').strip().split())
            answer_prefix_index = input_text.rfind(TASKS['niah']['answer_prefix'][:10])  # use first 10 char of answer prefix to locate it
            answer_prefix = input_text[answer_prefix_index:]
            input_text = input_text[:answer_prefix_index]
            # find answer position in text
            index = input_text.find(answer[0])
            token_position_answer = len(TOKENIZER.text_to_tokens(input_text[:index]))
            formatted_output = {
                'index': index,
                "input": input_text,
                "outputs": answer,
                "length": length,
                'length_w_model_temp': length + args.model_template_token,
                'answer_prefix': answer_prefix,
                'token_position_answer': token_position_answer,
            }
            write_jsons.append(formatted_output)

        return write_jsons

    return generate_samples(num_samples=args.num_samples, max_seq_length=args.max_seq_length)
