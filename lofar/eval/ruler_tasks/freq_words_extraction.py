# Ported from NVIDIA/RULER scripts/data/synthetic/freq_words_extraction.py.  Apache-2.0.
"""Frequent words extraction (fwe) generator."""
import logging
import random
import string

import numpy as np
from scipy.special import zeta
from tqdm import tqdm

from .constants import TASKS

logger = logging.getLogger(__name__)


def generate(args, TOKENIZER):
    random.seed(args.random_seed)
    np.random.seed(args.random_seed)

    def generate_input_output(max_len, num_words=-1, coded_wordlen=6, vocab_size=2000, incremental=10, alpha=2.0):
        # generate vocab
        vocab = [''.join(random.choices(string.ascii_lowercase, k=coded_wordlen)) for _ in range(vocab_size)]
        while len(set(vocab)) < vocab_size:
            vocab.append(''.join(random.choices(string.ascii_lowercase, k=coded_wordlen)))
        vocab = sorted(list(set(vocab)))
        random.Random(args.random_seed).shuffle(vocab)
        vocab[0] = '...'  # treat the top ranked as noise

        # sample words
        template = args.template

        def gen_text(num_words):
            k = np.arange(1, len(vocab)+1)
            sampled_cnt = num_words*(k**-alpha)/zeta(alpha)
            sampled_words = [[w] * zi for w, zi in zip(vocab, sampled_cnt.astype(int))]
            sampled_words = [x for wlst in sampled_words for x in wlst]
            random.Random(args.random_seed).shuffle(sampled_words)
            return template.format(context=' '.join(sampled_words), query=''), vocab[1:4]

        if num_words > 0:
            num_words = num_words
            text, answer = gen_text(num_words)
            while len(TOKENIZER.text_to_tokens(text)) > max_len:
                num_words -= incremental
                text, answer = gen_text(num_words)
        else:
            num_words = max_len // coded_wordlen  # init
            text, answer = gen_text(num_words)
            while len(TOKENIZER.text_to_tokens(text)) < max_len:
                num_words += incremental
                text, answer = gen_text(num_words)
            num_words -= incremental
        text, answer = gen_text(num_words)
        return text, answer, num_words

    def sys_kwext(num_samples: int, max_seq_length: int, incremental: int = 10):
        write_jsons = []
        tokens_to_generate = args.tokens_to_generate

        max_seq_length -= args.model_template_token + tokens_to_generate
        vocab_size = max_seq_length // 50 if args.vocab_size == -1 else args.vocab_size

        # get number of words
        input_max_len = max_seq_length
        _, _, num_example_words = generate_input_output(input_max_len,
                                                        coded_wordlen=args.coded_wordlen,
                                                        vocab_size=vocab_size,
                                                        incremental=input_max_len//32,
                                                        alpha=args.alpha)
        logger.info(f'num_example_words: {num_example_words}')
        # Generate samples
        for index in tqdm(range(num_samples), disable=not args.progress):

            # construct input
            input_max_len = max_seq_length
            input_text, answer, _ = generate_input_output(input_max_len,
                                                          num_words=num_example_words,
                                                          coded_wordlen=args.coded_wordlen,
                                                          vocab_size=vocab_size,
                                                          incremental=input_max_len//32,
                                                          alpha=args.alpha)

            length = len(TOKENIZER.text_to_tokens(input_text)) + tokens_to_generate

            if args.remove_newline_tab:
                input_text = ' '.join(input_text.replace('\n', ' ').replace('\t', ' ').strip().split())

            answer_prefix_index = input_text.rfind(TASKS['freq_words_extraction']['answer_prefix'][:10])  # use first 10 char of answer prefix to locate it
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

    return sys_kwext(num_samples=args.num_samples, max_seq_length=args.max_seq_length, incremental=10)
