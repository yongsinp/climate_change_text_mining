import math
from collections import Counter

from ._data_structures import Token


def merge_counters(tf_counters: list[Counter[Token]]) -> Counter[Token]:
    """Combines all the term counts."""
    return sum(tf_counters, Counter())


def tf_idf(tf_counters: list[Counter[Token]], df_counter: Counter[Token]) -> list[Counter[Token]]:
    """Calculates the tf-idf score for each word in the counter."""

    def get_tf(token: Token, tf_counter: Counter[Token]) -> float:
        return tf_counter[token] / tf_counter.total() if token in tf_counter else 0

    def get_idf(token: Token) -> float:
        return math.log(len(tf_counters) / df_counter[token]) if token in df_counter else 0

    return [Counter({token: get_tf(token, tf_counter) * get_idf(token) for token in tf_counter})
            for tf_counter in tf_counters]


def bm25(tf_counters: list[Counter[Token]], df_counter: Counter[Token], k1: float = 1.5, b: float = 0.75) \
        -> list[Counter[Token]]:
    """Calculates the BM25 score for each word in the counter."""

    def get_idf(token: Token) -> float:
        num_docs_with_term = df_counter[token]
        return math.log((num_docs - num_docs_with_term + 0.5) / (num_docs_with_term + 0.5) + 1)

    def get_bm25(token: Token, tf_counter: Counter[Token], doc_idx: int) -> float:
        if token not in tf_counter:
            return 0

        tf = tf_counter[token]
        doc_length = doc_lengths[doc_idx]

        numerator = tf * (k1 + 1)
        denominator = tf + k1 * (1 - b + b * (doc_length / avg_doc_length))

        return get_idf(token) * (numerator / denominator)

    num_docs = len(tf_counters)
    doc_lengths = [counter.total() for counter in tf_counters]
    avg_doc_length = sum(doc_lengths) / num_docs if num_docs > 0 else 0

    return [
        Counter({token: get_bm25(token, tf_counter, doc_idx) for token in tf_counter})
        for doc_idx, tf_counter in enumerate(tf_counters)
    ]
