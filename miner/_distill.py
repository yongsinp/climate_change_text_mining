import string
from typing import Generator

from nltk import word_tokenize, pos_tag, WordNetLemmatizer
from nltk.corpus import stopwords

from ._data_structures import Token

__all__ = ["tokenize", "tag_pos", "remove_numbers", "remove_punctuation", "lower_case", "remove_stopwords",
           "lemmatize", "merge_plural_nouns"]

PROPER_NOUNS = {'NNP', 'NNPS'}
STOPWORDS = set(stopwords.words('english')) | {"n't", "'s", "'m", "'re", "'ve", "'ll", "'d", "also", "would", "could"}
PUNCTUATIONS = set(string.punctuation) | {"’", "“", "”", "‘", "—", "–", "…", "``", "''"}
PLURAL_MAPPING = {
    'NNS': 'NN',  # Map plural nouns to singular nouns
    'NNPS': 'NNP',  # Map plural proper nouns to singular proper nouns
}


def tokenize(text: str) -> list[str]:
    """Tokenizes the text using NLTK's word_tokenize."""
    return word_tokenize(text)


def tag_pos(tokens: list[str]) -> Generator[Token, None, None]:
    """Tags the tokens with parts of speech using NLTK's pos_tag."""
    return (Token(*token) for token in pos_tag(tokens))


def remove_numbers(tagged_tokens: Generator[Token, None, None]) -> Generator[Token, None, None]:
    """Removes both cardinal and ordinal numbers."""
    return (token for token in tagged_tokens if not token.pos == 'CD')


def remove_punctuation(tagged_tokens: Generator[Token, None, None]) -> Generator[Token, None, None]:
    """
    Removes punctuations as defined by the Python's string module.
    This does not remove contractions, possessives, or smart quotes.
    """
    return (token for token in tagged_tokens if token.text not in PUNCTUATIONS)


def lower_case(tagged_tokens: Generator[Token, None, None], skip_proper_nouns=False) -> Generator[Token, None, None]:
    """
    Lowercases the tokens.

    Parameters:
    - tagged_tokens: A generator of Tokens containing the word and its part of speech.
    - skip_proper_nouns: Whether to lowercase proper nouns. If set to True, proper nouns will not be lowercased.

    Returns:
    - A generator of Tokens containing the lowercased words.
    """
    if skip_proper_nouns:
        return (Token(token.text.lower(), token.pos) if token.pos not in PROPER_NOUNS else token
                for token in tagged_tokens)

    return (Token(token.text.lower(), token.pos) for token in tagged_tokens)


def remove_stopwords(tagged_tokens: Generator[Token, None, None]) -> Generator[Token, None, None]:
    """Removes stopwords as defined by NLTK."""
    return (token for token in tagged_tokens if token.text not in STOPWORDS)


def lemmatize(tagged_tokens: Generator[Token, None, None]) -> Generator[Token, None, None]:
    """
    Lemmatizes the tokens using WordNet.
    For example, 'eat', 'eats', 'ate', 'eaten' will all become 'eat'.
    """

    def to_wordnet_pos(tag: str) -> str:
        """Converts NLTK POS tags to WordNet POS tags."""
        if tag.startswith('J'):
            return 'a'  # adjective
        elif tag.startswith('V'):
            return 'v'  # verb
        elif tag.startswith('R'):
            return 'r'  # adverb
        else:
            return 'n'  # noun

    lemmatizer = WordNetLemmatizer()
    return (Token(lemmatizer.lemmatize(token.text, pos=to_wordnet_pos(token.pos)), token.pos)
            for token in tagged_tokens)


def merge_plural_nouns(tagged_tokens: Generator[Token, None, None]) -> Generator[Token, None, None]:
    """Merge singular and plural noun tags for better analysis."""
    return (Token(token.text, PLURAL_MAPPING.get(token.pos, token.pos)) for token in tagged_tokens)
