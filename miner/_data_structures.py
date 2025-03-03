from collections import Counter
from dataclasses import dataclass
from itertools import chain
from typing import Iterator

__all__ = ["Token", "Document", "BagOfWords", "Result"]

from matplotlib import pyplot as plt
from wordcloud import WordCloud


class Token(str):
    """
    A token containing the text and part of speech.
    It will generally act as a string "text" but has an additional "pos" attribute for the part of speech.
    Token instances will be represented as "text/pos", and the hash will be based on this representation.
    """

    def __new__(cls, text, pos):
        # Create the string instance using text and attach the pos attribute.
        instance = super().__new__(cls, text)
        instance.pos = pos
        return instance

    def __str__(self):
        # Returns "text/pos" when converted to string.
        return f"{super().__str__()}/{self.pos}"

    def __repr__(self):
        # Makes debugging easier.
        return self.__str__()

    def __hash__(self):
        return hash(self.__str__())

    @property
    def text(self):
        return super().__str__()


@dataclass
class Document:
    """A document containing the source URL, title, and text."""
    source: str
    title: str
    text: str

    def __hash__(self) -> int:
        return hash(f"doc#@#{self.source}")

    def as_tuple(self) -> tuple[str]:
        """Returns the document as a tutple of strings."""
        return self.source, self.title, self.text


@dataclass
class BagOfWords(Document):
    """A bag of words representation of the document."""
    title: list[Token]
    text: list[Token]

    def __iter__(self) -> Iterator[Token]:
        return chain(self.title, self.text)

    def __hash__(self) -> int:
        return hash(f"bow#@#{self.source}")

    def as_tuple(self) -> tuple[str]:
        """Returns the bag of words as a tuple of strings."""
        title = [token.text for token in self.title]
        text = [token.text for token in self.text]
        return self.source, " ".join(title), " ".join(text)


@dataclass
class Result:
    """Text mining result containing the documents, collection term frequency, and document frequency."""
    documents: list[Document]
    cf_counter: Counter[str]  # Term frequency across all documents
    df_counter: Counter[str]

    def prune(self, n: int) -> None:
        """Prunes the result to keep only the top n words."""
        self.cf_counter = Counter(dict(self.cf_counter.most_common(n)))
        self.df_counter = Counter({word: count for word, count in self.df_counter.items() if word in self.cf_counter})

    def as_list(self) -> list[str]:
        return [[word, count, self.df_counter[word] / len(self.documents)]
                for word, count in self.cf_counter.most_common()]

    def generate_wordcloud(self) -> None:
        """
        Generate and display a word cloud from a dictionary of words and their frequencies.

        Parameters:
        - words_with_frequencies: Dictionary mapping words to their frequencies
        - title: Title for the word cloud plot
        """
        wordcloud = WordCloud(
            width=800,
            height=400,
            background_color='white',
            max_words=100,
            colormap='viridis',
            contour_width=1
        ).generate_from_frequencies(self.cf_counter)

        # Display the word cloud
        plt.figure(figsize=(10, 6))
        plt.imshow(wordcloud, interpolation='bilinear')
        plt.axis('off')
        plt.title(f"Top {min(len(self.cf_counter), 100)} Words", fontsize=16)
        plt.tight_layout()
        plt.show()
