import os.path
from abc import ABC, abstractmethod
from collections import Counter
from functools import singledispatchmethod
from typing import Union, Optional

import requests
from bs4 import BeautifulSoup
from tqdm.auto import tqdm

from ._data_structures import *
from ._distill import *
from ._utils import read_file, process_list, log_method, export_csv
from .config import Config

__all__ = ["WebMiner", "FileMiner"]


class Miner(ABC):
    """A text miner that fetches, distills, and analyzes text data."""
    _config = Config()

    @log_method
    def __init__(self, config: Config = None) -> None:
        """
        Initializes the miner with the provided config.

        Parameters:
        - config: A Config object containing the miner's configurations.
        """
        # Override the default config if a new one is provided
        if config is not None:
            self._config = config

        # Distillation configuration
        distill_config = self._config.get("distillation")
        # Standard distillation options
        self._remove_numbers = distill_config.get("remove_numbers")
        self._remove_punctuation = distill_config.get("remove_punctuation")
        self._lowercase_words = distill_config.get("lowercase_words")
        self._keep_case_for_proper_nouns = distill_config.get("keep_case_for_proper_nouns")
        self._remove_stopwords = distill_config.get("remove_stopwords")
        self._lemmatize_words = distill_config.get("lemmatize_words")
        # User defined words to remove
        self._words_to_remove = distill_config.get("words_to_remove", set())
        self._pos_to_remove = distill_config.get("pos_to_remove", set())

        # Analysis configuration
        analysis_config = self._config.get("analysis")
        self._top_n_words = analysis_config.get("top_n_words")

        # Output configuration
        output_config = self._config.get("output")
        self._output_dir = output_config.get("output_dir")
        self._raw_data_file = output_config.get("raw_data_file")
        self._clean_data_file = output_config.get("clean_data_file")
        self._results_file = output_config.get("results_file")

        # General configuration
        general_config = self._config.get("general")
        self._use_multiprocessing = general_config.get("use_multiprocessing")

    @singledispatchmethod
    def mine(self, source: Union[str, list[str]]) -> None:
        """
        Mines the content at the source(s).

        Parameters:
        - source: A URL, file path, or a list of URLs or file paths.
        """
        raise NotImplementedError(f"Unable handle type: {type(source)}")

    @mine.register
    def _(self, source: str) -> None:
        """
        Mines the content at the source.

        Parameters:
        - source: A URL or file path
        """
        return self._mine([source])

    @mine.register(list)
    def _(self, sources: list[str]) -> None:
        """
        Mines the content at the sources.

        Parameters:
        - sources: A list of URLs or file paths
        """
        return self._mine(sources)

    @log_method
    def _mine(self, sources: list[str]) -> Result:
        """
        Fetches, distills, and analyzes the content at the sources.

        Parameters:
        - sources: A list of URLs or file paths.
        """
        # Fetch data
        documents = process_list(self._fetch, sources, "Fetching data", self._use_multiprocessing)

        # Distill data
        distilled_data = process_list(self._distill, documents, "Distilling data", self._use_multiprocessing)

        # Analyze data
        result = self._analyze(documents, distilled_data)
        result.prune(self._top_n_words)  # Keep only the top n words

        # Export results
        export_csv(["url", "headline", "text"], documents, os.path.join(self._output_dir, self._raw_data_file))
        export_csv(["url", "headline", "text"], distilled_data, os.path.join(self._output_dir, self._clean_data_file))
        export_csv(["word", "count", "proportion"], result, os.path.join(self._output_dir, self._results_file))

        # Return result
        return result

    @abstractmethod
    def _fetch(self, source: str) -> Document:
        """
        Fetches the content at the source and returns a Document object.

        Parameters:
        - source: A URL or file path.

        Returns:
        - A Document object containing the source URL, headline, and text.
        """
        ...

    @log_method
    def _distill(self, document: Document) -> BagOfWords:
        """
        Preprocesses and distills the document based on the distillation config, and creates a bag of words.
        The bag of words may be smaller than the original text, and contain different word forms.

        Parameters:
        - document: A Document object containing the source URL, headline, and text.

        Returns:
        - A BagOfWords instance containing the distilled tokens from the title and text.
        """

        def preprocess(text: str) -> list[Token]:
            """
            Tokenizes and tags the text with parts of speech.

            Parameters:
            - text: Plain text to tokenize and tag.

            Returns:
            - A list of Tokens containing the word and its part of speech.
            """
            tokens = tokenize(text)
            return tag_pos(tokens)

        def distill(tokens: list[Token]) -> list[Token]:
            """
            Distills the tagged tokens based on the distillation config.
            Tokens may be removed, lowercased, lemmatized, and tagged differently.

            Parameters:
            - tokens: A list of Tokens containing the word and its part of speech.

            Returns:
            - A list of Tokens containing the distilled words.
            """
            # Apply standard distillation
            # The order matters and the new tokens are generators, not lists
            if self._remove_punctuation:
                tokens = remove_punctuation(tokens)
            if self._remove_numbers:
                tokens = remove_numbers(tokens)
            if self._lowercase_words:
                tokens = lower_case(tokens, self._keep_case_for_proper_nouns)
            if self._lemmatize_words:
                tokens = lemmatize(tokens)
                tokens = merge_plural_nouns(tokens)
            if self._remove_stopwords:
                tokens = remove_stopwords(tokens)

            # Remove words set by the user
            tokens = (token for token in tokens if token.text.lower() not in self._words_to_remove)
            tokens = (token for token in tokens if token.pos not in self._pos_to_remove)

            # Materialize the generator before returning
            return list(tokens)

        title_tokens = distill(preprocess(document.title))
        text_tokens = distill(preprocess(document.text))

        return BagOfWords(document.source, title_tokens, text_tokens)

    @log_method
    def _analyze(self, documents: list[Document], bags_of_words: list[BagOfWords]) -> Result:
        """Analyzes the bags of words and exports the results in csv format."""
        tf_counters = process_list(Counter, bags_of_words, "Counting tf", self._use_multiprocessing)
        cf_counter = sum(tqdm(tf_counters, desc="Counting cf"), Counter())
        df_counter = Counter(term for counter in tqdm(tf_counters, desc="Counting df") for term in counter.keys())
        return Result(documents, cf_counter, df_counter)


class WebMiner(Miner):
    """A basic text miner for web content."""

    @log_method
    def __init__(self, config: Config = None):
        super().__init__(config)

        # Scraping configuration
        scraping_config = self._config.get("scraping")
        # Request configuration
        self._timeout = scraping_config.get("timeout", 10)
        self._headers = scraping_config.get("headers", {})
        # HTML tags to extract
        self._headline_tags = scraping_config.get("headline_tags", ['h1'])
        self._container_tags = scraping_config.get("container_tags", [])
        self._text_tags = scraping_config.get("text_tags", ['p'])

    @log_method
    def _fetch(self, url: str) -> Document:
        """Fetches the content from the URL and returns a Document object."""
        if (html_document := self._scrape(url)) is None:
            return Document(url, "", "")

        # Extract headline and text from parsed content
        headline = self._get_headline(html_document)
        text = self._get_text(html_document)

        return Document(url, headline, text)

    @log_method
    def _scrape(self, url: str) -> Optional[BeautifulSoup]:
        """Fetches the content from the URL and returns a BeautifulSoup object."""
        # Fetch content from the URL
        try:
            response = requests.get(url, timeout=self._timeout, headers=self._headers)
            response.raise_for_status()  # Ensure we got a successful response
        except requests.RequestException as e:
            print(f"Error fetching data from '{url}': {e}")
            return None

        # Parse html content using BeautifulSoup
        return BeautifulSoup(response.text, 'html.parser')

    def _get_headline(self, parsed_content: BeautifulSoup) -> str:
        """Extracts the headline from the BeautifulSoup object."""
        for tag in self._headline_tags:
            if headline := parsed_content.find(tag):
                return headline.get_text().strip()
        return ''

    def _get_text(self, parsed_content: BeautifulSoup) -> str:
        """Extracts the text from the BeautifulSoup object."""
        # Search for containers that may contain the main text
        for tag in self._container_tags:
            if container := parsed_content.find(tag):
                text_elements = container.find_all(self._text_tags)
                break
        else:
            # Search the entire document if no container was found
            text_elements = parsed_content.find_all(self._text_tags)

        return ' '.join(text.replace('\n', '') for e in text_elements if (text := e.get_text().strip()))


class FileMiner(Miner):
    """A basic text miner for local files."""

    def _fetch(self, file_path: str) -> Document:
        """
        Reads the text file and returns a Document object.
        The file name is used as the title.
        """
        title = os.path.basename(file_path)
        text = read_file(file_path)
        return Document(file_path, title, text)


class NYTMiner(WebMiner):
    def _fetch(self, url: str) -> Document:
        raise NotImplementedError("Selenium or scrapy may be needed to scrape New York Times articles.")


class TwitterMiner(WebMiner):
    def _fetch(self, url: str) -> Document:
        raise NotImplementedError("Selenium or scrapy may be needed to scrape Twitter posts.")
