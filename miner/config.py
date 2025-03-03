"""
Configurations for the text miner.
"""
import copy
import logging
from typing import Optional, Any, Union

from ._utils import get_project_path

__all__ = ['Config']

CONFIG = {
    "output": {
        "output_dir": f"{get_project_path()}/output",
        "raw_data_file": "rawData.csv",
        "clean_data_file": "cleanData.csv",
        "results_file": "results.csv",
        "log_file": "miner.log",
    },

    "scraping": {
        # Time to wait for a response from the server (seconds)
        "timeout": 10,
        # Headers to mimic a browser request
        "headers": {
            'User-Agent': 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15'
        },
        # HTML tags to extract text from
        "headline_tags": ['h1', 'title'],
        "container_tags": ['article', 'main'],
        "text_tags": ['p', 'h2', 'h3', 'h4', 'h5', 'h6'],
    },

    "distillation": {
        # Words to remove that do not add much meaning to the text
        "remove_stopwords": True,
        "words_to_remove": {"blog", "article", "climate", "change", "year"},
        "pos_to_remove": {"RB"},
        # "regex_to_remove": None,
        # Normalize text for frequency analysis
        "lowercase_words": True,
        "keep_case_for_proper_nouns": True,
        "lemmatize_words": True,
        "remove_punctuation": True,
        "remove_numbers": True,
    },

    "analysis": {
        "top_n_words": 10,
        # "weighting_schemes": ['tf', 'tf-idf', 'BM25'],
    },

    "general": {
        "use_multiprocessing": False,  # Set to False unless you have thousands of documents
        "logger_level": logging.ERROR,
    },
}


class Config(dict):
    """Configurations for the text miner."""

    def __init__(self, config: Optional[dict[str, dict[str, Any]]] = None):
        if config is None:
            config = CONFIG

        # Deepcopy to avoid sharing the same dictionary across instances
        super().__init__(copy.deepcopy(config))

    def get(self, section: str, key: Optional[str] = None) -> Union[dict, Any]:
        """
        Get a configuration value.
        If the key is not provided, the entire section is returned.
        """
        return super().get(section) if key is None else super().get(section, {}).get(key)

    def set(self, section: str, key: str, value: Any) -> None:
        """Set a configuration value."""
        if section not in self:
            self[section] = {}

        self[section][key] = value

    def update(self, new_config: 'Config') -> None:
        """Update this configuration with values from another Config object."""
        for section in new_config.keys():
            if section not in self:
                self[section] = {}

            for key in new_config[section].keys():
                self[section][key] = new_config[section][key]
