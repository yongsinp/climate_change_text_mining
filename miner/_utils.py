import csv
import functools
import logging
import os
from typing import Callable, Any, Iterable

from tqdm.auto import tqdm

from ._data_structures import Document, Result


def log_method(func):
    """Decorator that logs method calls with arguments."""

    @functools.wraps(func)
    def wrapper(self, *args, **kwargs):
        if not hasattr(self, "_logger"):
            self._logger = logging.getLogger(self.__class__.__name__)
            self._logger.setLevel(self._config.get("general", "logger_level"))
            # Set format
            formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
            # Add file handler
            log_file_path = os.path.join(self._config.get("output", "output_dir"),
                                         self._config.get("output", "log_file"))
            file_handler = logging.FileHandler(log_file_path)
            file_handler.setFormatter(formatter)
            self._logger.addHandler(file_handler)

        # Format the parameters for logging
        args_repr = [repr(a) for a in args]
        kwargs_repr = [f"{k}={v!r}" for k, v in kwargs.items()]
        signature = ", ".join(args_repr + kwargs_repr)

        self._logger.debug(f"Calling {func.__name__}({signature})")

        result = func(self, *args, **kwargs)

        # Optionally log the result (careful with large objects)
        self._logger.debug(f"{func.__name__} returned {result!r}")

        return result

    return wrapper


def process_list(func: Callable[..., Any], data: list[Any], desc: str, use_multiprocessing: bool = False) \
        -> list[Any]:
    """
    Applies a function to a list of data, optionally using multiprocessing, and shows a progress bar.

    Parameters:
    - func: A function to apply to the data.
    - data: A list of data to process.
    - desc: A description to show in the progress bar.
    - use_multiprocessing: Whether to use multiprocessing when processing the data.

    Returns:
    - A list of results from applying the function to the data.
    """
    if use_multiprocessing:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor() as executor:
            return list(tqdm(executor.map(func, data), total=len(data), desc=desc))
    else:
        return [func(d) for d in tqdm(data, desc=desc)]


def get_project_path():
    """Returns the absolute path to the project root directory."""
    # Get the directory of the current file
    current_dir = os.path.dirname(os.path.abspath(__file__))

    # Navigate up to the project root (assuming miner is a package within the project)
    # If miner is the root, you can remove this line
    project_root = os.path.dirname(current_dir)

    return project_root


def read_file(path: str) -> str:
    """Reads and returns file content as a single string."""
    with open(path, 'r', encoding='utf-8') as file:
        return file.read()


def export_csv(header: list[str], data: Iterable, path: str) -> None:
    """Exports data to a CSV file."""
    with open(path, 'w', newline='', encoding='utf-8') as w:
        writer = csv.writer(w)
        writer.writerow(header)

        if isinstance(data, list) and all(isinstance(item, Document) for item in data):
            for item in data:
                writer.writerow(item.as_tuple())
        elif isinstance(data, Result):
            for item in data.as_list():
                writer.writerow(item)
        else:
            raise ValueError("Unsupported data type for export_csv")

    print(f"Saved {os.path.basename(path)}")
