"""Run the application with python -m ar_wordsearch."""

from . import one_thread  # noqa: F401  (must be loaded before NumPy)

# isort: split
from .cli import main

if __name__ == "__main__":
    main()
