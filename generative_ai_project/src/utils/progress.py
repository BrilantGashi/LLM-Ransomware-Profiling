"""Progress bars. Falls back to a silent stand-in when tqdm is not installed."""

try:
    from tqdm import tqdm
except ImportError:
    class tqdm:
        """The parts of tqdm this project uses, without drawing a bar."""

        def __init__(self, iterable=None, **kwargs):
            self._iterable = iterable

        def __iter__(self):
            return iter(self._iterable)

        def __enter__(self):
            return self

        def __exit__(self, *exc_info):
            return False

        def update(self, n=1):
            """Accept progress updates and ignore them."""

        def set_description(self, desc=None):
            """Accept a new label and ignore it."""

        @staticmethod
        def write(message):
            """Print a line, as tqdm.write does."""
            print(message)


__all__ = ["tqdm"]
