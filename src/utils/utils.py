import os
import sys
from contextlib import contextmanager

@contextmanager
def suppress_output():
    """
    Suppress output to stdout and stderr.
    """
    try:
        devnull = open(os.devnull, 'w')
        old_stdout = sys.stdout
        old_stderr = sys.stderr
        sys.stdout = devnull
        sys.stderr = devnull
        yield
    finally:
        sys.stdout = old_stdout
        sys.stderr = old_stderr
        devnull.close()