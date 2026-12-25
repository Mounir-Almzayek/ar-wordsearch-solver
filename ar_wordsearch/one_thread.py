"""Import this module before NumPy to keep its matrix products on one thread.

The products of the letter reader are small. Split over several threads they competed with
the video loop, and reading became several times slower. NumPy reads these settings only
once, while it is loaded. ACTIVE tells whether they were in place at that time.
"""

import os
import sys

_VARIABLES = ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")

if "numpy" not in sys.modules:
    for _name in _VARIABLES:
        os.environ.setdefault(_name, "1")

ACTIVE = all(os.environ.get(_name) == "1" for _name in _VARIABLES)
