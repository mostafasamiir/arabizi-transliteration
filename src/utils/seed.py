"""Set the random seed everywhere, so runs can be repeated (INTERFACES.md §9).

Owner: Member 4.

Usage:
    from src.utils.seed import set_seed
    set_seed(42)
"""

import os
import random

import numpy as np


def set_seed(seed=42):
    """Make Python, NumPy and PyTorch give the same random numbers every run."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)

    # PyTorch is imported here so this file also works without PyTorch installed.
    try:
        import torch
    except ImportError:
        return
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
