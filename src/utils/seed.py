# ==============================================================================
# File: src/utils/seed.py
# Description: Deterministic Random Seed Manager for GUARD.
# Ensures full reproducibility across random number generators in Python,
# NumPy, PyTorch CPU, and PyTorch CUDA.
# ==============================================================================

import os
import random
import numpy as np
import torch


def set_seed(seed: int = 42, deterministic: bool = True) -> int:
    """
    Sets the random seed across all libraries to enforce reproducibility.

    Parameters:
        seed (int): The integer seed value to apply across all RNGs. Default is 42.
        deterministic (bool): If True, configures PyTorch and cuDNN to use
                              strictly deterministic algorithms. Note that this
                              may introduce a slight performance penalty on GPU.

    Returns:
        int: The seed that was set.
    """
    # 1. Set Python environment seed for hash-based operations (e.g. dictionary ordering)
    os.environ["PYTHONHASHSEED"] = str(seed)
    if deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

    # 2. Set Python standard library random module seed
    random.seed(seed)

    # 3. Set NumPy random generator seed for data preprocessing / transformations
    np.random.seed(seed)

    # 4. Set PyTorch CPU random seed
    torch.manual_seed(seed)

    # 5. Set PyTorch GPU random seed for current device and all CUDA devices
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    # 6. Configure cuDNN and PyTorch deterministic execution flags
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        if hasattr(torch, "use_deterministic_algorithms"):
            torch.use_deterministic_algorithms(True, warn_only=True)
    else:
        torch.backends.cudnn.deterministic = False
        torch.backends.cudnn.benchmark = True
        if hasattr(torch, "use_deterministic_algorithms"):
            torch.use_deterministic_algorithms(False)

    return seed


def seed_worker(worker_id: int) -> None:
    """Initializes Python and NumPy RNG states inside PyTorch DataLoader workers."""
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def create_torch_generator(seed: int = 42) -> torch.Generator:
    """Creates an isolated, deterministically seeded PyTorch Generator for DataLoaders."""
    generator = torch.Generator()
    generator.manual_seed(int(seed))
    return generator
