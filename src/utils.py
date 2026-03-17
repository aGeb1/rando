import torch

def get_device():
    """
    Returns the best available device: cuda, mps, or cpu.
    """
    if torch.cuda.is_available():
        return "cuda"
    elif torch.backends.mps.is_available():
        return "mps"
    else:
        return "cpu"
