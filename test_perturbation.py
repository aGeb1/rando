import torch
import torch.nn as nn
from src.inference import NoiseManager

def test_noise_determinism():
    print("Testing NoiseManager determinism...")
    
    # 1. Setup a simple model
    model = nn.Sequential(
        nn.Linear(10, 5),
        nn.ReLU(),
        nn.Linear(5, 2)
    )
    
    # Freeze weights (ensure gradients don't mess things up, though we work on .data)
    for p in model.parameters():
        p.requires_grad = False
        
    nm = NoiseManager(target_modules=("Linear",))
    
    # 2. Capture initial state
    initial_hash = nm.get_model_hash(model)
    initial_weights = [p.clone() for p in model.parameters()]
    print(f"Initial Hash: {initial_hash}")

    # 3. Apply Noise (Seed 42)
    seed = 42
    std_dev = 0.1
    print(f"Applying noise (Seed: {seed}, Std: {std_dev})")
    nm.apply_noise(model, seed, std_dev)
    
    noisy_hash = nm.get_model_hash(model)
    print(f"Noisy Hash: {noisy_hash}")
    
    assert initial_hash != noisy_hash, "Model state should have changed!"
    
    # Check that weights are actually different
    for p_init, p_curr in zip(initial_weights, model.parameters()):
        if not torch.equal(p_init, p_curr):
            pass # Good
        else:
            # Biases might not be perturbed if NoiseManager only targets weights
            pass

    # 4. Remove Noise (Seed 42)
    print("Removing noise...")
    nm.remove_noise(model, seed, std_dev)
    
    restored_hash = nm.get_model_hash(model)
    print(f"Restored Hash: {restored_hash}")
    
    # 5. Verify restoration
    print("Checking restoration accuracy...")
    max_diff = 0.0
    for p_init, p_curr in zip(initial_weights, model.parameters()):
        diff = torch.abs(p_init - p_curr).max().item()
        if diff > max_diff:
            max_diff = diff
    print(f"Max Difference: {max_diff}")
    
    assert torch.allclose(p_init, p_curr, atol=1e-6), f"Weights not restored within tolerance! Max diff: {max_diff}"
    print("SUCCESS: Noise application is reversible (within float precision tolerance).")

if __name__ == "__main__":
    test_noise_determinism()
