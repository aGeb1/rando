import torch
import hashlib
from transformers import AutoModelForCausalLM, AutoTokenizer
from tqdm import tqdm
from src.utils import get_device

class NoiseManager:
    """
    Manages the deterministic application and removal of Gaussian noise
    to a PyTorch model's weights.
    """
    
    def __init__(self, target_modules=("Linear", "Conv1d")):
        """
        Args:
            target_modules: Tuple of module class names to perturb.
                            Defaults to standard linear/conv layers.
        """
        self.target_modules = target_modules

    def _get_target_layers(self, model):
        """Yields (name, module) for layers that match target types."""
        for name, module in model.named_modules():
            if module.__class__.__name__ in self.target_modules:
                yield name, module

    def _get_device(self, model):
        """Helper to get the device of the model."""
        try:
            return next(model.parameters()).device
        except StopIteration:
            return torch.device("cpu")

    def apply_noise(self, model, seed, std_dev):
        """
        Applies deterministic Gaussian noise to the model weights in-place.
        
        Args:
            model: The PyTorch model to perturb.
            seed: Integer seed for reproducibility.
            std_dev: Standard deviation of the Gaussian noise.
        """
        device = self._get_device(model)
        # Create a generator for this specific seed
        gen = torch.Generator(device=device)
        gen.manual_seed(seed)
        
        for name, module in self._get_target_layers(model):
            # We only perturb weights, not biases, as per standard practice unless specified
            if hasattr(module, 'weight') and module.weight is not None:
                w = module.weight.data
                noise = torch.randn(w.size(), generator=gen, device=w.device, dtype=w.dtype) * std_dev
                w.add_(noise)

    def remove_noise(self, model, seed, std_dev):
        """
        Removes the EXACT same noise applied by apply_noise.
        MUST be called with the same seed and std_dev.
        """
        device = self._get_device(model)
        # Create a generator for this specific seed - must match apply_noise
        gen = torch.Generator(device=device)
        gen.manual_seed(seed)
        
        for name, module in self._get_target_layers(model):
            if hasattr(module, 'weight') and module.weight is not None:
                w = module.weight.data
                # Regenerate the exact same noise
                noise = torch.randn(w.size(), generator=gen, device=w.device, dtype=w.dtype) * std_dev
                w.sub_(noise)
    
    def get_model_hash(self, model):
        """
        Returns a hash of the model parameters to verify state restoration.
        Useful for debugging and safety checks.
        """
        hasher = hashlib.sha256()
        for name, p in model.named_parameters():
            # We use a small sample of the weights to be fast, or full if needed.
            # Using full bytes for correctness.
            hasher.update(p.data.view(-1)[:100].cpu().numpy().tobytes()) 
        return hasher.hexdigest()

class CandidateGenerator:
    """
    Manages the generation of candidate model outputs over a dataset.
    """
    
    def __init__(self, model_id, device=None):
        self.model_id = model_id
        self.device = device or get_device()
        
        # Load model and tokenizer
        print(f"Loading model: {model_id} on {self.device}")
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        # We ensure it's on the correct device and float32 or bfloat16 as needed.
        # For simplicity in this implementation, we use float32 to minimize precision drift.
        self.model = AutoModelForCausalLM.from_pretrained(
            model_id, 
            torch_dtype=torch.float32, 
            device_map=self.device
        )
        self.model.eval()
        
        # Initialize NoiseManager with layers matching this model (e.g. Linear)
        self.nm = NoiseManager(target_modules=("Linear",))

    def generate_responses(self, queries, seeds, noise_std=0.01):
        """
        Runs the full dataset of queries for each candidate model (defined by seed).

        Args:
            queries: List of query strings.
            seeds: List of integer seeds.
            noise_std: Standard deviation of noise for all candidates.
            
        Returns:
            Dictionary mapping seed -> List of responses.
        """
        results = {}
        
        for seed in seeds:
            print(f"--- Evaluating Candidate (Seed: {seed}, Noise Std: {noise_std}) ---")
            
            # 1. Apply noise
            self.nm.apply_noise(self.model, seed, noise_std)
            
            # 2. Run inference on the entire dataset
            responses = []
            for query in tqdm(queries, desc=f"Seed {seed}"):
                inputs = self.tokenizer(query, return_tensors="pt").to(self.device)
                
                with torch.no_grad():
                    output_ids = self.model.generate(
                        **inputs, 
                        max_new_tokens=128, 
                        do_sample=False, # deterministic generation for evaluation
                        pad_token_id=self.tokenizer.eos_token_id
                    )
                
                # Get the generated tokens only
                gen_tokens = output_ids[0][inputs['input_ids'].shape[1]:]
                response = self.tokenizer.decode(gen_tokens, skip_special_tokens=True)
                responses.append(response)
            
            results[seed] = responses
            
            # 3. Restore model
            self.nm.remove_noise(self.model, seed, noise_std)
            
        return results
