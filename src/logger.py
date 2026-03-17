import json
import os
import time

class StructuredLogger:
    """
    Handles structured logging to JSONL files for RandOpt.
    """
    
    def __init__(self, log_dir="logs"):
        self.log_dir = log_dir
        if not os.path.exists(log_dir):
            os.makedirs(log_dir)
            
        # Create a new log file with a timestamp
        timestamp = time.strftime("%Y%m%d-%H%M%S")
        self.log_file = os.path.join(log_dir, f"randopt_{timestamp}.jsonl")
        print(f"Logging session to: {self.log_file}")

    def log_entry(self, entry_type, data):
        """
        Logs a structured dictionary as a JSON line.
        
        Args:
            entry_type: String (e.g., "hyperparameters", "iteration_result").
            data: Dictionary containing the data to log.
        """
        log_data = {
            "timestamp": time.time(),
            "type": entry_type,
            **data
        }
        
        with open(self.log_file, "a") as f:
            f.write(json.dumps(log_data) + "\n")

    def log_iteration(self, query, candidates, seeds, ranked_seeds, reasoning, noise_std):
        """Helper for logging a single query iteration."""
        self.log_entry("iteration_result", {
            "query": query,
            "candidates": candidates,
            "seeds": seeds,
            "ranked_seeds": [int(s) for s in ranked_seeds],
            "reasoning": reasoning,
            "noise_std": float(noise_std)
        })

    def log_session_config(self, model_id, judge_id, num_candidates, dataset_size, noise_std, user_prompt):
        """Helper for logging session configuration."""
        self.log_entry("session_config", {
            "model_id": model_id,
            "judge_id": judge_id,
            "num_candidates": int(num_candidates),
            "dataset_size": int(dataset_size),
            "noise_std": float(noise_std),
            "user_prompt": user_prompt
        })
