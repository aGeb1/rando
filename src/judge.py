import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import re
import json
from src.utils import get_device

class LLMJudge:
    """
    Ranks candidate responses using an LLM-as-a-Judge with a user-provided prompt.
    """
    
    def __init__(self, model_id, device=None):
        self.model_id = model_id
        self.device = device or get_device()
        
        print(f"Loading Judge model: {model_id} on {self.device}")
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        # Use bfloat16 for the judge to save memory if available
        self.model = AutoModelForCausalLM.from_pretrained(
            model_id, 
            torch_dtype=torch.bfloat16, 
            device_map=self.device
        )
        self.model.eval()

    def rank_responses(self, query, responses, user_prompt, seeds):
        """
        Takes a query and multiple responses, and uses the judge to rank them.
        
        Args:
            query: The original question/query.
            responses: List of candidate response strings.
            user_prompt: The guidance for the judge.
            seeds: List of seeds corresponding to each response.
            
        Returns:
            Tuple: (List of ranked seeds, Reasoning string)
        """
        # Format the judge prompt
        # We'll use a standard template that incorporates the user's specific prompt.
        
        candidate_text = ""
        for i, (seed, resp) in enumerate(zip(seeds, responses)):
            candidate_text += f"Candidate {i} (Seed {seed}):\n{resp}\n\n"
            
        prompt = f"""
{user_prompt}

Query: {query}

Candidates:
{candidate_text}

Task: Rank the candidates from best to worst based on the criteria above. 
Provide your reasoning, and then output a JSON list of indices [best_idx, ..., worst_idx].
Format your final ranking as: RANKING: [index1, index2, ...]
"""

        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        
        with torch.no_grad():
            output_ids = self.model.generate(
                **inputs, 
                max_new_tokens=512, 
                do_sample=True, # Allow for some reasoning diversity
                temperature=0.7,
                pad_token_id=self.tokenizer.eos_token_id
            )
            
        gen_tokens = output_ids[0][inputs['input_ids'].shape[1]:]
        full_response = self.tokenizer.decode(gen_tokens, skip_special_tokens=True)
        
        # Parse the response for "RANKING: [x, y, z]"
        ranking_match = re.search(r"RANKING:\s*(\[.*?\])", full_response)
        
        ranked_seeds = []
        if ranking_match:
            try:
                indices = json.loads(ranking_match.group(1))
                ranked_seeds = [seeds[idx] for idx in indices]
            except (json.JSONDecodeError, IndexError):
                print(f"Error parsing judge's ranking from response: {full_response}")
        
        return ranked_seeds, full_response
