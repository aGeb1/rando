import torch
import json
import argparse
import os
from src.inference import CandidateGenerator
from src.judge import LLMJudge
from src.logger import StructuredLogger
from collections import Counter

def main():
    parser = argparse.ArgumentParser(description="RandOpt: Randomized Optimization for LLMs")
    parser.add_argument("--model_id", type=str, required=True, help="Base model ID (e.g. Qwen/Qwen2.5-7B)")
    parser.add_argument("--judge_id", type=str, required=True, help="Judge model ID (e.g. meta-llama/Llama-3.1-8B-Instruct)")
    parser.add_argument("--dataset_path", type=str, required=True, help="Path to JSONL queries file")
    parser.add_argument("--num_candidates", type=int, default=5, help="Number of random models to generate")
    parser.add_argument("--noise_std", type=float, default=0.01, help="Standard deviation for weight noise")
    parser.add_argument("--user_prompt", type=str, required=True, help="Prompt guidance for the LLM judge")
    parser.add_argument("--output_dir", type=str, default="results", help="Directory for final rankings")
    
    args = parser.parse_args()
    
    logger = StructuredLogger()
    
    # 1. Load Dataset
    with open(args.dataset_path, "r") as f:
        queries = [json.loads(line)["query"] for line in f]
    
    logger.log_session_config(
        args.model_id, args.judge_id, args.num_candidates, 
        len(queries), args.noise_std, args.user_prompt
    )
    
    # 2. Generation Phase (Load Base Model)
    seeds = [i for i in range(args.num_candidates)]
    
    generator = CandidateGenerator(args.model_id)
    all_responses = generator.generate_responses(queries, seeds, args.noise_std)
    
    # Offload/Unload Base Model to free VRAM for the Judge
    del generator.model
    torch.cuda.empty_cache()
    
    # 3. Judging Phase (Load Judge Model)
    judge = LLMJudge(args.judge_id)
    
    cumulative_rankings = Counter()
    
    print("\n--- Starting Judging Phase ---")
    for i, query in enumerate(queries):
        print(f"Ranking Query {i+1}/{len(queries)}...")
        
        query_responses = [all_responses[seed][i] for seed in seeds]
        
        ranked_seeds, reasoning = judge.rank_responses(
            query, query_responses, args.user_prompt, seeds
        )
        
        # Log this iteration
        logger.log_iteration(query, query_responses, seeds, ranked_seeds, reasoning, args.noise_std)
        
        # Cumulative scoring: Give points based on rank
        if ranked_seeds:
            # Point-based scoring (Simple Borda Count)
            for rank, seed in enumerate(ranked_seeds):
                score = len(seeds) - rank
                cumulative_rankings[seed] += score

    # 4. Final Aggregation
    print("\n--- Final Cumulative Rankings ---")
    sorted_rankings = cumulative_rankings.most_common()
    for seed, score in sorted_rankings:
        print(f"Seed {seed}: Score {score}")

    # Save final results
    results = {
        "model_id": args.model_id,
        "noise_std": args.noise_std,
        "rankings": [{"seed": s, "score": c} for s, c in sorted_rankings]
    }
    
    if not os.path.exists(args.output_dir):
        os.makedirs(args.output_dir)
        
    with open(f"{args.output_dir}/final_rankings.json", "w") as f:
        json.dump(results, f, indent=4)

if __name__ == "__main__":
    main()
