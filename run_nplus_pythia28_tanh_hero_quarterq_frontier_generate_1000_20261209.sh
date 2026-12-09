#!/usr/bin/env bash
#SBATCH --job-name=nplus-pythia28-tanh-hero-quarterq-frontier-generate-1000-20261209
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
#SBATCH --account=ellis_users
#SBATCH --partition=gpu-h200-141g-ellis
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --time=12:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=120G

set -euo pipefail

cd /scratch/work/kompatj1/summarize_from_feedback_details
mkdir -p logs outputs

module load triton/2024.1-gcc gcc/11.4.0

export HF_HOME=${HF_HOME:-/scratch/work/kompatj1/summarize_from_feedback_details/.hf_home}
export HF_DATASETS_CACHE=${HF_DATASETS_CACHE:-/scratch/work/kompatj1/summarize_from_feedback_details/.hf_datasets_cache}
export TRANSFORMERS_CACHE=${TRANSFORMERS_CACHE:-/scratch/work/kompatj1/summarize_from_feedback_details/.hf_home/transformers}
export TMPDIR=${TMPDIR:-/tmp/${USER}/nplus-${SLURM_JOB_ID:-manual}}
export TOKENIZERS_PARALLELISM=${TOKENIZERS_PARALLELISM:-false}
export PATH=/scratch/work/kompatj1/reward_composition_LLM/.venv/bin:${PATH}
export PYTHONPATH=/scratch/work/kompatj1/summarize_from_feedback_details:${PYTHONPATH:-}
mkdir -p "$TMPDIR" "$HF_DATASETS_CACHE"

VANILLA_POLICY=models/EleutherAI/pythia-2.8b-deduped/policy_model_vanilla_rm_s1_44413_tanh_hero_quarterq_h200ellis1n
NAIVE_POLICY=models/EleutherAI/pythia-2.8b-deduped/policy_model_naive_proxy_s1_44413_tanh_hero_quarterq_h200ellis1n
RESIDUAL_POLICY=models/EleutherAI/pythia-2.8b-deduped/policy_model_residual_proxy_s1_44413_tanh_hero_quarterq_h200ellis1n
PROXY_ONLY_POLICY=models/EleutherAI/pythia-2.8b-deduped/policy_model_proxy_only_s1_44413_tanh_hero_quarterq_h200ellis1n

for policy_path in "$VANILLA_POLICY" "$NAIVE_POLICY" "$RESIDUAL_POLICY" "$PROXY_ONLY_POLICY"; do
  if [[ ! -f "$policy_path/config.json" ]]; then
    echo "Policy missing at $policy_path" >&2
    exit 2
  fi
done

/scratch/work/kompatj1/reward_composition_LLM/.venv/bin/python scripts/evaluate_nplus_sft_multi_policy_frontier.py \
  --sft-repo vwxyzjn/EleutherAI_pythia-2.8b-deduped__sft__tldr \
  --sft-revision sft__44413__1708611267 \
  --base-tokenizer EleutherAI/pythia-2.8b-deduped \
  --policy vanilla "$VANILLA_POLICY" \
  --policy naive "$NAIVE_POLICY" \
  --policy residual "$RESIDUAL_POLICY" \
  --policy proxy_only "$PROXY_ONLY_POLICY" \
  --num-prompts 1000 \
  --batch-size 2 \
  --max-new-tokens 53 \
  --temperature 0.01 \
  --output-dir outputs/nplus_pythia28_tanh_hero_quarterq_frontier_1000
