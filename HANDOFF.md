# N+ TL;DR RLHF Reproduction Handoff

Last updated: 2026-12-02 UTC

Remote path: `/scratch/work/kompatj1/summarize_from_feedback_details`
Repo fork: `git@github.com:jankomp/summarize_from_feedback_details.git`
Upstream repo: `https://github.com/vwxyzjn/summarize_from_feedback_details`
Original clone commit: `ee77a9abc31f5338365ee087945c5bcafac7f1ca`

## Current State

The tanh/HERO-style N+ TL;DR experiment family completed training and has
generated/evaluated 200 held-out validation prompts. The SFT-anchored frontier
judge results show the expected ordering, but the direct residual-vs-naive
comparison is effectively tied at 200 prompts.

SFT-anchored frontier results on 200 validation prompts:

```text
vanilla PPO vs SFT:    132W / 53L / 15T
naive proxy vs SFT:    152W / 41L / 7T
residual proxy vs SFT: 157W / 37L / 6T
```

Direct frontier results on the same 200 prompts:

```text
residual vs naive:    87W / 85L / 28T, win rate ignoring ties 0.5058
residual vs vanilla: 116W / 63L / 21T, win rate ignoring ties 0.6480
naive vs vanilla:    134W / 53L / 13T, win rate ignoring ties 0.7166
```

Interpretation: proxy composition clearly improves over vanilla in this run, but
there is not yet evidence that residual composition beats naive composition. The
residual-vs-naive result should be re-run on more prompts before making a method
claim.

## Active Job

Submitted a 1000-prompt generation job on 2026-12-02:

```text
21997201 nplus-pythia28-tanh-hero-frontier-generate-1000-20261202
partition: gpu-h200-141g-ellis
output: outputs/nplus_pythia28_tanh_hero_frontier_1000
```

This job generates SFT plus the three tanh/HERO policies on the first 1000
validation prompts. It does not run the frontier judge and does not need an
OpenAI API key.

Files added for this job:

```text
scripts/evaluate_nplus_sft_multi_policy_frontier.py
run_nplus_pythia28_tanh_hero_frontier_generate_1000_20261202.sh
```

Check progress with:

```bash
cd /scratch/work/kompatj1/summarize_from_feedback_details
squeue -j 21997201 -o "%.18i %.60j %.10T %.10M %.80R %.24P"
sacct -j 21997201 --format=JobID,JobName%60,State,ExitCode,Start,End,Elapsed -P
tail -80 logs/nplus-pythia28-tanh-hero-frontier-generate-1000-20261202-21997201.out
tail -80 logs/nplus-pythia28-tanh-hero-frontier-generate-1000-20261202-21997201.err
wc -l outputs/nplus_pythia28_tanh_hero_frontier_1000/policy_scores.jsonl
```

Expected final row count is 4000: `sft`, `vanilla`, `naive`, and `residual`
times 1000 prompts.

## Next Frontier Judge Run

After `policy_scores.jsonl` reaches 4000 rows, run the direct comparisons from a
clone/environment with `OPENAI_API_KEY` or `AALTO_OPENAI_API_KEY` set:

```bash
python scripts/evaluate_frontier_pairwise_judge.py \
  --config outputs/nplus_pythia28_tanh_hero_frontier_1000/frontier_config.yaml \
  --policy-scores outputs/nplus_pythia28_tanh_hero_frontier_1000/policy_scores.jsonl \
  --output-dir outputs/nplus_pythia28_tanh_hero_frontier_1000/frontier_judge_direct \
  --model gpt-5.6-sol-2026-07-09 \
  --pairs residual:naive residual:vanilla naive:vanilla \
  --num-prompts 1000 \
  --max-retries 4 \
  --request-timeout 300
```

The pairwise judge script was copied into this repo and committed:

```text
9f62a39 Add frontier pairwise judge script
scripts/evaluate_frontier_pairwise_judge.py
```

The script resumes from existing `frontier_comparisons.jsonl`, so use a fresh
`--output-dir` for a clean run.

## Data Availability

The query dataset has much more held-out data than the original 200-prompt run:

```text
dataset: vwxyzjn/summarize_from_feedback_tldr_3_filtered_oai_preprocessing_1706381144
validation:   6447 prompts
test:         6553 prompts
train:      116722 prompts
```

For the headline result, prefer the `test` split once the generation path is
settled. Validation is fine for the current diagnostic scale-up.

## Tanh/HERO Experiment Family

The current best experiment family bounds learned reward-model outputs with
`tanh` and maps the proxy reward to `[-1, 1]` using fixed p05/p95 calibration
anchors from 20k reference summaries:

```text
p05 = 0.9867522559599717
p95 = 1.694445598247719
```

Relevant model directories:

```text
models/EleutherAI/pythia-2.8b-deduped/reward_model_vanilla_s1_44413_tanh_hero_h200ellis1n
models/EleutherAI/pythia-2.8b-deduped/reward_model_residual_proxy_s1_44413_tanh_hero_h200ellis1n
models/EleutherAI/pythia-2.8b-deduped/policy_model_vanilla_rm_s1_44413_tanh_hero_h200ellis1n
models/EleutherAI/pythia-2.8b-deduped/policy_model_naive_proxy_s1_44413_tanh_hero_h200ellis1n
models/EleutherAI/pythia-2.8b-deduped/policy_model_residual_proxy_s1_44413_tanh_hero_h200ellis1n
```

Original submitted jobs:

```text
21740252  vanilla tanh RM
21740253  residual tanh RM with HERO-style proxy normalization
21740254  vanilla PPO using tanh vanilla RM, afterok:21740252
21740255  naive proxy PPO using tanh vanilla RM + normalized proxy, afterok:21740252
21740256  residual proxy PPO using tanh residual RM + normalized proxy, afterok:21740253
```

## Experimental Ladder

1. Validate that vanilla RLHF beats SFT on this substrate.
2. Test whether naive learned-plus-proxy PPO beats vanilla RLHF.
3. Test whether residual learned-plus-proxy PPO beats naive learned-plus-proxy
   PPO, ideally by direct pairwise frontier judging.

Do not infer residual-learning success from SFT-anchored comparisons alone. The
main arbiter for the method claim is direct `residual:naive` judging on held-out
prompts.

## Compressed History

The project pivoted to N+ TL;DR because the earlier GPT-Neo-1.3B
InstructGPT-style TL;DR substrate did not pass Stage 0:

```text
PPO vs SFT under frontier judge: 46W / 47L / 107T
PPO win rate ignoring ties: about 0.495
```

The released N+ 2.8B PPO checkpoint did pass Stage 0:

```text
2.8B released PPO vs SFT: 168W / 29L / 3T
```

Smaller released N+ checkpoints should not be used as fallback substrates:

```text
1B:   PPO 81W / SFT 117W / 2T
410M: PPO 29W / SFT 167W / 4T
```

Useful older Stage-0 output:

```text
outputs/nplus_pythia28_seed44413_frontier/frontier_judge/frontier_metrics.json
```

Useful failed-GPT-Neo diagnostics in the previous project:

```text
/scratch/work/kompatj1/reward_composition_LLM/outputs/instructgpt_neo13b_20261021/frontier_judge/frontier_metrics.json
/scratch/work/kompatj1/reward_composition_LLM/outputs/instructgpt_neo13b_20261021/diagnostics/ppo_reward_log_summary.json
/scratch/work/kompatj1/reward_composition_LLM/outputs/instructgpt_neo13b_20261021/diagnostics/preference_rm_frontier_agreement_metrics.json
```
