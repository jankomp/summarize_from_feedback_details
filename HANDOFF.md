# N+ TL;DR RLHF Reproduction Handoff

Last updated: 2026-12-08 UTC

Remote path: `/scratch/work/kompatj1/summarize_from_feedback_details`
Repo fork: `git@github.com:jankomp/summarize_from_feedback_details.git`
Upstream repo: `https://github.com/vwxyzjn/summarize_from_feedback_details`
Original clone commit: `ee77a9abc31f5338365ee087945c5bcafac7f1ca`

## Current State

The tanh/HERO-style N+ TL;DR experiment family completed training and has now
been judged on 1000 held-out validation prompts. The SFT-anchored 200-prompt
frontier judge results show the expected ordering, and the 1000-prompt direct
comparison confirms that residual-vs-naive is effectively tied.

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

Direct frontier results on 1000 validation prompts:

```text
residual vs naive:    442W / 438L / 120T, win rate ignoring ties 0.5023
residual vs vanilla:  618W / 294L / 88T, win rate ignoring ties 0.6776
naive vs vanilla:     648W / 279L / 73T, win rate ignoring ties 0.6990
```

Interpretation: proxy composition clearly improves over vanilla in this run, but
there is no evidence that residual composition beats naive composition at the
current reward-model data scale.

Half-query SFT-anchored 1000-prompt frontier judge results:

```text
vanilla PPO vs SFT:      2W / 997L / 1T
naive proxy vs SFT:    618W / 355L / 27T, win rate ignoring ties 0.6351
residual proxy vs SFT: 647W / 345L / 8T,  win rate ignoring ties 0.6522
```

The half-query vanilla PPO checkpoint is mostly collapsed: 927/1000 generated
validation summaries are empty even after matching PPO validation generation
with fixed `min_new_tokens=max_new_tokens`. The pairwise judge script now
auto-scores empty-vs-nonempty comparisons as a win for the nonempty summary and
empty-vs-empty as a tie to avoid unnecessary API calls.

## Active Job

Submitted quarter-reward-model-query jobs on 2026-12-08 to test whether the
residual method separates more clearly from naive summation at lower feedback
budgets. The reward-model training set is quartered from 92832 to 23208
preference pairs; all PPO jobs keep the full 1000000-query PPO budget/steps.

Storage repair before submission:

```text
Deleted top-level /scratch/work/kompatj1/.cache and pip-cache.
Deleted obsolete exploratory 2.8B checkpoints not used by current full/half
tanh/HERO analysis:
  reward_model_residual_proxy_s1_44413_h200ellis1n
  reward_model_residual_proxy_s1_44413_hero_norm_reg_h200ellis1n
  policy_model_naive_proxy_s1_44413_h200short
  policy_model_naive_proxy_s1_44413_hero_norm_h200ellis1n
  policy_model_residual_proxy_s1_44413_h200rm_h200ellis1n
  policy_model_residual_proxy_s1_44413_hero_norm_reg_h200ellis1n
Kept reward_composition, reward_composition_LLM, and the current tanh/HERO
full-query and half-query checkpoints/results.
Scratch after cleanup: about 152G used / 49G available.
```

Quarter-query reward-model jobs:

```text
22165141 nplus-pythia28-vanilla-rm-tanh-hero-quarterq-h200ellis1n-20261208
         trains vanilla RM on 23208 preference pairs
22165142 nplus-pythia28-residual-rm-tanh-hero-quarterq-h200ellis1n-20261208
         trains residual RM on 23208 preference pairs
partition: gpu-h200-141g-ellis
```

Quarter-query dependent PPO jobs:

```text
22165144 nplus-pythia28-vanilla-ppo-tanh-hero-quarterq-h200ellis1n-20261208
         dependency: afterok:22165141
22165145 nplus-pythia28-naive-proxy-ppo-tanh-hero-quarterq-h200ellis1n-20261208
         dependency: afterok:22165141
22165146 nplus-pythia28-residual-proxy-ppo-tanh-hero-quarterq-h200ellis1n-20261208
         dependency: afterok:22165142
```

Quarter-query proxy-only PPO baseline:

```text
22165143 nplus-pythia28-proxy-only-ppo-tanh-hero-quarterq-h200ellis1n-20261208
         no RM dependency; uses HERO-normalized proxy reward only
```

Files added for this job family:

```text
run_nplus_pythia28_vanilla_rm_tanh_hero_quarterq_h200ellis1n_20261208.sh
run_nplus_pythia28_residual_rm_tanh_hero_quarterq_h200ellis1n_20261208.sh
run_nplus_pythia28_vanilla_ppo_tanh_hero_quarterq_h200ellis1n_20261208.sh
run_nplus_pythia28_naive_proxy_ppo_tanh_hero_quarterq_h200ellis1n_20261208.sh
run_nplus_pythia28_residual_proxy_ppo_tanh_hero_quarterq_h200ellis1n_20261208.sh
run_nplus_pythia28_proxy_only_ppo_tanh_hero_quarterq_h200ellis1n_20261208.sh
```

Expected model directories:

```text
models/EleutherAI/pythia-2.8b-deduped/reward_model_vanilla_s1_44413_tanh_hero_quarterq_h200ellis1n
models/EleutherAI/pythia-2.8b-deduped/reward_model_residual_proxy_s1_44413_tanh_hero_quarterq_h200ellis1n
models/EleutherAI/pythia-2.8b-deduped/policy_model_vanilla_rm_s1_44413_tanh_hero_quarterq_h200ellis1n
models/EleutherAI/pythia-2.8b-deduped/policy_model_naive_proxy_s1_44413_tanh_hero_quarterq_h200ellis1n
models/EleutherAI/pythia-2.8b-deduped/policy_model_residual_proxy_s1_44413_tanh_hero_quarterq_h200ellis1n
models/EleutherAI/pythia-2.8b-deduped/policy_model_proxy_only_s1_44413_tanh_hero_quarterq_h200ellis1n
```

Check progress with:

```bash
cd /scratch/work/kompatj1/summarize_from_feedback_details
squeue -j 22165141,22165142,22165143,22165144,22165145,22165146 -o "%.18i %.80j %.10T %.10M %.80R %.24P"
sacct -j 22165141,22165142,22165143,22165144,22165145,22165146 --format=JobID,JobName%80,State,ExitCode,Start,End,Elapsed -P
tail -80 logs/nplus-pythia28-vanilla-rm-tanh-hero-quarterq-h200ellis1n-20261208-22165141.out
tail -80 logs/nplus-pythia28-residual-rm-tanh-hero-quarterq-h200ellis1n-20261208-22165142.out
```

## Completed Half-Query Job

Submitted half-reward-model-query jobs on 2026-12-03 to test whether residual
learning helps more when the learned reward model has fewer preference pairs.
The reward-model training set is halved from 92832 to 46416 preference pairs;
the dependent PPO jobs keep the full 1000000-query PPO budget.

```text
22038408 nplus-pythia28-residual-rm-tanh-hero-halfq-h200ellis1n-20261203
         completed successfully
22038409 nplus-pythia28-vanilla-rm-tanh-hero-halfq-h200ellis1n-20261203
         failed after training/eval during model save because scratch quota was full
22055641 nplus-pythia28-vanilla-rm-tanh-hero-halfq-h200ellis1n-20261203
         replacement vanilla RM job after freeing quota
partition: gpu-h200-141g-ellis
```

Dependent full-PPO jobs:

```text
22038414 nplus-pythia28-residual-proxy-ppo-tanh-hero-halfq-h200ellis1n-20261203
         dependency: afterok:22038408
22038415 nplus-pythia28-naive-proxy-ppo-tanh-hero-halfq-h200ellis1n-20261203
         canceled after dependency became unsatisfied
22038416 nplus-pythia28-vanilla-ppo-tanh-hero-halfq-h200ellis1n-20261203
         canceled after dependency became unsatisfied
22055662 nplus-pythia28-naive-proxy-ppo-tanh-hero-halfq-h200ellis1n-20261203
         dependency: afterok:22055641
22055664 nplus-pythia28-vanilla-ppo-tanh-hero-halfq-h200ellis1n-20261203
         dependency: afterok:22055641
```

Storage repair on 2026-12-03:

```text
Deleted old outputs/smoke (~26G) and the partial failed vanilla halfq RM
checkpoint (~3.3G). This brought scratch quota use down from 214G/214G to about
197G/214G before resubmitting the vanilla side.
```

Original dependency plan was:

```text
22038415 nplus-pythia28-naive-proxy-ppo-tanh-hero-halfq-h200ellis1n-20261203
         dependency: afterok:22038409
22038416 nplus-pythia28-vanilla-ppo-tanh-hero-halfq-h200ellis1n-20261203
         dependency: afterok:22038409
```

Files added for this job family:

```text
run_nplus_pythia28_vanilla_rm_tanh_hero_halfq_h200ellis1n_20261203.sh
run_nplus_pythia28_residual_rm_tanh_hero_halfq_h200ellis1n_20261203.sh
run_nplus_pythia28_vanilla_ppo_tanh_hero_halfq_h200ellis1n_20261203.sh
run_nplus_pythia28_naive_proxy_ppo_tanh_hero_halfq_h200ellis1n_20261203.sh
run_nplus_pythia28_residual_proxy_ppo_tanh_hero_halfq_h200ellis1n_20261203.sh
```

Model directories for this job family:

```text
models/EleutherAI/pythia-2.8b-deduped/reward_model_vanilla_s1_44413_tanh_hero_halfq_h200ellis1n
models/EleutherAI/pythia-2.8b-deduped/reward_model_residual_proxy_s1_44413_tanh_hero_halfq_h200ellis1n
models/EleutherAI/pythia-2.8b-deduped/policy_model_vanilla_rm_s1_44413_tanh_hero_halfq_h200ellis1n
models/EleutherAI/pythia-2.8b-deduped/policy_model_naive_proxy_s1_44413_tanh_hero_halfq_h200ellis1n
models/EleutherAI/pythia-2.8b-deduped/policy_model_residual_proxy_s1_44413_tanh_hero_halfq_h200ellis1n
```

Check progress with:

```bash
cd /scratch/work/kompatj1/summarize_from_feedback_details
squeue -j 22038414,22055641,22055662,22055664 -o "%.18i %.70j %.10T %.10M %.80R %.24P"
sacct -j 22038408,22038409,22038414,22055641,22055662,22055664 --format=JobID,JobName%70,State,ExitCode,Start,End,Elapsed -P
tail -80 logs/nplus-pythia28-residual-rm-tanh-hero-halfq-h200ellis1n-20261203-22038408.out
tail -80 logs/nplus-pythia28-vanilla-rm-tanh-hero-halfq-h200ellis1n-20261203-22055641.out
```

Scheduler note for future runs: use the Ellis priority H200 partition
`--partition=gpu-h200-141g-ellis` and include an explicit GPU request such as
`--gpus=1` or `--gpus-per-node=4`. CPU-only jobs are not allowed on GPU
partitions, so do not submit future GPU-partition jobs without a GPU request.

## Next Frontier Judge Run

After the half-query PPO jobs finish, generate SFT plus the three half-query
policies on held-out prompts and run the direct comparisons from a
clone/environment with `OPENAI_API_KEY` or `AALTO_OPENAI_API_KEY` set.

The previous 1000-prompt direct judge command was:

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

## Future Grouped Bar Chart Figure

After the quarter-query PPO jobs finish, generate SFT plus the quarter-query
vanilla/naive/residual/proxy-only policies on the same 1000 validation prompts
and run SFT-anchored pairwise judging. The intended figure should show
improvement over SFT by feedback-query budget:

```text
x-axis groups: feedback preference-pair budget used by the learned RM
               full = 92832, half = 46416, quarter = 23208
bars per group: vanilla PPO, naive learned+proxy PPO, residual learned+proxy PPO
bar height: win-rate vs SFT minus 0.5, using frontier judge results
labels: actual query/pair budget on each group
dashed horizontal reference: proxy-only PPO vs SFT
```

The diagnostic hypothesis is that vanilla may fail to improve over SFT at lower
RM data budgets, while proxy composition remains positive and residual
composition may separate more clearly from naive summation at the quarter-query
budget.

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
