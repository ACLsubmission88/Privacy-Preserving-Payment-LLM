Table 2 proposed reproduction configurations
Paper: acl-industry-revision(4)(2).pdf, section 3.1 and appendix B.
Paper-supported: Qwen3-4B-Instruct-2507, BF16, qwen3_nothink, batch size 1 per device, cutoff 2048, 20 planned epochs, shared hyperparameters; saved adapter r=16 alpha=32 dropout=0 accompanies A/B prompts, not independently linked to all four runs.
Proposed, not historically verified: seven target modules, learning rate 5e-5, accumulation 8, eval/save interval 100, eval batch 1, cosine, warmup 0, AdamW, seed 42, logging 5, best-loss selection. These are choices informed by other records, not recovered Table 2 settings.
Register dataset aliases and verify separate 48000 train / 6000 dev / 6000 test per condition. Do not use test for checkpoint selection. No max_steps imposed: checkpoint-1200 optimality is not established. No historical logs or predictions generated. Configs not executed or version-tested.
