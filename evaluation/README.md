# Evaluation utilities
Newly written reproduction utilities, not historical experiment scripts. Python 3 standard library only.

Run `python evaluation/check_reference.py` from the repository to check the arithmetic of the already published Table 2 reference CSV. This does not verify model outputs.

Run `python evaluation/calculate_metrics.py predictions.jsonl --gold gold_label --pred prediction` on an authentic prediction export (CSV or JSONL). Labels must be 0 or 1; invalid labels fail rather than being silently dropped. Precision, recall and F1 use class 1; macro F1 averages both classes. Zero denominators yield zero. The script assumes each record contains its own correct gold label; it does not establish provenance or align exports. No historical predictions, logits or sample mappings are included. Do not use row order for cross-condition comparisons without verified IDs.
