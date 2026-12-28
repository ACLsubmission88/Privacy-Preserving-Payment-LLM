# Privacy-Preserving Payment LLM

Research code and reproduction materials for **Preserving LLM Performance under Field Encryption for Privacy-Sensitive Payment Processing**.

## Overview

The study investigates binary classification of serialized ISO 20022 payment messages: whether a beneficiary account can directly receive the incoming currency. It compares plaintext and S-FF3-1 research encryption conditions, with and without preprocessing. The preprocessing approach uses candidate substitutions, semantic similarity, surprisal and POS matching with unweighted Copeland ranking. The paper reports a replacement ratio of 0.195. The archived MCQA implementation is not a verified historical payment implementation.

## Repository layout

| Directory | Contents |
|---|---|
| [preprocessing](preprocessing/) | Archived MCQA preprocessing source and dependencies |
| [encryption](encryption/) | Adapted payment and MCQA encryption research scripts |
| [data/payment](data/payment/) | Dataset inventory and documentation; no raw records |
| [configs/table2](configs/table2/) | Four proposed reproduction configurations |
| [training](training/) | New LLaMA-Factory training and inference launchers |
| [evaluation](evaluation/) | New binary classification metric and reference-check utilities |
| [results/table2](results/table2/) | Paper-reported reference metrics, not prediction exports |
| [docs/table2](docs/table2/) | Configuration provenance and Pre export version notes |

## Reported Table 2 results

| Condition | Correct / test size | Accuracy |
|---|---:|---:|
| Plaintext | 5178 / 6000 | 86.30% |
| Plaintext + Pre | 5229 / 6000 | 87.15% |
| S-FF3-1 | 4929 / 6000 | 82.15% |
| S-FF3-1 + Pre | 5124 / 6000 | 85.40% |

These are paper reference values. The encrypted condition improves by 3.25 percentage points with preprocessing; the plaintext condition improves by 0.85 percentage points. These aggregate differences do not establish paired sample-level corrections.

## Environment

Use Python 3, a GPU environment compatible with BF16, and a compatible LLaMA-Factory installation. The model is Qwen/Qwen3-4B-Instruct-2507. The archived preprocessing code also uses sentence-transformers/all-MiniLM-L6-v2 and NLTK resources.

```bash
pip install -r preprocessing/requirements.txt
pip install -r encryption/requirements.txt
```

Exact historical package versions have not been recovered. Consult the module READMEs for additional model, lexicon and framework requirements. No lockfile or tested end-to-end environment is supplied.

## Reproduction workflow

1. Obtain authorized payment data and verify the train/dev/test splits (reported sizes 48,000/6,000/6,000). Consult `data/payment/README.md` and its inventory. Raw data and lexicons are not included.
2. Review the preprocessing and encryption module documentation. The MCQA preprocessing source requires adaptation and validation for payment messages. Keep original XML separately; transformed text is for classification, not payment execution. Use fresh private research keys and never publish them.
3. Register the four conditions' datasets in `data/dataset_info.json` using the aliases in the proposed YAML files. Review the settings and verify compatibility with the installed framework. The proposed configurations use rank 16, alpha 32, dropout 0, BF16, and the qwen3_nothink template. The proposed learning rate, accumulation and evaluation interval are not recovered historical settings.
4. From the repository root, launch a selected condition:

```bash
bash training/run_train.sh plain
# Other condition names: plain_pre, sff31, sff31_pre
```

5. Copy `training/predict.example.yaml` to a local configuration, set the actual adapter, matching test alias and output directory, then run:

```bash
bash training/run_predict.sh path/to/config.yaml
```

6. Export authentic predictions with their verified gold labels and stable sample identifiers. Compute metrics using the evaluation utility:

```bash
python evaluation/calculate_metrics.py predictions.jsonl --gold gold_label --pred prediction
```

The following command checks reference-count arithmetic only and requires no model:

```bash
python evaluation/check_reference.py
```

## Reproducibility status and limitations

This repository is a partial reproduction resource, not a complete historical experiment archive. The four original training YAMLs and trainer states have not been recovered and linked to Table 2. Checkpoint-1200 optimality is unverified. The proposed training and inference scripts have not been executed end to end. Original predictions, logits, stable payment-ID mappings and export logs are not supplied. Version 2 of the Pre export is designated as the author's reference; the reported version 1 data-entry error has not been independently established. Neither version is authenticated by this designation. Do not align predictions by row order without verified identifiers.

The encryption scripts are experimental research constructions, not verified standardized FF3-1 implementations or production security tools. Exact historical ciphertext reproduction is unverified. The repository does not currently provide a complete reproduction of other paper tables.

## Data and responsible use

The paper describes a synthetic payment benchmark. Raw records are withheld pending redistribution and privacy review. The inventory is not proof of model-input provenance. Do not commit keys, credentials, private payment information, or unverified predictions presented as measured outputs. Public visibility alone does not grant a license to redistribute third-party data or code; consult the applicable rights before reuse.
