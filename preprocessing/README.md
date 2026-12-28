# Preprocessing source

Archived user-supplied MCQA preprocessing implementation, unchanged except filename. The two supplied preprocess scripts are byte-identical. This is not a verified historical Table 2 payment implementation.

The script expects alpaca_text_test.json beside it, writes substituted_input and token logs, and defaults to replacement ratio 0.20. The payment paper specifies 0.195; setting that ratio alone does not establish payment compatibility. The original CLI is MCQA-oriented.

Dependencies (versions not recovered): torch, transformers, huggingface_hub, nltk, sentence-transformers. Models: Qwen/Qwen3-4B-Instruct-2507 and sentence-transformers/all-MiniLM-L6-v2. NLTK resources are required (see source). The source can use an optional model mirror.

Example MCQA invocation from this directory: python preprocess.py --max_replace_ratio 0.20 --subset_size 10

Syntax parsed successfully; model execution not tested. Lexicons are supplied separately only after their redistribution rights are confirmed. Use --academic_word_list_path and --domain_lexicon_path to specify local copies. Do not commit model caches or logs containing input data.
