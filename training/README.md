# Training and inference launchers

New reproduction helpers, not recovered historical launch scripts. Run from a compatible LLaMA-Factory environment with GPU support. The exact historical framework version and inference settings have not been verified. Register the actual train/dev/test files in `data/dataset_info.json` using the aliases in the configuration files; the public dataset inventory alone is not sufficient to run training.

Run `bash training/run_train.sh plain` (or `plain_pre`, `sff31`, `sff31_pre`). Review the proposed YAML settings before running. For inference, copy `training/predict.example.yaml`, set the verified adapter path, matching test alias and unique output directory, then run `bash training/run_predict.sh path/to/config.yaml` from the repository root. Greedy decoding and the output token limit are proposed defaults, not historical claims. Check the installed LLaMA-Factory version for supported arguments.

No training or inference was executed for this package. No historical logs, weights or predictions are included. The scripts do not establish that checkpoint-1200 was optimal or reproduce the reported metrics without further validation.
