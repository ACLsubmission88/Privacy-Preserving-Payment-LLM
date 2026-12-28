# Encryption research scripts

These scripts are adapted from supplied research source files. The payment script uses message- and block-dependent tweaks; the MCQA scripts are separate implementations. They are experimental legacy Feistel constructions, not verified implementations of standardized FF3-1 and not recommended for production cryptography. Historical run provenance and exact ciphertext reproduction have not been verified.

## Setup

`pip install -r requirements.txt`

Payment: `python encrypt_payment_sff31.py --root /path/to/payment --limit 2` (requires train.json, dev.json, test.json; creates or reads a local key file). Remove the limit for a full run. Keep the key and data outside the repository.

MCQA: set SFF31_KEY_HEX privately to a fresh 16-byte key in hexadecimal, then run `python encrypt_preprocessed.py --pre_file input.json --out_file output.json --dataset_name example`.

Public-release changes: removed the hard-coded default key from the MCQA wrapper, require a 16-byte key, and replaced the payment script's local Windows root with the current directory. Core cipher functions were not changed. Python syntax checked only; no runtime or security validation performed. Never publish historical keys.
