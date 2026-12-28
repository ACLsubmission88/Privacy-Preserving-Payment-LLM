# Payment benchmark

The paper describes a synthetic ISO 20022 payment classification benchmark. The task is to determine whether the beneficiary account can directly receive the incoming currency (1=yes, 0=no). Reported split: 48,000 train, 6,000 validation, 6,000 test. Records use instruction, input, output fields.

The accompanying inventory records counts and SHA-256 digests of five locally available user-provided files. The plaintext validation split and the two preprocessed conditions have not been verified in this inventory. The inventory does not establish historical model-input provenance or prediction alignment.

Raw records are not included pending confirmation of public redistribution permission and review of account identifiers, remittance text and other potentially sensitive fields. Do not infer that encrypted records are safe to publish merely because they are encrypted. No prediction data are included.
