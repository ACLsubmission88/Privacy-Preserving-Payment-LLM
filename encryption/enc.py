# -*- coding: utf-8 -*-
"""
S-FF3-1 encryption script for pre_alpaca_text_test.json.
Purpose:
Only encrypt one preprocessed Alpaca dataset:
pre_alpaca_text_test.json
Remove KG/entity synonym replacement, SBERT, model vocabulary loading,
chemical molecule encryption, and sequence encryption branches.
Keep the core S-FF3-1 logic: context-aware tweak + FF3-1 format-preserving encryption.
Input:
pre_alpaca_text_test.json
Output:
./test_enc/S-FF3-1-K+_pre_alpaca_text_test.json
Each output item keeps instruction/output unchanged and replaces input with encrypted input.
"""
from __future__ import annotations
import hashlib
import json
import math
import os
from typing import List, Optional

try:
    from Crypto.Cipher import AES as CryptoAES
    from Crypto.Random import get_random_bytes
    _HAS_PYCRYPTO = True
except ModuleNotFoundError:
    from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes
    from cryptography.hazmat.backends import default_backend
    _HAS_PYCRYPTO = False
    
    def get_random_bytes(n: int) -> bytes:
        return os.urandom(n)

    class _AESECBEncryptor:
        def __init__(self, key: bytes):
            self.key = key

        def encrypt(self, block: bytes) -> bytes:
            cipher = Cipher(algorithms.AES(self.key), modes.ECB(), backend=default_backend())
            encryptor = cipher.encryptor()
            return encryptor.update(block) + encryptor.finalize()

    class CryptoAES:
        MODE_ECB = "ECB"

        @staticmethod
        def new(key: bytes, mode):
            if mode != CryptoAES.MODE_ECB:
                raise ValueError("Only AES ECB mode is supported.")
            return _AESECBEncryptor(key)

# ============================================================
# 1. FF3-1 Core Implementation
# ============================================================
def _round_function(
    plaintext: int,
    radix: int,
    width: int,
    key: bytes,
    tweak: bytes,
    round_idx: int,
) -> int:
    """FF3-1 round function using AES-ECB."""
    t = list(tweak)
    t.append(round_idx)
    t.extend([0] * (7 - len(tweak)))
    tweak_bytes = bytes(t[:8])
    plaintext_bytes = plaintext.to_bytes((plaintext.bit_length() + 7) // 8 or 1, "big")
    block = plaintext_bytes + tweak_bytes
    block = block.ljust(16, b"\x00")[:16]
    cipher = CryptoAES.new(key, CryptoAES.MODE_ECB)
    output = cipher.encrypt(block)
    output_int = int.from_bytes(output, "big")
    return output_int % (radix ** width)

def _ff3_encrypt(plaintext: str, key: bytes, tweak: bytes, alphabet: Optional[str] = None) -> str:
    """
    FF3-1-like format-preserving encryption.
    Notes:
    - Preserves text length.
    - Preserves the alphabet set of the input block.
    - Supports long text by splitting into 512-character blocks.
    """
    if not plaintext:
        return plaintext
    
    max_block_length = 512
    if len(plaintext) > max_block_length:
        encrypted_parts = []
        for i in range(0, len(plaintext), max_block_length):
            block = plaintext[i:i + max_block_length]
            encrypted_parts.append(_ff3_encrypt(block, key, tweak, alphabet=None))
        return " ".join(encrypted_parts)

    if alphabet is None:
        alphabet = "".join(sorted(set(plaintext)))

    radix = len(alphabet)
    if not (2 <= radix <= 2**16):
        return plaintext

    n = len(plaintext)
    if n < 2:
        return plaintext

    u = math.ceil(n / 2)
    v = n - u
    if u < v:
        u, v = v, u

    a_str = plaintext[:u]
    b_str = plaintext[u:]

    def to_int(s: str) -> int:
        return sum(alphabet.index(c) * (radix ** i) for i, c in enumerate(reversed(s)))

    def to_str(num: int, length: int) -> str:
        return "".join(alphabet[(num // (radix ** i)) % radix] for i in reversed(range(length)))

    try:
        a = to_int(a_str)
        b = to_int(b_str)
    except ValueError:
        return plaintext

    key = key.ljust(16, b"\x00")[:16]
    tweak = tweak.ljust(8, b"\x00")[:8]

    for i in range(8):
        c = (b + _round_function(a, radix, v, key, tweak, i)) % (radix ** v)
        if i == 7:
            a, b = c, a
        else:
            a, b = b, c
        u, v = v, u   

    return to_str(b, u) + to_str(a, v)

# ============================================================
# 2. Context-aware Tweak Generator
# ============================================================
class TweakGenerator:
    """Generate context-aware tweak for S-FF3-1."""
    def __init__(self, dataset_name: Optional[str] = None):
        self.dataset_name = dataset_name

    def generate_tweak(self, instruction: str, input_str: str) -> bytes:
        """Generate a 7-byte tweak from dataset name, instruction, and input."""
        combined_context = f"{self.dataset_name or ''}_{instruction}_{input_str}"
        tweak_hash = hashlib.sha256(combined_context.encode("utf-8")).digest()
        return tweak_hash[:7]

    def generate_tweak_from_dataset_name(self) -> bytes:
        """Generate a fixed 7-byte tweak from dataset name only."""
        if not self.dataset_name:
            return b"\x00" * 7
        tweak_hash = hashlib.sha256(self.dataset_name.encode("utf-8")).digest()
        return tweak_hash[:7]

# ============================================================
# 3. S-FF3-1 Cipher
# ============================================================
class SFF31Cipher:
    """S-FF3-1 cipher with context-aware tweak."""
    def __init__(self, key: bytes, tweak_generator: TweakGenerator):
        self.key = key
        self.tweak_generator = tweak_generator

    def encrypt(self, instruction: str, input_str: str) -> str:
        tweak = self.tweak_generator.generate_tweak(instruction, input_str)
        alphabet = "".join(sorted(set(input_str)))
        return _ff3_encrypt(input_str, self.key, tweak, alphabet)

# ============================================================
# 4. Alpaca-only Input Encryptor
# ============================================================
class AlpacaTextEncryptor:
    """
    Alpaca-only encryptor.
    Important:
    - No KG/entity replacement.
    - No SBERT.
    - No candidate dictionary.
    - No chemical/sequence branch.
    - Only directly encrypt item["input"] using S-FF3-1.
    """
    def __init__(self, key: bytes, dataset_name: str = "ALPACA"):
        self.key = key
        self.dataset_name = dataset_name
        self.tweak_generator = TweakGenerator(dataset_name)
        self.sff31_cipher = SFF31Cipher(key, self.tweak_generator)

    def encrypt_input(self, instruction: str, input_str: str, algorithm: str = "S-FF3-1") -> str:
        if algorithm == "S-FF3-1":
            return self.sff31_cipher.encrypt(instruction, input_str)

        if algorithm == "FF3-1":
            fixed_tweak = self.tweak_generator.generate_tweak_from_dataset_name()
            alphabet = "".join(sorted(set(input_str)))
            return _ff3_encrypt(input_str, self.key, fixed_tweak, alphabet)

        # Fallback: use S-FF3-1.
        return self.sff31_cipher.encrypt(instruction, input_str)

    def encrypt_dataset(self, dataset: List[dict], algorithm: str = "S-FF3-1") -> List[dict]:
        encrypted_dataset = []
        for idx, item in enumerate(dataset):
            if not isinstance(item, dict):
                print(f"[WARNING] Skip non-dict item at index {idx}")
                continue

            encrypted_item = item.copy()
            instruction = str(encrypted_item.get("instruction", ""))
            input_str = str(encrypted_item.get("input", ""))

            encrypted_item["input"] = self.encrypt_input(instruction, input_str, algorithm=algorithm)
            encrypted_dataset.append(encrypted_item)

        return encrypted_dataset

# ============================================================
# 5. Encrypt One Preprocessed Alpaca File Only
# ============================================================
def encrypt_json_file(directory: str, filename: str, algorithm: str = "S-FF3-1") -> None:
    """
    Encrypt only the specified preprocessed Alpaca JSON file in the given directory.
    Output to test_enc directory.
    """
    print(f"--- Starting encryption for file: {filename} ---")
    filepath = os.path.join(directory, filename)
    if not os.path.isfile(filepath):
        print(f"[ERROR] File not found: {filepath}")
        return
        
    key = get_random_bytes(16)
    # 只加密 pre_alpaca_text_test.json，输出到 test_enc
    output_dir = os.path.join(directory, "test_enc")
    os.makedirs(output_dir, exist_ok=True)

    print(f"[INFO] Input file: {filepath}")
    print(f"[INFO] Algorithm: {algorithm}")
    print("[INFO] Mode: single preprocessed Alpaca file - direct S-FF3-1 input encryption")
    print("[INFO] Output directory: test_enc")

    with open(filepath, "r", encoding="utf-8") as f:
        data = json.load(f)

    if not isinstance(data, list):
        raise ValueError(f"Dataset must be a list of dicts: {filepath}")

    print(f"[INFO] Loaded records: {len(data)}")

    # Use filename (without extension) as dataset name
    dataset_name = os.path.splitext(filename)[0]
    encryptor = AlpacaTextEncryptor(key, dataset_name=dataset_name)
    encrypted_data = encryptor.encrypt_dataset(data, algorithm=algorithm)

    new_filename = f"S-FF3-1-K+_{filename}"
    new_filepath = os.path.join(output_dir, new_filename)

    with open(new_filepath, "w", encoding="utf-8") as f:
        json.dump(encrypted_data, f, ensure_ascii=False, indent=2)

    print(f"[DONE] Successfully saved encrypted dataset to: {new_filepath}")
    print(f"--- Encryption complete for {filename}! ---\n")

# ============================================================
# 6. Main Entry - Only One Preprocessed Alpaca File
# ============================================================
if __name__ == "__main__":
    current_dir = os.path.dirname(os.path.abspath(__file__))
    # 只对 pre_alpaca_text_test.json 进行加密，不再处理其他数据集。
    target_file = "pre_alpaca_text_test_fixed.json"

    print("=" * 60)
    print("S-FF3-1 Single Preprocessed Alpaca Dataset Encryption")
    print("=" * 60)
    print(f"Target file: {target_file}")
    print("Output directory: test_enc")
    print("=" * 60 + "\n")

    try:
        encrypt_json_file(current_dir, target_file, algorithm="S-FF3-1")
    except Exception as e:
        print(f"[ERROR] Failed to process {target_file}: {e}")

    print("=" * 60)
    print("Encryption finished!")
    print("Encrypted file is saved in: test_enc/")
    print("=" * 60)