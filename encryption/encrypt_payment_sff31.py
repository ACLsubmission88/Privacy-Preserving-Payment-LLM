import math
import hashlib
import secrets
from typing import List, Optional, Union
import base64
from Crypto.Cipher import AES as CryptoAES, DES as CryptoDES
from Crypto.Util.Padding import pad as crypto_pad, unpad as crypto_unpad
from Crypto.Random import get_random_bytes
import json
import os
import re


# --- 1. 原始 FF3-1 实现 (已修复) ---
def _round_function(plaintext: int, radix: int, width: int, key: bytes, tweak: bytes, round_idx: int) -> int:
    """FF3-1 的轮函数，使用 AES-ECB."""
    # 构造 tweak: [tweak || round_idx || 0...0]，总长 8 字节
    t = list(tweak)
    t.append(round_idx)
    t.extend([0] * (7 - len(tweak)))  # 总长 8 字节
    tweak_bytes = bytes(t[:8])

    # 构造输入块: [plaintext (as bytes) || tweak]
    plaintext_bytes = plaintext.to_bytes((plaintext.bit_length() + 7) // 8 or 1, 'big')
    block = plaintext_bytes + tweak_bytes
    block = block.ljust(16, b'\x00')[:16]

    # AES-ECB 加密
    cipher = CryptoAES.new(key, CryptoAES.MODE_ECB)
    output = cipher.encrypt(block)
    
    # 将输出转换为整数并模 radix^width
    output_int = int.from_bytes(output, 'big')
    return output_int % (radix ** width)

def _ff3_encrypt(plaintext: str, key: bytes, tweak: bytes, alphabet: str = None) -> str:
    """执行 FF3-1 加密."""
    if alphabet is None:
        alphabet = ''.join(sorted(set(plaintext)))
    radix = len(alphabet)
    if not (2 <= radix <= 2**16):
        raise ValueError("Radix must be between 2 and 2^16")
    if not (2 <= len(plaintext) <= 128):
        return plaintext  # 超出范围，返回原文

    n = len(plaintext)
    u = math.ceil(n / 2)
    v = n - u
    if u < v:
        u, v = v, u

    A = plaintext[:u]
    B = plaintext[u:]

    to_int = lambda s: sum(alphabet.index(c) * (radix ** i) for i, c in enumerate(reversed(s)))
    to_str = lambda num, length: ''.join(
        alphabet[(num // (radix ** i)) % radix] for i in reversed(range(length))
    )

    try:
        a = to_int(A)
        b = to_int(B)
    except ValueError:
        return plaintext  # 字符不在 alphabet 中，返回原文

    # 修复原代码的语法错误: tweak.ljust8, b'\x00')[:8] -> tweak.ljust(8, b'\x00')[:8]
    key = key.ljust(16, b'\x00')[:16]
    tweak = tweak.ljust(8, b'\x00')[:8]

    # 8 rounds as per NIST
    for i in range(8):
        c = (b + _round_function(a, radix, v, key, tweak, i)) % (radix ** v)
        if i == 7:
            a, b = c, a
        else:
            a, b = b, c
        u, v = v, u

    # 最后一轮后，a 对应原始 B 的长度 (v)，b 对应原始 A 的长度 (u)
    # 所以结果是 to_str(b, u) + to_str(a, v)
    result = to_str(b, u) + to_str(a, v)
    return result

# --- 2. Tweak 生成器 (S-FF3-1 的核心思想) ---
class TweakGenerator:
    """
    根据上下文生成 tweak，用于 S-FF3-1 等算法。
    """
    def __init__(self, dataset_name: Optional[str] = None):
        self.dataset_name = dataset_name

    def generate_tweak(self, instruction: str, input_str: str) -> bytes: # 修正：添加逗号
        """
        根据 instruction 和 input 生成 tweak。
        这是 S-FF3-1 "结构化"的关键。
        """
        combined_context = f"{self.dataset_name or ''}_{instruction}_{input_str}" # 修正：变量名
        tweak_hash = hashlib.sha256(combined_context.encode('utf-8')).digest()
        # FF3-1 要求 tweak 长度为 0-7 字节 (56 bits)
        tweak = tweak_hash[:7]
        return tweak

    def generate_tweak_from_dataset_name(self) -> bytes:
        """仅基于数据集名称生成 tweak (适用于整个数据集有统一上下文)"""
        if not self.dataset_name:
            return b'\x00' * 7
        tweak_hash = hashlib.sha256(self.dataset_name.encode('utf-8')).digest()
        return tweak_hash[:7]

# --- 3. S-FF3-1 加密器 ---
class SFF31Cipher:
    """
    S-FF3-1 加密器，利用 TweakGenerator 提供的结构化 tweak。
    """
    def __init__(self, key: bytes, tweak_generator: TweakGenerator):
        self.key = key
        self.tweak_generator = tweak_generator

    def encrypt(self, instruction: str, input_str: str) -> str: # 修正：添加逗号
        tweak = self.tweak_generator.generate_tweak(instruction, input_str) # 修正：变量名
        alphabet = ''.join(sorted(set(input_str))) # 修正：变量名
        return _ff3_encrypt(input_str, self.key, tweak, alphabet) # 修正：变量名

# --- 6. 主加密器类 ---
class StructuredDataEncryptor:
    """
    主加密器，根据数据集类型或指令选择合适的加密策略。
    """
    def __init__(self, key: bytes, dataset_name: Optional[str] = None):
        self.key = key
        self.dataset_name = dataset_name
        self.tweak_generator = TweakGenerator(dataset_name)
        self.sff31_cipher = SFF31Cipher(key, self.tweak_generator)

    def encrypt_input(self, instruction: str, input_str: str, algorithm: str = "S-FF3-1") -> str: # 修正：添加逗号
        """
        加密 input 数据。

        Args:
            instruction: 任务指令。
            input_str: 待加密的输入数据。
            algorithm: 选择的加密算法 ("S-FF3-1", "FF3-1", "FFX", "AES-FPE", "AES-CBC")。

        Returns:
            加密后的字符串。
        """
        tweak = self.tweak_generator.generate_tweak(instruction, input_str) # 修正：变量名
        tweak_8b = tweak.ljust(8, b'\x00')[:8] # Ensure 8 bytes for AES-CBC IV

        if algorithm == "S-FF3-1":
            # S-FF3-1: 使用结构化 tweak 的 FF3-1
            return self.sff31_cipher.encrypt(instruction, input_str) # 修正：变量名
        elif algorithm == "FF3-1":
            # 标准 FF3-1: 使用固定或随机 tweak
            fixed_tweak = self.tweak_generator.generate_tweak_from_dataset_name()
            alphabet = ''.join(sorted(set(input_str))) # 修正：变量名
            return _ff3_encrypt(input_str, self.key, fixed_tweak, alphabet) # 修正：变量名
        elif algorithm == "FFX":
            # FFX: 简化版，实际应用需更复杂的基数处理
            # 这里复用 AES-FPE 的模拟实现
            return _aes_fpe_encrypt(input_str, self.key, tweak) # 修正：变量名
        elif algorithm == "AES-FPE":
             # AES-FPE: 这里简化为 AES-CBC，实际 FPE 库更复杂
            # 使用 tweak 作为 IV
            return _aes_cbc_encrypt(input_str, self.key, tweak) # 修正：变量名
        elif algorithm == "AES-CBC":
             # AES-CBC: 使用 tweak 作为 IV
            return _aes_cbc_encrypt(input_str, self.key, tweak) # 修正：变量名
        else:
            raise ValueError(f"Unsupported algorithm: {algorithm}")

    def encrypt_dataset(self, dataset: List[dict], algorithm: str = "S-FF3-1") -> List[dict]:
        """
        加密整个数据集。

        Args:
            dataset: 包含 'instruction', 'input', 'output' 的字典列表。
            algorithm: 选择的加密算法。

        Returns:
            加密后的数据集。
        """
        encrypted_dataset = []
        for item in dataset:
            encrypted_item = item.copy()
            encrypted_item["input"] = self.encrypt_input(
                item["instruction"], item["input"], algorithm
            )
            encrypted_dataset.append(encrypted_item)
        return encrypted_dataset

    def get_tweak_generator(self) -> TweakGenerator:
        """暴露 tweak 生成器，以便外部获取 tweak."""
        return self.tweak_generator

# --- 7. 新增功能：批量加密目录下所有JSON文件 ---
def batch_encrypt_json_files(directory: str, algorithm: str = "S-FF3-1"):
    """
    批量加密指定目录下的所有 .json 文件。
    加密后的文件将保存为 S-FF3-1_<原文件名>.json。
    """
    print(f"--- Starting Batch Encryption for directory: {directory} ---")

    # 获取目录下所有文件
    files = os.listdir(directory)
    json_files = [f for f in files if f.endswith('.json') and f != 'py.py'] # 排除 py.py 本身

    # 生成一个全局密钥
    key = get_random_bytes(16) # 128-bit key for AES

    for filename in json_files:
        print(f"\nEncrypting: {filename}")
        
        # 从文件名推断数据集名称 (例如，AIDS-train.json -> AIDS)
        dataset_name = filename.split('-')[0].split('.')[0] # 取第一个 '-' 或 '.' 之前的部分
        encryptor = StructuredDataEncryptor(key, dataset_name=dataset_name)

        # 读取原始数据
        filepath = os.path.join(directory, filename)
        with open(filepath, 'r', encoding='utf-8') as f:
            try:
                data = json.load(f)
            except json.JSONDecodeError as e:
                print(f"  Error loading {filename}: {e}")
                continue

        # 检查数据是否为列表
        if not isinstance(data, list):
            print(f"  Warning: {filename} is not a list of items. Skipping.")
            continue

        # 加密数据集
        encrypted_data = encryptor.encrypt_dataset(data, algorithm=algorithm)

        # 生成加密后的新文件名
        new_filename = f"S-FF3-1_{filename}"
        new_filepath = os.path.join(directory, new_filename)

        # 保存加密后的数据
        with open(new_filepath, 'w', encoding='utf-8') as f:
            json.dump(encrypted_data, f, ensure_ascii=False, indent=2)

        print(f"  Successfully saved to: {new_filename}")

    print("\n--- Batch Encryption Complete! ---")

# --- 8. AES-FPE 和 AES-CBC 的辅助函数 (为了完整性，虽然这里主要用 S-FF3-1) ---
def _aes_fpe_encrypt(plaintext: str, key: bytes, tweak: bytes) -> str:
    """
    模拟 AES-FPE (简化为 AES-CBC)。
    这里使用 tweak 作为 IV 的一部分。
    """
    data_bytes = plaintext.encode('utf-8')
    padded_data = crypto_pad(data_bytes, CryptoAES.block_size)
    # 使用 tweak 的前 16 字节作为 IV (如果 tweak 不足，则填充)
    iv = tweak.ljust(16, b'\x00')[:16]
    cipher = CryptoAES.new(key, CryptoAES.MODE_CBC, iv=iv)
    encrypted_bytes = cipher.encrypt(padded_data)
    return base64.b64encode(encrypted_bytes).decode('utf-8')

def _aes_cbc_encrypt(plaintext: str, key: bytes, tweak: bytes) -> str:
    """使用 AES-CBC 加密字符串."""
    data_bytes = plaintext.encode('utf-8')
    padded_data = crypto_pad(data_bytes, CryptoAES.block_size)
    # 使用 tweak 的前 16 字节作为 IV (如果 tweak 不足，则填充)
    iv = tweak.ljust(16, b'\x00')[:16]
    cipher = CryptoAES.new(key, CryptoAES.MODE_CBC, iv=iv)
    encrypted_bytes = cipher.encrypt(padded_data)
    return base64.b64encode(encrypted_bytes).decode('utf-8')


# Payment dataset adapter: preserve original experimental cipher core.
from pathlib import Path
import argparse

ROOT = Path.cwd()
DATASET_NAME = "beneficiary_currency"

def encrypt_payment_input(instruction, plaintext, key):
    if not plaintext:
        raise ValueError("Empty input")
    alphabet = ''.join(sorted(set(plaintext)))
    if len(alphabet) < 2 or len(plaintext) < 2:
        raise ValueError("Input outside cipher domain")
    # Keep each half small enough for the legacy 16-byte AES input block.
    width = min(16, 2 * (64 // math.ceil(math.log2(len(alphabet)))))
    if width < 2:
        raise ValueError("Unsupported alphabet")
    base = TweakGenerator(DATASET_NAME).generate_tweak(instruction, plaintext)
    chunks = [plaintext[i:i+width] for i in range(0, len(plaintext), width)]
    if len(chunks) > 1 and len(chunks[-1]) == 1:
        chunks[-1] = chunks[-2][-1] + chunks[-1]
        chunks[-2] = chunks[-2][:-1]
    result = ''.join(_ff3_encrypt(chunk, key, hashlib.sha256(base + i.to_bytes(8, 'big')).digest()[:7], alphabet) for i, chunk in enumerate(chunks))
    if len(result) != len(plaintext) or result == plaintext:
        raise RuntimeError("Encryption validation failed")
    return result

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--limit', type=int, default=None, help='Smoke test only; writes separate sample files')
    args = parser.parse_args()
    root = args.root
    if args.limit is not None and args.limit < 1:
        parser.error('--limit must be positive')
    candidates = [root] + [p for p in root.iterdir() if p.is_dir() and p.name != 'encry']
    sources = [p for p in candidates if all((p / f'{n}.json').is_file() for n in ('train','dev','test'))]
    if len(sources) != 1:
        raise RuntimeError('Expected exactly one folder containing train.json, dev.json, test.json')
    source = sources[0]
    out = root / 'encry'
    out.mkdir(exist_ok=True)
    key_path = root / 'payment_sff31_key.hex'
    if key_path.exists():
        key = bytes.fromhex(key_path.read_text().strip())
    else:
        key = get_random_bytes(16)
        with key_path.open('x') as f:
            f.write(key.hex())
    if len(key) != 16:
        raise ValueError('Expected 16-byte key')
    for split in ('train','dev','test'):
        data = json.loads((source / f'{split}.json').read_text(encoding='utf-8-sig'))
        if not isinstance(data, list):
            raise ValueError('Expected JSON array')
        if args.limit is not None:
            data = data[:args.limit]
        name = f'S-FF3-1_{split}' + ('_sample' if args.limit is not None else '') + '.json'
        dest = out / name
        tmp = dest.with_suffix('.tmp')
        print(f'Encrypting {split}: {len(data)} records', flush=True)
        with tmp.open('w', encoding='utf-8') as f:
            f.write('[\n')
            for i, item in enumerate(data):
                if not all(isinstance(item.get(k), str) for k in ('instruction','input','output')):
                    raise ValueError(f'Invalid record {split}:{i}')
                row = dict(item)
                row['input'] = encrypt_payment_input(item['instruction'], item['input'], key)
                if i: f.write(',\n')
                json.dump(row, f, ensure_ascii=False)
                if (i+1) % 100 == 0 or i+1 == len(data):
                    print(f'{split}: {i+1}/{len(data)}', flush=True)
            f.write('\n]\n')
        tmp.replace(dest)
        print(f'Saved {dest}', flush=True)
    print('Done. Keep key private and separate from the training files.')

if __name__ == '__main__':
    main()
