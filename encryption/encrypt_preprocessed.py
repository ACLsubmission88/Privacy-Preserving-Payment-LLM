# -*- coding: utf-8 -*-
"""
S-FF3-1 加密预处理后的数据集（标准 alpaca 格式: instruction / input / output）。
- 只加密 input 字段，instruction/output 原样保留
- tweak = sha256(f"{dataset_name}_{instruction}_{input}")[:7]  (context-aware)
- 流式逐条写出 + 定期 flush，中断不丢已完成部分
用法:
  python encrypt_preprocessed.py --pre_file output/alpaca/pre_test.json \
      --out_file enc/alpaca/S-FF3-1-K+_pre_test.json \
      --dataset_name alpaca_test
密钥: 必须通过环境变量 SFF31_KEY_HEX 或 --key_hex 提供。
"""
from __future__ import annotations
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from enc import AlpacaTextEncryptor

FLUSH_EVERY = 50  # 每 N 条 flush 一次


def parse_args():
    ap = argparse.ArgumentParser(description="S-FF3-1 加密预处理后的标准 alpaca 数据集")
    ap.add_argument("--pre_file", required=True, help="预处理输出 JSON（列表）")
    ap.add_argument("--out_file", required=True, help="加密输出 JSON 路径")
    ap.add_argument("--dataset_name", required=True, help="数据集名（进入 tweak，如 alpaca_test）")
    ap.add_argument("--key_hex", default=os.environ.get("SFF31_KEY_HEX"), help="hex 密钥（推荐环境变量）")
    ap.add_argument("--algorithm", default="S-FF3-1", choices=["S-FF3-1", "FF3-1"], help="加密算法")
    return ap.parse_args()


def main():
    args = parse_args()
    if not os.path.isfile(args.pre_file):
        print(f"[ERROR] 输入不存在: {args.pre_file}")
        sys.exit(1)

    if not args.key_hex:
        raise SystemExit("Set SFF31_KEY_HEX before running")
    key = bytes.fromhex(args.key_hex)
    if len(key) != 16:
        raise SystemExit("Expected a 16-byte key")
    encryptor = AlpacaTextEncryptor(key=key, dataset_name=args.dataset_name)

    with open(args.pre_file, "r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        print(f"[ERROR] 数据集必须是列表: {args.pre_file}")
        sys.exit(1)

    n = len(data)
    print(f"[ENC] {args.pre_file}: {n} 条 | dataset_name={args.dataset_name} | algorithm={args.algorithm}")

    t0 = time.time()
    os.makedirs(os.path.dirname(os.path.abspath(args.out_file)), exist_ok=True)
    # 断点续跑：若输出已完整（能解析且条数一致）则跳过
    if os.path.isfile(args.out_file):
        try:
            with open(args.out_file, "r", encoding="utf-8") as f:
                existing = json.load(f)
            if isinstance(existing, list) and len(existing) == n:
                print(f"[ENC] 输出已存在且完整（{len(existing)} 条），跳过加密")
                return
            print(f"[ENC] 输出已存在但不完整（{len(existing) if isinstance(existing, list) else '?'} 条），重新加密")
        except Exception:
            print("[ENC] 输出已存在但损坏，重新加密")

    tmp_file = args.out_file + ".tmp"
    done = 0
    first = True
    with open(tmp_file, "w", encoding="utf-8") as f:
        f.write("[\n")
        for item in data:
            if not isinstance(item, dict):
                continue
            instruction = str(item.get("instruction", ""))
            input_str = str(item.get("input", ""))
            enc_item = dict(item)
            enc_item["input"] = encryptor.encrypt_input(instruction, input_str, algorithm=args.algorithm)
            if not first:
                f.write(",\n")
            f.write(json.dumps(enc_item, ensure_ascii=False))
            first = False
            done += 1
            if done % FLUSH_EVERY == 0:
                f.flush()
                rate = done / max(1e-9, time.time() - t0)
                eta = (n - done) / max(1e-9, rate)
                print(f"[PROGRESS] {done}/{n} ({rate:.0f}/s, ETA {eta/60:.1f}min)", flush=True)
        f.write("\n]")
        f.flush()
    os.replace(tmp_file, args.out_file)  # 原子替换，避免半截文件被误认为完成

    dt = time.time() - t0
    print(f"[DONE] {done} 条 -> {args.out_file}  ({dt:.1f}s, {done/max(1e-9, dt):.0f}/s)")


if __name__ == "__main__":
    main()
