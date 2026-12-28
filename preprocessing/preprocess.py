# -*- coding: utf-8 -*-
"""
MCQ dataset token substitution with Copeland Ranking ONLY.
NO THRESHOLDS - Pure pairwise comparison across 4 dimensions.
Features (4 dimensions for Copeland comparison):
sentence_cosine: 越大越好 (语义相似度)
token_cosine: 越大越好 (完整词 span 的上下文化相似度)
entropy: 越小越好 (信息量/意外程度)
pos_match: 匹配得 1 分，不匹配得 0 分 (词性兼容性)
Decision Logic:
Collect all candidates (no hard gates)
Pairwise comparison on each dimension
Winner of each comparison gets 1 point (NO WEIGHTS)
Select candidate with highest total Copeland Score
If only 1 candidate: accept directly
Important:
Requires tokenizer encodes "A", "B", "C", "D" each as single token.
"""
from __future__ import annotations
import os
import re
import json
import math
import gc
import argparse
from dataclasses import dataclass
from typing import List, Tuple, Dict, Optional, Any, Generator
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from huggingface_hub import snapshot_download
import nltk
from nltk.tokenize import TreebankWordTokenizer

# ================= Config (Copeland Ranking ONLY - NO THRESHOLDS, NO WEIGHTS) =================
@dataclass
class Config:
    # -------- Candidate generation --------
    top_k: int = 10
    topM_schedule: Tuple[int, ...] = (200, 500, 1000, 2000, 4000)
    cos_threshold_schedule: Tuple[float, ...] = (
        0.70, 0.65, 0.60, 0.55, 0.50, 0.45, 0.40, 0.35, 0.30, 0.20, 0.10, 0.0
    )
    nn_fallback_k: int = 8000
    max_unique_words: int = 20000
    only_alpha_tokens: bool = True
    word_regex: str = r"^[A-Za-z]+$"
    # -------- Replacement policy (NO THRESHOLDS) --------
    max_replace_ratio: float = 0.20
    skip_capitalized: bool = True
    skip_short_len: int = 2
    skip_stopwords: bool = True

    # -------- Feature scaling (unused in pure Copeland, kept for compatibility) --------
    clip_entropy_gain_bits: float = 8.0
    scale_entropy_gain_bits: float = 1.0 / 4.0
    clip_lm_logp_gain: float = 5.0
    scale_lm_logp_gain: float = 1.0 / 2.0

    pos_tagset: str = "universal"

    # -------- Token entropy (unigram over dataset input) --------
    entropy_laplace_alpha: float = 1.0

    # -------- Professional-term protection --------
    protect_professional_tokens: bool = True
    professional_fusion_mode: str = "or"  # or, and, entropy_only, awl_only, domain_only
    professional_entropy_bits_threshold: float = 13.0
    professional_min_count: int = 2
    academic_word_list_path: Optional[str] = None
    domain_lexicon_path: Optional[str] = None
    awl_casefold: bool = True

    # -------- SBERT Config --------
    use_sbert: bool = True
    sbert_model_name: str = "all-MiniLM-L6-v2"
    sbert_device: str = "cuda"
    sbert_cache_dir: Optional[str] = None
    sbert_use_mirror: bool = True

    # -------- Hugging Face download config --------
    hf_model_name: str = "Qwen/Qwen3-4B-Instruct-2507"
    hf_cache_dir: Optional[str] = None
    hf_use_mirror: bool = False

# ================= Path helpers =================
def norm_path(p: Optional[str]) -> Optional[str]:
    if p is None:
        return None
    p = str(p).strip().strip('"').strip("'")
    p = p.replace("\\", "/")
    return os.path.abspath(p)

def ensure_file(path: str, desc: str):
    if not path:
        raise FileNotFoundError(f"{desc} path is empty")
    if not os.path.isfile(path):
        raise FileNotFoundError(f"{desc} not found: {path}")

def ensure_dir(path: str, desc: str):
    if not path:
        raise FileNotFoundError(f"{desc} path is empty")
    if not os.path.isdir(path):
        raise FileNotFoundError(f"{desc} not found: {path}")

# ================= Tokenization / Detokenization =================
_tb = TreebankWordTokenizer()
def word_tokenize_offline(text: str) -> List[str]:
    return _tb.tokenize(text)

_PUNCT_RIGHT = re.compile(r'^[.,!?:;)}\]]+$')
_OPEN_BR = {"(", "[", "{"}
_CONTRACTIONS = {"'s", "n't", "'re", "'ve", "'ll", "'d", "'m"}

def append_token(text: str, token: str) -> str:
    if not text:
        return token
    if _PUNCT_RIGHT.match(token):
        return text + token
    if token in _CONTRACTIONS:
        return text + token
    if token in _OPEN_BR:
        return (text + token) if text.endswith(" ") else (text + " " + token)
    if text and text[-1] in _OPEN_BR:
        return text + token
    return (text + token) if text.endswith(" ") else (text + " " + token)

def detok(tokens: List[str]) -> str:
    s = ""
    for t in tokens:
        s = append_token(s, t)
    return s

def build_prefix_text(tokens: List[str], upto_exclusive: int) -> str:
    s = ""
    for t in tokens[:upto_exclusive]:
        s = append_token(s, t)
    return s

# ================= NLTK POS =================
def ensure_nltk_pos_resources():
    resource_paths = [
        "taggers/averaged_perceptron_tagger",
        "taggers/averaged_perceptron_tagger/",
        "taggers/averaged_perceptron_tagger_eng",
        "taggers/averaged_perceptron_tagger_eng/",
        "taggers/universal_tagset",
        "taggers/universal_tagset/",
    ]
    missing_pkgs = []
    for p in resource_paths:
        try:
            nltk.data.find(p)
        except LookupError:
            if "averaged_perceptron_tagger_eng" in p:
                missing_pkgs.append("averaged_perceptron_tagger_eng")
            elif "averaged_perceptron_tagger" in p:
                missing_pkgs.append("averaged_perceptron_tagger")
            elif "universal_tagset" in p:
                missing_pkgs.append("universal_tagset")
    missing_pkgs = list(dict.fromkeys(missing_pkgs))
    for pkg in missing_pkgs:
        try:
            nltk.download(pkg, quiet=True)
        except Exception:
            pass

def pos_tag_tokens(tokens: List[str], tagset: str = "universal") -> List[Tuple[str, str]]:
    ensure_nltk_pos_resources()
    try:
        return nltk.pos_tag(tokens, tagset=tagset)
    except LookupError as e:
        raise RuntimeError(
            "NLTK POS tagger resource missing. Please run:\n"
            "  python -c \"import nltk; "
            "nltk.download('averaged_perceptron_tagger'); "
            "nltk.download('averaged_perceptron_tagger_eng'); "
            "nltk.download('universal_tagset')\"\n"
            f"Original error: {e}"
        )
    except Exception:
        return nltk.pos_tag(tokens)

# ================= Token self-information model =================
class TokenEntropy:
    def __init__(self, counts: Dict[str, int], total: int, vocab_size: int, alpha: float):
        self.counts = counts
        self.total = total
        self.V = max(1, vocab_size)
        self.alpha = float(alpha)

    def prob(self, w: str) -> float:
        c = self.counts.get(w.lower(), 0)
        num = c + self.alpha
        den = self.total + self.alpha * self.V
        return float(num) / float(den)

    def entropy_bits(self, w: str) -> float:
        p = self.prob(w)
        return -math.log(p, 2.0)

def iter_json_records(filepath: str) -> Generator[Dict[str, Any], None, None]:
    """流式读取 JSON 列表文件，避免一次性加载到内存"""
    with open(filepath, "r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError(f"Dataset must be a list: {filepath}")
    for rec in data:
        if isinstance(rec, dict):
            yield rec

class StreamingJSONArray:
    """流式写入 JSON 数组，逐条落盘，不占用内存"""
    def __init__(self, filepath: str):
        self.f = open(filepath, "w", encoding="utf-8")
        self.f.write("[\n")
        self._first = True

    def append(self, obj: Any):
        if not self._first:
            self.f.write(",\n")
        json.dump(obj, self.f, ensure_ascii=False)
        self._first = False

    def close(self):
        self.f.write("\n]")
        self.f.close()

def build_unigram_entropy_from_files(filepaths: List[str], cfg: Config) -> TokenEntropy:
    wr = re.compile(cfg.word_regex)
    counts: Dict[str, int] = {}
    total = 0
    for fp in filepaths:
        for rec in iter_json_records(fp):
            inp = rec.get("input", "")
            if not isinstance(inp, str) or not inp.strip():
                continue
            toks = word_tokenize_offline(inp.strip())
            for t in toks:
                if cfg.only_alpha_tokens and not wr.fullmatch(t):
                    continue
                key = t.lower()
                counts[key] = counts.get(key, 0) + 1
                total += 1
    vocab_size = len(counts)
    if total == 0:
        counts = {"dummy": 1}
        total = 1
        vocab_size = 1
    return TokenEntropy(counts, total, vocab_size, cfg.entropy_laplace_alpha)

# ================= Professional-term protection helpers =================
def load_word_list(path: Optional[str], casefold: bool = True) -> set:
    words = set()
    if not path:
        return words
    try:
        if os.path.isfile(path):
            with open(path, "r", encoding="utf-8") as f:
                for line in f:
                    w = line.strip()
                    if not w:
                        continue
                    words.add(w.lower() if casefold else w)
    except Exception:
        pass
    return words

def is_professional_token(
    token: str,
    entropy_model: TokenEntropy,
    cfg: Config,
    awl_words: Optional[set] = None,
    domain_words: Optional[set] = None,
) -> Tuple[bool, Dict[str, Any]]:
    t = token.lower() if cfg.awl_casefold else token
    count = int(entropy_model.counts.get(token.lower(), 0))
    bits = float(entropy_model.entropy_bits(token))
    high_entropy = (bits >= float(cfg.professional_entropy_bits_threshold) and count >= int(cfg.professional_min_count))
    in_awl = (t in awl_words) if awl_words is not None else False
    in_domain = (t in domain_words) if domain_words is not None else False
    mode = str(cfg.professional_fusion_mode).lower().strip()
    if mode == "entropy_only":
        protect = high_entropy
    elif mode == "awl_only":
        protect = in_awl
    elif mode == "domain_only":
        protect = in_domain
    elif mode == "and":
        protect = high_entropy and (in_awl or in_domain)
    else:
        protect = high_entropy or in_awl or in_domain

    return protect, {
        "entropy_bits": bits,
        "count": count,
        "high_entropy": high_entropy,
        "in_awl": in_awl,
        "in_domain_lexicon": in_domain,
        "fusion_mode": mode,
    }

# ================= Local LM utilities =================
class LocalLM:
    def __init__(
        self,
        model_dir: Optional[str] = None,
        model_name: str = "Qwen/Qwen3-4B-Instruct-2507",
        cache_dir: Optional[str] = None,
        use_mirror: bool = False,
    ):
        if use_mirror:
            os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
            print("[INFO] Set HF endpoint to: https://hf-mirror.com")
        model_source = None
        if model_dir:
            model_dir = os.path.abspath(model_dir)
            if os.path.isdir(model_dir):
                model_source = model_dir
                print(f"[INFO] Loading LocalLM from local directory: {model_source}")
            else:
                print(f"[WARNING] Local model directory not found: {model_dir}")
                print(f"[INFO] Falling back to Hugging Face model: {model_name}")

        if model_source is None:
            if cache_dir:
                os.makedirs(cache_dir, exist_ok=True)
            print(f"[INFO] Downloading/loading LocalLM from Hugging Face: {model_name}")
            model_source = snapshot_download(
                repo_id=model_name,
                cache_dir=cache_dir,
                resume_download=True,
            )
            print(f"[INFO] Hugging Face model ready at: {model_source}")

        self.tok = AutoTokenizer.from_pretrained(model_source, trust_remote_code=True, use_fast=False)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_source,
            trust_remote_code=True,
            local_files_only=True,
            dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
            device_map="auto" if torch.cuda.is_available() else None,
        )
        if not torch.cuda.is_available():
            self.model.to("cpu")
        self.model.eval()
        emb = self.model.get_input_embeddings().weight.detach()
        self.emb = emb.float()
        self.emb_norm = torch.nn.functional.normalize(self.emb, dim=-1)
        self.hidden_size = int(self.emb.shape[1])

    @property
    def device(self):
        return next(self.model.parameters()).device

    def encode_ids(self, text: str) -> List[int]:
        return self.tok(text, add_special_tokens=False).input_ids

    def decode_id(self, tid: int) -> str:
        return self.tok.decode([tid], skip_special_tokens=True)

    def next_token_logprobs(self, prefix_ids: List[int]) -> torch.Tensor:
        if len(prefix_ids) == 0:
            bos = self.tok.bos_token_id
            input_ids = torch.tensor([[bos if bos is not None else 0]], dtype=torch.long, device=self.device)
        else:
            input_ids = torch.tensor([prefix_ids], dtype=torch.long, device=self.device)
        with torch.no_grad():
            logits = self.model(input_ids=input_ids).logits
        last_logits = logits[0, -1, :]
        return torch.log_softmax(last_logits, dim=-1)

    def cosine_sim(self, a_id: int, b_id: int) -> float:
        return float(torch.dot(self.emb_norm[a_id], self.emb_norm[b_id]).item())

    def nearest_by_cosine(self, orig_id: int, k: int) -> List[int]:
        v = self.emb_norm[orig_id]
        sims = torch.matmul(self.emb_norm, v)
        _, top_ids = torch.topk(sims, k=min(k, sims.shape[0]))
        return top_ids.tolist()

    def sentence_vec_from_text(self, text: str) -> torch.Tensor:
        ids = self.encode_ids(text)
        if not ids:
            return torch.zeros((self.hidden_size,), device=self.device)
        t = torch.tensor(ids, device=self.device)
        v = self.emb_norm[t].mean(dim=0)
        return torch.nn.functional.normalize(v, dim=-1)

    def word_subtoken_span(self, tokens: List[str], word_index: int) -> Optional[Tuple[str, List[int], int, int]]:
        if word_index < 0 or word_index >= len(tokens):
            return None
        prefix_text = build_prefix_text(tokens, word_index)
        prefix_ids = self.encode_ids(prefix_text) if prefix_text else []
        full_text = detok(tokens[:word_index + 1])
        full_ids = self.encode_ids(full_text)
        start = len(prefix_ids)
        end = len(full_ids)
        if end <= start:
            return None
        return full_text, full_ids, start, end

    def contextual_word_vec(self, tokens: List[str], word_index: int, layer: int = -1) -> torch.Tensor:
        span = self.word_subtoken_span(tokens, word_index)
        if span is None:
            return torch.zeros((self.hidden_size,), device=self.device)
        full_text, full_ids, start, end = span
        encoded = self.tok(full_text, add_special_tokens=False, return_tensors="pt")
        input_ids = encoded["input_ids"].to(self.device)
        attention_mask = encoded.get("attention_mask")
        if attention_mask is not None:
            attention_mask = attention_mask.to(self.device)
        with torch.no_grad():
            outputs = self.model(input_ids=input_ids, attention_mask=attention_mask, output_hidden_states=True)
        hidden = outputs.hidden_states[layer][0]
        seq_len = hidden.shape[0]
        start = min(start, seq_len)
        end = min(end, seq_len)
        if end <= start:
            return torch.zeros((self.hidden_size,), device=self.device)
        vec = hidden[start:end].mean(dim=0).float()
        return torch.nn.functional.normalize(vec, dim=-1)

    def contextual_word_cosine(self, orig_tokens: List[str], cand_tokens: List[str], word_index: int, layer: int = -1) -> float:
        v1 = self.contextual_word_vec(orig_tokens, word_index, layer=layer)
        v2 = self.contextual_word_vec(cand_tokens, word_index, layer=layer)
        if torch.count_nonzero(v1).item() == 0 or torch.count_nonzero(v2).item() == 0:
            return 0.0
        return float(torch.dot(v1, v2).item())

# ================= SBERT Sentence Encoder =================
class SentenceEncoder:
    def __init__(self, model_name: str, device: str, cache_dir: Optional[str] = None, use_mirror: bool = True, local_path: Optional[str] = None):
        print(f"[INFO] Attempting to load Sentence Encoder.")
        print(f"[INFO] Local path specified: {local_path if local_path else 'None (will attempt download)'}")
        print(f"[INFO] Cache directory: {cache_dir if cache_dir else 'default'}")
        print(f"[INFO] Using mirror: {use_mirror}")
        self.available = False
        self.model = None
        self.device = device
        if local_path and os.path.isdir(local_path):
            print(f"[INFO] Found local path: {local_path}. Attempting load...")
            try:
                from sentence_transformers import SentenceTransformer
                self.model = SentenceTransformer(local_path, device=device, trust_remote_code=True)
                print(f"[INFO] Model loaded from local path: {local_path}")
                self.model.eval()
                self.available = True
                print(f"[INFO] SBERT encoder loaded successfully from local path on {device}")
                return
            except Exception as e:
                print(f"[ERROR] Failed to load SBERT from local path: {type(e).__name__}: {e}")

        if local_path:
            print(f"[WARNING] Local path '{local_path}' was provided but loading failed. Attempting download/fallback.")

        if use_mirror:
            os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'
            print("[INFO] Set HF endpoint to: https://hf-mirror.com")

        try:
            from sentence_transformers import SentenceTransformer
            print("[INFO] Found sentence_transformers package.")
            if cache_dir:
                os.makedirs(cache_dir, exist_ok=True)
            print(f"[INFO] Starting download/load for {model_name} from HuggingFace Hub...")
            self.model = SentenceTransformer(model_name, device=device, cache_folder=cache_dir, trust_remote_code=True)
            self.model.eval()
            self.available = True
            print(f"[INFO] SBERT encoder loaded successfully from HuggingFace Hub on {device}")
        except Exception as e:
            print(f"[ERROR] Unexpected error while loading SBERT: {type(e).__name__}: {e}")

        if not self.available:
            print("[WARNING] SBERT failed to load. Will fallback to LocalLM sentence vectors.")

    def encode_sentence(self, text: str) -> torch.Tensor:
        if not self.available or self.model is None:
            raise RuntimeError("SBERT model not available.")
        embedding = self.model.encode(text, convert_to_tensor=True, normalize_embeddings=True, show_progress_bar=False)
        return embedding

# ================= Candidate extraction helpers =================
WORD_RE_CACHE: Dict[str, re.Pattern] = {}
def _word_re(cfg: Config) -> re.Pattern:
    if cfg.word_regex not in WORD_RE_CACHE:
        WORD_RE_CACHE[cfg.word_regex] = re.compile(cfg.word_regex)
    return WORD_RE_CACHE[cfg.word_regex]

def normalize_decoded_token(dec: str) -> Optional[str]:
    dec = dec.replace("\u0120", " ").strip()
    if not dec or " " in dec:
        return None
    return dec

def get_original_rep_id(lm: LocalLM, prefix_text: str, token_text: str) -> Optional[int]:
    prefix_ids = lm.encode_ids(prefix_text) if prefix_text else []
    cont = append_token(prefix_text, token_text)[len(prefix_text):]
    full_ids = lm.encode_ids(prefix_text + cont)
    if len(full_ids) <= len(prefix_ids):
        return None
    return full_ids[len(prefix_ids)]

def build_word_candidates_from_topM(lm: LocalLM, next_logp: torch.Tensor, topM: int, cfg: Config) -> Dict[str, int]:
    _, top_ids = torch.topk(next_logp, k=min(topM, next_logp.shape[0]))
    wr = _word_re(cfg)
    word_to_tid: Dict[str, int] = {}
    for tid in top_ids.tolist():
        dec = normalize_decoded_token(lm.decode_id(int(tid)))
        if not dec or not wr.fullmatch(dec):
            continue
        if dec not in word_to_tid:
            word_to_tid[dec] = int(tid)
        if len(word_to_tid) >= cfg.max_unique_words:
            break
    return word_to_tid

# ================= Utilities =================
def is_stopword(w: str) -> bool:
    s = {"the", "a", "an", "and", "or", "but", "if", "then", "else", "when", "while",
         "of", "to", "in", "on", "at", "for", "from", "by", "with", "as", "is", "are", "was", "were",
         "be", "been", "being", "it", "this", "that", "these", "those", "i", "you", "he", "she", "they", "we",
         "my", "your", "his", "her", "their", "our"}
    return w.lower() in s

_NUMERAL_WORDS = {"zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
                  "first", "second", "third", "fourth", "fifth", "sixth", "seventh", "eighth", "ninth", "tenth"}
_OPTION_LETTERS = {"A", "B", "C", "D"}

def should_skip_token(cfg: Config, tok: str) -> bool:
    t = tok.strip()
    if t in _OPTION_LETTERS or t.isdigit() or t.lower() in _NUMERAL_WORDS:
        return True
    if any(q in t for q in ['"', "'", "`"]):
        return True
    if len(t) <= cfg.skip_short_len:
        return True
    if cfg.skip_capitalized and t[:1].isupper():
        return True
    if cfg.skip_stopwords and is_stopword(t):
        return True
    return False

def pos_compatible(pos_orig: str, pos_cand: str) -> bool:
    if pos_orig in ("X",) or pos_cand in ("X",):
        return True
    if pos_orig == pos_cand:
        return True
    if (pos_orig, pos_cand) in {("NOUN", "PROPN"), ("PROPN", "NOUN")}:
        return True
    return False

# ================= Copeland Ranking Logic =================
def copeland_ranking_select_4dim(valid_cands: List[Dict[str, Any]]) -> Tuple[Optional[Dict[str, Any]], str]:
    n = len(valid_cands)
    if n == 0:
        return None, "copeland_empty"
    if n == 1:
        valid_cands[0]["copeland_score"] = 0.0
        valid_cands[0]["dimension_wins"] = {"sentence_cos": 0, "token_cos": 0, "entropy": 0, "pos_match": 0}
        valid_cands[0]["total_wins"] = 0
        valid_cands[0]["comparison_details"] = "single_candidate_auto_accept"
        return valid_cands[0], "copeland_single"

    for c in valid_cands:
        c["dimension_wins"] = {"sentence_cos": 0, "token_cos": 0, "entropy": 0, "pos_match": 0}
        c["total_wins"] = 0

    for i in range(n):
        for j in range(i + 1, n):
            cand_i = valid_cands[i]
            cand_j = valid_cands[j]

            if cand_i["cos_sent"] > cand_j["cos_sent"] + 1e-6:
                cand_i["dimension_wins"]["sentence_cos"] += 1
                cand_i["total_wins"] += 1
            elif cand_j["cos_sent"] > cand_i["cos_sent"] + 1e-6:
                cand_j["dimension_wins"]["sentence_cos"] += 1
                cand_j["total_wins"] += 1

            if cand_i["cos_tok"] > cand_j["cos_tok"] + 1e-6:
                cand_i["dimension_wins"]["token_cos"] += 1
                cand_i["total_wins"] += 1
            elif cand_j["cos_tok"] > cand_i["cos_tok"] + 1e-6:
                cand_j["dimension_wins"]["token_cos"] += 1
                cand_j["total_wins"] += 1

            if cand_i["entropy"] < cand_j["entropy"] - 1e-6:
                cand_i["dimension_wins"]["entropy"] += 1
                cand_i["total_wins"] += 1
            elif cand_j["entropy"] < cand_i["entropy"] - 1e-6:
                cand_j["dimension_wins"]["entropy"] += 1
                cand_j["total_wins"] += 1

            pos_i = 1.0 if cand_i["pos_ok"] else 0.0
            pos_j = 1.0 if cand_j["pos_ok"] else 0.0
            if pos_i > pos_j + 1e-6:
                cand_i["dimension_wins"]["pos_match"] += 1
                cand_i["total_wins"] += 1
            elif pos_j > pos_i + 1e-6:
                cand_j["dimension_wins"]["pos_match"] += 1
                cand_j["total_wins"] += 1

    best_cand = None
    max_wins = -1

    for c in valid_cands:
        c["copeland_score"] = float(c["total_wins"])
        c["comparison_details"] = "pairwise_comparison"
        if c["total_wins"] > max_wins:
            max_wins = c["total_wins"]
            best_cand = c
        elif c["total_wins"] == max_wins and best_cand is not None:
            if c.get("cos_sent", 0.0) > best_cand.get("cos_sent", 0.0):
                best_cand = c

    return best_cand, "copeland"

# ================= Candidate extraction =================
def ensure_top10_with_stats(lm: LocalLM, tokens: List[str], idx: int, cfg: Config) -> Tuple[List[Dict[str, Any]], str, float, Optional[int]]:
    prefix_text = build_prefix_text(tokens, idx)
    prefix_ids = lm.encode_ids(prefix_text) if prefix_text else []
    next_logp = lm.next_token_logprobs(prefix_ids)
    orig_tid = get_original_rep_id(lm, prefix_text, tokens[idx])
    logP_orig = float(next_logp[orig_tid].item()) if orig_tid is not None else float("-inf")
    wr = _word_re(cfg)
    ln2 = math.log(2.0)
    def build_rows(word_to_tid: Dict[str, int]) -> List[Dict[str, Any]]:
        rows = []
        for w, tid in word_to_tid.items():
            if w.lower() == tokens[idx].lower():
                continue
            if cfg.only_alpha_tokens and not wr.fullmatch(w):
                continue
            if should_skip_token(cfg, w):
                continue
            logP = float(next_logp[tid].item())
            P = math.exp(logP) if logP > -745 else 0.0
            surprisal_bits = (-logP / ln2) if P > 0 else float("inf")
            rows.append({"word": w, "tid": tid, "P_true": P, "logP_true": logP, "surprisal_bits": surprisal_bits})
        rows.sort(key=lambda d: d["P_true"], reverse=True)
        return rows[:cfg.top_k]

    for topM in cfg.topM_schedule:
        word_to_tid = build_word_candidates_from_topM(lm, next_logp, topM, cfg)
        if not word_to_tid:
            continue
        rows = build_rows(word_to_tid)
        if len(rows) >= cfg.top_k:
            return rows, f"ok(topM={topM})", logP_orig, orig_tid

    if orig_tid is None:
        return [], "fail(no_orig_rep)", logP_orig, orig_tid

    nn_ids = lm.nearest_by_cosine(orig_tid, cfg.nn_fallback_k)
    word_to_tid = {}
    for tid in nn_ids:
        dec = normalize_decoded_token(lm.decode_id(int(tid)))
        if not dec or not wr.fullmatch(dec):
            continue
        if dec.lower() == tokens[idx].lower() or should_skip_token(cfg, dec):
            continue
        if dec not in word_to_tid:
            word_to_tid[dec] = int(tid)
        if len(word_to_tid) >= cfg.max_unique_words:
            break

    rows = build_rows(word_to_tid)
    if len(rows) >= cfg.top_k:
        return rows, "ok(nn_fallback)", logP_orig, orig_tid
    return rows, "partial(nn_fallback)", logP_orig, orig_tid

# ================= Inference =================
def apply_replacements_mcq(
    lm: LocalLM,
    entropy_model: TokenEntropy,
    rec: Dict[str, Any],
    cfg: Config,
    sentence_encoder: Optional[SentenceEncoder] = None,
    awl_words: Optional[set] = None,
    domain_words: Optional[set] = None
) -> Tuple[str, List[Dict[str, Any]]]:
    question = rec.get("input", "")
    if not isinstance(question, str) or not question.strip():
        return "", [{"skip": "empty_input"}]
    question = question.strip()
    tokens = word_tokenize_offline(question)
    pos_tags = pos_tag_tokens(tokens, tagset=cfg.pos_tagset)
    wr = _word_re(cfg)
    max_repl = max(1, int(len(tokens) * cfg.max_replace_ratio))
    repl_count = 0
    use_sbert = (sentence_encoder is not None and sentence_encoder.available)
    if use_sbert:
        sent_vec_orig = sentence_encoder.encode_sentence(detok(tokens))
    else:
        sent_vec_orig = lm.sentence_vec_from_text(detok(tokens))

    new_tokens = tokens[:]
    logs: List[Dict[str, Any]] = []

    for i, (tok, pos_orig) in enumerate(pos_tags):
        if repl_count >= max_repl:
            logs.append({"idx": i, "token": tok, "action": "KEEP", "reason": "reach_max_replace"})
            continue
        if cfg.only_alpha_tokens and not wr.fullmatch(tok):
            logs.append({"idx": i, "token": tok, "action": "KEEP", "reason": "non_alpha"})
            continue
        if should_skip_token(cfg, tok):
            logs.append({"idx": i, "token": tok, "action": "KEEP", "reason": "skip_rule"})
            continue

        if cfg.protect_professional_tokens:
            protected, prof_info = is_professional_token(tok, entropy_model, cfg, awl_words=awl_words, domain_words=domain_words)
            if protected:
                logs.append({
                    "idx": i,
                    "token": tok,
                    "action": "KEEP",
                    "reason": "protected_professional_token",
                    **prof_info,
                })
                continue

        cands, reason, logP_orig, orig_tid = ensure_top10_with_stats(lm, new_tokens, i, cfg)
        if not cands or orig_tid is None:
            logs.append({"idx": i, "token": tok, "action": "KEEP", "reason": f"no_cands:{reason}"})
            continue

        valid_cands = []
        for c in cands:
            cand_word = c["word"]
            H_tok_cand = entropy_model.entropy_bits(cand_word)
            entropy_val = H_tok_cand
            lm_logp_gain = c["logP_true"] - logP_orig

            tmp_tokens = new_tokens[:]
            tmp_tokens[i] = cand_word
            try:
                tmp_pos = pos_tag_tokens(tmp_tokens, tagset=cfg.pos_tagset)
                pos_cand_ctx = tmp_pos[i][1] if i < len(tmp_pos) else "X"
            except Exception:
                pos_cand_ctx = "X"
            pos_ok = pos_compatible(pos_orig, pos_cand_ctx)

            new_question = detok(tmp_tokens)
            if use_sbert:
                try:
                    svec_new = sentence_encoder.encode_sentence(new_question)
                except RuntimeError:
                    svec_new = lm.sentence_vec_from_text(new_question)
            else:
                svec_new = lm.sentence_vec_from_text(new_question)

            cos_sent = float(torch.dot(sent_vec_orig, svec_new).item())
            cos_tok = lm.contextual_word_cosine(new_tokens, tmp_tokens, i, layer=-1)

            valid_cands.append({
                "cand": cand_word,
                "new_question": new_question,
                "pos_cand_ctx": pos_cand_ctx,
                "pos_ok": pos_ok,
                "cos_sent": cos_sent,
                "cos_tok": cos_tok,
                "entropy": entropy_val,
                "lm_logp_gain": lm_logp_gain,
                "reason": reason,
            })

        if not valid_cands:
            logs.append({"idx": i, "token": tok, "action": "KEEP", "reason": "no_candidate_generated"})
            continue

        best, scheme = copeland_ranking_select_4dim(valid_cands)

        decision_info = {}
        if best:
            accept = True
            decision_info = {
                "copeland_score": best.get("copeland_score", 0.0),
                "total_wins": best.get("total_wins", 0),
                "dimension_wins": best.get("dimension_wins", {}),
                "comparison_details": best.get("comparison_details", "pairwise_comparison"),
            }
        else:
            accept = False
            decision_info = {"reason": "copeland_no_winner"}

        if accept and best:
            old = new_tokens[i]
            new_tokens[i] = best["cand"]
            repl_count += 1
            logs.append({
                "idx": i,
                "token": old,
                "action": "REPLACE",
                "new": best["cand"],
                "new_pos_ctx": best["pos_cand_ctx"],
                "cos_sent": best["cos_sent"],
                "cos_tok": best["cos_tok"],
                "entropy": best["entropy"],
                "lm_logp_gain": best["lm_logp_gain"],
                "scheme": scheme,
                **decision_info,
            })
        else:
            logs.append({
                "idx": i,
                "token": tok,
                "action": "KEEP",
                "best_cand": best["cand"] if best else None,
                "scheme": scheme,
                **decision_info,
                "reason": "decision_reject",
            })

    return detok(new_tokens), logs

# ================= CLI =================
def parse_args():
    parser = argparse.ArgumentParser(description="Build substituted inputs for alpaca_text_test.json with Copeland ranking.")
    parser.add_argument("--model_dir", type=str, default=None, help="Local model directory. If missing, download from Hugging Face.")
    parser.add_argument("--hf_model_name", type=str, default="Qwen/Qwen3-4B-Instruct-2507", help="Hugging Face causal LM repo id")
    parser.add_argument("--hf_cache_dir", type=str, default=None, help="Hugging Face cache directory. Default: ./hf_models")
    parser.add_argument("--hf_use_mirror", action="store_true", help="Use https://hf-mirror.com as Hugging Face endpoint")
    parser.add_argument("--sbert_model_name", type=str, default="sentence-transformers/all-MiniLM-L6-v2", help="Hugging Face SBERT repo id")
    parser.add_argument("--out_dir", type=str, default=None, help="Output directory. Default: current script directory")
    parser.add_argument("--max_replace_ratio", type=float, default=0.20, help="Max replacement ratio")
    parser.add_argument("--academic_word_list_path", type=str, default=None, help="AWL txt path")
    parser.add_argument("--domain_lexicon_path", type=str, default=None, help="Domain lexicon txt path")
    parser.add_argument("--subset_size", type=int, default=0, help="How many samples per dataset to process; <=0 means all")
    return parser.parse_args()

# ================= Main =================
def main():
    args = parse_args()
    cfg = Config()
    cfg.max_replace_ratio = float(args.max_replace_ratio)
    cfg.hf_model_name = args.hf_model_name
    cfg.hf_cache_dir = norm_path(args.hf_cache_dir) if args.hf_cache_dir else os.path.join(os.path.dirname(os.path.abspath(__file__)), "hf_models")
    cfg.hf_use_mirror = bool(args.hf_use_mirror)
    cfg.sbert_model_name = args.sbert_model_name
    if cfg.sbert_cache_dir is None:
        cfg.sbert_cache_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "hf_models", "sbert")
    if args.academic_word_list_path:
        cfg.academic_word_list_path = norm_path(args.academic_word_list_path)
    if args.domain_lexicon_path:
        cfg.domain_lexicon_path = norm_path(args.domain_lexicon_path)
    base_dir = os.path.dirname(os.path.abspath(__file__))
    if cfg.academic_word_list_path is None:
        cfg.academic_word_list_path = os.path.join(base_dir, "academic_word_list.txt")
    if cfg.domain_lexicon_path is None:
        cfg.domain_lexicon_path = os.path.join(base_dir, "dataset_domain_lexicon_focused_top200.txt")

    dataset_names = ["alpaca_text_test.json"]
    dataset_paths = [os.path.join(base_dir, name) for name in dataset_names]

    model_dir = norm_path(args.model_dir) if args.model_dir else os.path.join(base_dir, "model")
    out_dir = norm_path(args.out_dir) if args.out_dir else base_dir

    for dataset_path in dataset_paths:
        ensure_file(dataset_path, "Dataset")
    if args.model_dir:
        ensure_dir(model_dir, "Model directory")
    os.makedirs(out_dir, exist_ok=True)

    print(f"[INFO] base_dir = {base_dir}")
    print(f"[INFO] model_dir = {model_dir}")
    print(f"[INFO] out_dir = {out_dir}")
    print(f"[INFO] max_replace_ratio = {cfg.max_replace_ratio:.2f}")
    print(f"[INFO] datasets = {dataset_names}")

    print(f"[INFO] Copeland Ranking ONLY (NO THRESHOLDS, NO WEIGHTS)")
    print(f"[INFO] 4 Dimensions: sentence_cos up, token_cos up, entropy low, pos_match up")

    awl_words = load_word_list(cfg.academic_word_list_path, casefold=cfg.awl_casefold)
    domain_words = load_word_list(cfg.domain_lexicon_path, casefold=cfg.awl_casefold)
    print(f"[INFO] AWL loaded: {len(awl_words)}")
    print(f"[INFO] Domain lexicon loaded: {len(domain_words)}")
    print(
        f"[INFO] Professional protection: {cfg.protect_professional_tokens}, "
        f"fusion={cfg.professional_fusion_mode}, "
        f"entropy_bits>={cfg.professional_entropy_bits_threshold}, "
        f"min_count>={cfg.professional_min_count}"
    )

    lm = LocalLM(
        model_dir=model_dir if os.path.isdir(model_dir) else None,
        model_name=cfg.hf_model_name,
        cache_dir=cfg.hf_cache_dir,
        use_mirror=cfg.hf_use_mirror,
    )
    print(f"[INFO] Model: {model_dir}")

    sentence_encoder = None
    if cfg.use_sbert:
        device = cfg.sbert_device if torch.cuda.is_available() else "cpu"
        local_sbert = cfg.sbert_cache_dir if (cfg.sbert_cache_dir and os.path.isdir(cfg.sbert_cache_dir)) else None
        sentence_encoder = SentenceEncoder(
            cfg.sbert_model_name,
            device,
            cache_dir=cfg.sbert_cache_dir,
            use_mirror=cfg.sbert_use_mirror,
            local_path=local_sbert,
        )
        if sentence_encoder.available:
            print(f"[INFO] SBERT encoder ready on {device}")
        else:
            print(f"[INFO] SBERT not available, will use LM sentence vectors")
            sentence_encoder = None

    grand_total_copeland = 0
    grand_total_single_candidate = 0

    for dataset_path in dataset_paths:
        fname = os.path.basename(dataset_path)
        clean_name = fname[4:] if fname.startswith("pre_") else fname

        out_dataset_path = os.path.join(out_dir, f"pre_{clean_name}")
        out_logs_path = os.path.join(out_dir, f"pre_log_{clean_name}")

        print("\n" + "#" * 80)
        print(f"[PROCESS DATASET] {clean_name}")
        print(f"[INFO] output_dataset = {out_dataset_path}")
        print(f"[INFO] output_logs = {out_logs_path}")

        # ================= 修改处：将熵模型构建移入循环，仅使用当前数据集构建 =================
        entropy_model = build_unigram_entropy_from_files([dataset_path], cfg)
        print(f"[INFO] Built unigram entropy model for {clean_name}: total_tokens={entropy_model.total}, V={entropy_model.V}")
        # ==============================================================================

        ds_writer = StreamingJSONArray(out_dataset_path)
        log_writer = StreamingJSONArray(out_logs_path)

        total_copeland = 0
        total_single_candidate = 0
        processed_count = 0

        for idx, rec in enumerate(iter_json_records(dataset_path)):
            if args.subset_size > 0 and idx >= args.subset_size:
                break

            new_q, logs = apply_replacements_mcq(
                lm, entropy_model, rec, cfg, sentence_encoder, awl_words=awl_words, domain_words=domain_words
            )
            out_rec = dict(rec)
            out_rec["substituted_input"] = new_q
            ds_writer.append(out_rec)

            log_entry = {
                "idx": idx,
                "original_input": rec.get("input", ""),
                "substituted_input": new_q,
                "replace_count": sum(1 for x in logs if x.get("action") == "REPLACE"),
                "token_logs": logs,
            }
            log_writer.append(log_entry)

            for log in logs:
                if log.get("action") == "REPLACE":
                    total_copeland += 1
                    grand_total_copeland += 1
                    if log.get("comparison_details") == "single_candidate_auto_accept":
                        total_single_candidate += 1
                        grand_total_single_candidate += 1

            if (idx + 1) % 100 == 0 or idx == 0:
                print(f"[PROGRESS] {clean_name} - Processed {idx+1} samples. Current replacements: {total_copeland}")
                ds_writer.f.flush()
                log_writer.f.flush()

            processed_count = idx + 1

        ds_writer.close()
        log_writer.close()

        print("\n" + "=" * 80)
        print(f"[SUMMARY] {clean_name}")
        print(f"  Total Samples Processed: {processed_count}")
        print(f"  Total Copeland Replacements: {total_copeland}")
        print(f"  Total Single Candidate (Auto Accept): {total_single_candidate}")
        print(f"  SBERT Used: {sentence_encoder is not None and sentence_encoder.available}")
        print("[DONE] Wrote:")
        print(" -", out_dataset_path)
        print(" -", out_logs_path)

        del ds_writer, log_writer, rec, logs, new_q, out_rec
        gc.collect()

    print("\n" + "=" * 80)
    print("[ALL DATASETS DONE]")
    print(f"  Grand Total Copeland Replacements: {grand_total_copeland}")
    print(f"  Grand Total Single Candidate (Auto Accept): {grand_total_single_candidate}")

if __name__ == "__main__":
    main()