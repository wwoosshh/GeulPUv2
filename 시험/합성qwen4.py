#!/usr/bin/env python3
"""0.26.0 26-1 — 작은 합성 Qwen4(GGUF 구조 qwen4exp) 파일: 무작위 가중치(F32)로 llama.cpp 와 수학 참조 · 계약의 CPU 참조를 GPU 없이 맞춰
본다(문서/0.26.0.md). 값은 말이 되지 않는다 — 식을 읽은 방식(텐서의 배치 · 합친 행렬 · 흐름 · 층의 차례 · QSA 의 고르기 · n-gram 해시와
합성곱 · MoE)이 같은지만 본다.

  python -I -X utf8 시험/합성qwen4.py <출력.gguf> [--seed 7]

모양(실제 Qwen4-35B-A3B 의 구성을 줄인 것 — llama.cpp b13146 의 src/models/qwen4exp.cpp 가 받는 조건 안에서):
  너비 64 · 흐름 4(랭크 16) · 층 8(전체 어텐션 3 · 7 — 나머지 GDN) · 질의 헤드 4 · KV 헤드 2 · 헤드 32(RoPE 앞 16 차원) · 인덱서 헤드 4 × 32 ·
  예산 16(블록 4 — 토큰 20 부터 QSA 가 고른다) · GDN k 헤드 2 · v 헤드 4 × 128 · PLE 층 1(n-gram 3 · 차수마다 헤드 2 · 헤드 16 = 너비 64,
  헤드마다 소수 크기의 작은 표) · 전문가 8 중 2(FFN 32) · 공유 전문가 FFN 32 · 어휘 300(EOS 299 — PLE 가 끊는 토큰)
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import GGUF쓰기 as W         # noqa: E402 — 짓기(키들, 텐서들, 맞춤)

구조 = "qwen4exp"
D, L, 흐름, 랭크 = 64, 8, 4, 16
H, HKV, HD, ROT = 4, 2, 32, 16
IH, IHD, 예산, 블록 = 4, 32, 16, 4
HK, HV, SD = 2, 4, 128
NGRAM, 헤드당, PHD = 3, 2, 16                       # 헤드 (3 − 1) · 2 = 4, 4 · 16 = 64 = 너비
E, K, F, FS = 8, 2, 32, 32
V = 300
EOS = V - 1
PLE층 = 1
간격 = 4
재귀 = [(l + 1) % 간격 != 0 for l in range(L)]
소수 = [101, 103, 107, 109]


def _바이트문자():
    """GPT-2 의 bytes_to_unicode — 바이트 b 마다 BPE 어휘의 글자."""
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {b: chr(c) for b, c in zip(bs, cs)}


def 키들(rng):
    p = 구조 + "."
    u32 = lambda k, v: (p + k, 4, int(v))              # noqa: E731
    f = lambda k, v: (p + k, 6, float(v))              # noqa: E731
    바 = _바이트문자()
    토큰 = [바[b] for b in range(256)] + [f"zz{i}" for i in range(V - 256)]
    한 = (1 << 63) // V // 2
    곱수 = [2 * int(rng.integers(0, 한)) + 1 for _ in range(NGRAM)]
    시작 = np.concatenate([[0], np.cumsum(소수)[:-1]]).tolist()
    return [
        ("general.architecture", 8, 구조), ("general.name", 8, "qwen4exp-synthetic"), ("general.alignment", 4, 32),
        u32("context_length", 4096), u32("embedding_length", D), u32("block_count", L), u32("feed_forward_length", F),
        u32("expert_feed_forward_length", F), u32("expert_shared_feed_forward_length", FS), u32("expert_count", E), u32("expert_used_count", K),
        u32("attention.head_count", H), u32("attention.head_count_kv", HKV), u32("attention.key_length", HD), u32("attention.value_length", HD),
        f("attention.layer_norm_rms_epsilon", 1e-6),
        (p + "attention.recurrent_layers", 9, (7, [1 if r else 0 for r in 재귀])), u32("full_attention_interval", 간격),
        u32("attention.indexer.head_count", IH), u32("attention.indexer.key_length", IHD), u32("attention.indexer.top_k", 예산),
        (p + "attention.compress_ratios", 9, (5, [0 if r else 블록 for r in 재귀])),
        u32("rope.dimension_count", ROT), (p + "rope.dimension_sections", 9, (5, [3, 3, 2, 0])), f("rope.freq_base", 10000.0),
        u32("ssm.conv_kernel", 4), u32("ssm.inner_size", HV * SD), u32("ssm.state_size", SD), u32("ssm.time_step_rank", HV),
        u32("ssm.group_count", HK),
        u32("hyper_connection.count", 흐름), u32("hyper_connection.low_rank", 랭크),
        (p + "ple.layers", 9, (5, [PLE층])), u32("ple.ngram_size", NGRAM), u32("ple.heads_per_ngram", 헤드당), u32("ple.conv_kernel", 4),
        u32("ple.eos_token_id", EOS), u32("embedding_length_per_layer_input", PHD),
        (p + "ple.layer_multipliers", 9, (10, 곱수)), (p + "ple.head_offsets", 9, (10, 시작)), (p + "ple.head_vocab_sizes", 9, (10, 소수)),
        ("tokenizer.ggml.model", 8, "gpt2"), ("tokenizer.ggml.pre", 8, "qwen4"),
        ("tokenizer.ggml.tokens", 9, (8, 토큰)), ("tokenizer.ggml.token_type", 9, (5, [1] * V)),
        ("tokenizer.ggml.merges", 9, (8, [])), ("tokenizer.ggml.eos_token_id", 4, EOS), ("tokenizer.ggml.add_bos_token", 7, 0),
    ]


def 텐서들(rng):
    t = []

    def 넣기(이름, a):
        a = np.ascontiguousarray(a, np.float32)
        t.append((이름, list(reversed(a.shape)), 0, a.tobytes()))      # ggml 의 차원 차례 [ne0, ne1, …] = 배열 모양의 뒤집음

    def 행렬(n_out, n_in, 배=1.0):
        return rng.normal(0, 배 / np.sqrt(n_in), (n_out, n_in))

    def 정규(n):
        return 1.0 + 0.1 * rng.normal(0, 1, n)

    넣기("token_embd.weight", rng.normal(0, 1, (V, D)))
    표행수 = sum(소수) + 12                                             # 변환기처럼 끝을 채운다
    넣기("per_layer_token_embd.weight", rng.normal(0, 1, (표행수, PHD)))
    for l in range(L):
        b = f"blk.{l}."
        for 접두 in ("hc_attn", "hc_ffn"):
            넣기(b + 접두 + "_norm.weight", 정규(흐름 * D))
            넣기(b + 접두 + "_down_inject.weight", 행렬(랭크 + 흐름, 흐름 * D, 2.0))
            넣기(b + 접두 + "_up.weight", 행렬(흐름 * D, 랭크, 2.0))
        if 재귀[l]:
            kd = HK * SD
            넣기(b + "attn_qkv_gate.weight", 행렬(2 * kd + 2 * HV * SD, D))      # [q | k | v | z]
            넣기(b + "ssm_conv1d.weight", rng.normal(0, 0.5, (2 * kd + HV * SD, 4)))   # ggml {4, 채널} — 칸 0 이 가장 오래된 토큰
            넣기(b + "ssm_dt.bias", rng.normal(0, 0.5, HV))
            넣기(b + "ssm_a", -np.exp(rng.normal(0, 0.5, HV)))
            넣기(b + "ssm_beta_alpha.weight", 행렬(2 * HV, D))                  # [β | α]
            넣기(b + "ssm_norm.weight", 정규(SD))
            넣기(b + "ssm_out.weight", 행렬(D, HV * SD))
        else:
            넣기(b + "attn_q.weight", 행렬(2 * H * HD, D, 2.0))                  # 헤드마다 [q | 게이트]
            넣기(b + "attn_k.weight", 행렬(HKV * HD, D, 2.0))
            넣기(b + "attn_v.weight", 행렬(HKV * HD, D))
            넣기(b + "attn_output.weight", 행렬(D, H * HD))
            넣기(b + "attn_q_norm.weight", 정규(HD))
            넣기(b + "attn_k_norm.weight", 정규(HD))
            넣기(b + "indexer.q_proj.weight", 행렬(IH * IHD, D, 2.0))
            넣기(b + "indexer.k_proj.weight", 행렬(IHD, D, 2.0))
            넣기(b + "indexer.q_norm.weight", 정규(IHD))
            넣기(b + "indexer.k_norm.weight", 정규(IHD))
        if l == PLE층:
            넣기(b + "ple_key.weight", 행렬(흐름 * D, D, 2.0))
            넣기(b + "ple_value.weight", 행렬(D, D))
            넣기(b + "ple_norm_key.weight", 정규(흐름 * D))
            넣기(b + "ple_norm_query.weight", 정규(흐름 * D))
            넣기(b + "ple_norm_conv.weight", 정규(흐름 * D))
            넣기(b + "ple_conv1d.weight", rng.normal(0, 0.5, (흐름 * D, 4)))       # ggml {4, 채널}
        넣기(b + "ffn_gate_inp.weight", 행렬(E, D, 2.0))
        넣기(b + "ffn_gate_exps.weight", rng.normal(0, 1 / np.sqrt(D), (E, F, D)))
        넣기(b + "ffn_up_exps.weight", rng.normal(0, 1 / np.sqrt(D), (E, F, D)))
        넣기(b + "ffn_down_exps.weight", rng.normal(0, 1 / np.sqrt(F), (E, D, F)))
        넣기(b + "ffn_gate_inp_shexp.weight", rng.normal(0, 1 / np.sqrt(D), D))
        넣기(b + "ffn_gate_shexp.weight", 행렬(FS, D))
        넣기(b + "ffn_up_shexp.weight", 행렬(FS, D))
        넣기(b + "ffn_down_shexp.weight", 행렬(D, FS))
    넣기("output_hc_norm.weight", 정규(흐름 * D))
    넣기("output_hc_down.weight", 행렬(랭크, 흐름 * D, 2.0))
    넣기("output_hc_up.weight", 행렬(흐름 * D, 랭크, 2.0))
    넣기("output.weight", 행렬(V, D, 3.0))
    return t


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    출력 = sys.argv[1]
    씨앗 = int(sys.argv[sys.argv.index("--seed") + 1]) if "--seed" in sys.argv else 7
    rng = np.random.default_rng(씨앗)
    b = W.짓기(키들(rng), 텐서들(rng), 32)
    with open(출력, "wb") as f:
        f.write(b)
    print(f"{출력}: {len(b):,} 바이트 — 구조 {구조}, 층 {L}(전체 어텐션 {[l for l in range(L) if not 재귀[l]]}), 너비 {D}, 흐름 {흐름}, "
          f"PLE 층 {PLE층}, 전문가 {E} 중 {K}, 씨앗 {씨앗}")


if __name__ == "__main__":
    main()
