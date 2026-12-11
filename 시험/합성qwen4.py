#!/usr/bin/env python3
"""0.26.0 26-1 — 작은 합성 Qwen4(GGUF 구조 qwen4exp) 파일: 무작위 가중치(F32)로 llama.cpp 와 수학 참조 · 계약의 CPU 참조를 GPU 없이 맞춰
본다(문서/0.26.0.md). 값은 말이 되지 않는다 — 식을 읽은 방식(텐서의 배치 · 합친 행렬 · 흐름 · 층의 차례 · QSA 의 고르기 · n-gram 해시와
합성곱 · MoE)이 같은지만 본다.

  python -I -X utf8 시험/합성qwen4.py <출력.gguf> [--seed 7] [--엔진 [--예산 N]]

모양(실제 Qwen4-35B-A3B 의 구성을 줄인 것 — llama.cpp b13146 의 src/models/qwen4exp.cpp 가 받는 조건 안에서):
  너비 64 · 흐름 4(랭크 16) · 층 8(전체 어텐션 3 · 7 — 나머지 GDN) · 질의 헤드 4 · KV 헤드 2 · 헤드 32(RoPE 앞 16 차원) · 인덱서 헤드 4 × 32 ·
  예산 16(블록 4 — 토큰 20 부터 QSA 가 고른다) · GDN k 헤드 2 · v 헤드 4 × 128 · PLE 층 1(n-gram 3 · 차수마다 헤드 2 · 헤드 16 = 너비 64,
  헤드마다 소수 크기의 작은 표) · 전문가 8 중 2(FFN 32) · 공유 전문가 FFN 32 · 어휘 300(EOS 299 — PLE 가 끊는 토큰)
--엔진(0.26.0 26-4 — 엔진이 받는 모양): 너비 256 · 흐름 4(랭크 256) · 층 4(전체 어텐션 3) · 질의 헤드 2 · KV 헤드 1 · 헤드 256(RoPE 앞 64 차원 ·
  θ 10⁷ · 구간 [11, 11, 10, 0]) · 인덱서 헤드 4 × 128 · 예산 2,048(2,051 토큰까지 고르기가 없다) · GDN k 헤드 2 · v 헤드 4 × 128 · PLE 층 1
  (n-gram 3 · 차수마다 헤드 1 · 헤드 128 = 너비 256, 표는 Q5_0) · 전문가 8 중 2(FFN 256) · 공유 전문가 FFN 256 · 사전 처리 qwen35(시험 엔진은
  토큰 번호를 받는다). --예산 N(0.26.0 26-4b): QSA 의 예산을 N 으로(작으면 짧은 글에서도 고른다 — 행 N + 3 부터)
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import GGUF쓰기 as W         # noqa: E402 — 짓기(키들, 텐서들, 맞춤)

구조 = "qwen4exp"
엔진꼴 = "--엔진" in sys.argv
D, L, 흐름, 랭크 = 64, 8, 4, 16
H, HKV, HD, ROT = 4, 2, 32, 16
IH, IHD, 예산, 블록 = 4, 32, 16, 4
HK, HV, SD = 2, 4, 128
NGRAM, 헤드당, PHD = 3, 2, 16                       # 헤드 (3 − 1) · 2 = 4, 4 · 16 = 64 = 너비
E, K, F, FS = 8, 2, 32, 32
구간, 밑 = [3, 3, 2, 0], 10000.0
V = 300
if 엔진꼴:                                           # 0.26.0 26-4 — 엔진이 받는 모양(설정읽기35 · 설정읽기qwen4 의 조건)
    D, L, 흐름, 랭크 = 256, 4, 4, 256
    H, HKV, HD, ROT = 2, 1, 256, 64
    IH, IHD, 예산, 블록 = 4, 128, 2048, 4
    NGRAM, 헤드당, PHD = 3, 1, 128                    # 헤드 (3 − 1) · 1 = 2, 2 · 128 = 256 = 너비
    E, K, F, FS = 8, 2, 256, 256
    구간, 밑 = [11, 11, 10, 0], 10000000.0
    V = 2048                                          # 엔진의 0 치우침 칸(max(어휘, 2 · 확장폭))이 가장 넓은 행렬(1,024 열)을 덮게
    if "--예산" in sys.argv:                           # 0.26.0 26-4b — QSA 가 짧은 글에서도 고르게
        예산 = int(sys.argv[sys.argv.index("--예산") + 1])
EOS = V - 1
PLE층 = 1
간격 = 4
재귀 = [(l + 1) % 간격 != 0 for l in range(L)]
소수 = [101, 103, 107, 109][:(NGRAM - 1) * 헤드당]       # n-gram 헤드마다의 표 크기(소수)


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
        u32("rope.dimension_count", ROT), (p + "rope.dimension_sections", 9, (5, 구간)), f("rope.freq_base", 밑),
        u32("ssm.conv_kernel", 4), u32("ssm.inner_size", HV * SD), u32("ssm.state_size", SD), u32("ssm.time_step_rank", HV),
        u32("ssm.group_count", HK),
        u32("hyper_connection.count", 흐름), u32("hyper_connection.low_rank", 랭크),
        (p + "ple.layers", 9, (5, [PLE층])), u32("ple.ngram_size", NGRAM), u32("ple.heads_per_ngram", 헤드당), u32("ple.conv_kernel", 4),
        u32("ple.eos_token_id", EOS), u32("embedding_length_per_layer_input", PHD),
        (p + "ple.layer_multipliers", 9, (10, 곱수)), (p + "ple.head_offsets", 9, (10, 시작)), (p + "ple.head_vocab_sizes", 9, (10, 소수)),
        ("tokenizer.ggml.model", 8, "gpt2"), ("tokenizer.ggml.pre", 8, "qwen35" if 엔진꼴 else "qwen4"),
        ("tokenizer.ggml.tokens", 9, (8, 토큰)), ("tokenizer.ggml.token_type", 9, (5, [1] * V)),
        ("tokenizer.ggml.merges", 9, (8, [])), ("tokenizer.ggml.eos_token_id", 4, EOS), ("tokenizer.ggml.add_bos_token", 7, 0),
    ]


def Q5_0(a):
    """[행][칸](칸은 32 의 배수) → Q5_0 블록 바이트(d f16 · 높은 비트 4 · 니블 16 — 칸 j < 16 은 니블의 아래, j ≥ 16 은 위)."""
    a = np.asarray(a, np.float64).reshape(-1, 32)
    amax = np.abs(a).max(1)
    d = np.where(amax > 0, amax / 15.0, 1.0).astype(np.float16)
    q = np.clip(np.rint(a / d.astype(np.float64)[:, None]) + 16, 0, 31).astype(np.int64)
    qh = (((q >> 4) & 1) << np.arange(32)).sum(1).astype("<u4")
    qs = ((q[:, :16] & 15) | ((q[:, 16:] & 15) << 4)).astype(np.uint8)
    b = np.zeros((a.shape[0], 22), np.uint8)
    b[:, 0:2] = d.view(np.uint8).reshape(-1, 2)
    b[:, 2:6] = qh.view(np.uint8).reshape(-1, 4)
    b[:, 6:] = qs
    return b.tobytes()


def Q4_K(a):
    """[행][칸](칸은 256 의 배수) → Q4_K 블록 바이트(ggml 의 배치 — d · dmin f16, 척도 · 최소 6 비트 12 바이트, 니블 128). 값 ≈ d · sc · q − dmin · m."""
    a = np.asarray(a, np.float64).reshape(-1, 8, 32)
    mn = np.minimum(a.min(2), 0.0)
    mx = a.max(2)
    척 = np.maximum((mx - mn) / 15.0, 1e-12)
    d = (척.max(1) / 63.0).astype(np.float16).astype(np.float64)
    dm = np.maximum((-mn).max(1) / 63.0, 1e-12).astype(np.float16).astype(np.float64)
    d = np.where(d > 0, d, 1e-4)
    dm = np.where(dm > 0, dm, 1e-4)
    sc = np.clip(np.rint(척 / d[:, None]), 1, 63).astype(np.int64)
    m = np.clip(np.rint(-mn / dm[:, None]), 0, 63).astype(np.int64)
    q = np.clip(np.rint((a + (dm[:, None] * m)[:, :, None]) / (d[:, None] * sc)[:, :, None]), 0, 15).astype(np.int64)
    n = a.shape[0]
    b = np.zeros((n, 144), np.uint8)
    b[:, 0:2] = d.astype(np.float16).view(np.uint8).reshape(-1, 2)
    b[:, 2:4] = dm.astype(np.float16).view(np.uint8).reshape(-1, 2)
    척바 = np.zeros((n, 12), np.int64)
    for j in range(8):
        if j < 4:
            척바[:, j] |= sc[:, j]
            척바[:, j + 4] |= m[:, j]
        else:
            척바[:, j + 4] |= (sc[:, j] & 15) | ((m[:, j] & 15) << 4)
            척바[:, j - 4] |= (sc[:, j] >> 4) << 6
            척바[:, j] |= (m[:, j] >> 4) << 6
    b[:, 4:16] = 척바.astype(np.uint8)
    qq = q.reshape(n, 256)
    for c in range(4):
        b[:, 16 + 32 * c:16 + 32 * c + 32] = (qq[:, 64 * c:64 * c + 32] | (qq[:, 64 * c + 32:64 * c + 64] << 4)).astype(np.uint8)
    return b.tobytes()


def Q6_K(a):
    """[행][칸](칸은 256 의 배수) → Q6_K 블록 바이트(ggml 의 배치 — ql 128 · qh 64 · 척도 int8 16 · d f16). 값 = d · sc · (q − 32)."""
    a = np.asarray(a, np.float64).reshape(-1, 16, 16)
    amax = np.abs(a).max(2)
    척 = np.maximum(amax / 31.0, 1e-12)
    d = np.maximum(척.max(1) / 127.0, 1e-12).astype(np.float16).astype(np.float64)
    d = np.where(d > 0, d, 1e-4)
    sc = np.clip(np.rint(척 / d[:, None]), 1, 127).astype(np.int64)
    q = (np.clip(np.rint(a / (d[:, None] * sc)[:, :, None]), -32, 31) + 32).astype(np.int64).reshape(-1, 256)
    n = q.shape[0]
    b = np.zeros((n, 210), np.uint8)
    for h in range(2):
        L0 = q[:, 128 * h:128 * h + 128]
        ql = b[:, 64 * h:64 * h + 64]
        ql[:, 0:32] = ((L0[:, 0:32] & 15) | ((L0[:, 64:96] & 15) << 4)).astype(np.uint8)
        ql[:, 32:64] = ((L0[:, 32:64] & 15) | ((L0[:, 96:128] & 15) << 4)).astype(np.uint8)
        b[:, 128 + 32 * h:128 + 32 * h + 32] = ((L0[:, 0:32] >> 4) | ((L0[:, 32:64] >> 4) << 2) | ((L0[:, 64:96] >> 4) << 4)
                                                | ((L0[:, 96:128] >> 4) << 6)).astype(np.uint8)
    b[:, 192:208] = sc.astype(np.int8).view(np.uint8)
    b[:, 208:210] = d.astype(np.float16).view(np.uint8).reshape(-1, 2)
    return b.tobytes()


def 텐서들(rng):
    t = []

    형식표 = {}                                                         # 엔진 꼴 — 이름 꼬리 → 형식(lmstudio Q4_K_M 의 배치)
    if 엔진꼴:
        for 꼬리 in ("token_embd.weight", "hc_attn_down_inject.weight", "hc_attn_up.weight", "hc_ffn_down_inject.weight", "hc_ffn_up.weight",
                    "ssm_beta_alpha.weight", "ssm_out.weight", "attn_q.weight", "attn_k.weight", "attn_output.weight", "ple_key.weight",
                    "ple_value.weight", "ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_gate_shexp.weight", "ffn_up_shexp.weight",
                    "output_hc_down.weight", "output_hc_up.weight"):
            형식표[꼬리] = 12
        for 꼬리 in ("output.weight", "attn_qkv_gate.weight", "attn_v.weight", "ffn_down_exps.weight", "ffn_down_shexp.weight"):
            형식표[꼬리] = 14
        형식표["ple_conv1d.weight"] = 1
        형식표["indexer.q_proj.weight"] = 30
        형식표["indexer.k_proj.weight"] = 30

    def 넣기(이름, a):
        a = np.ascontiguousarray(a, np.float32)
        모양 = list(reversed(a.shape))                                   # ggml 의 차원 차례 [ne0, ne1, …] = 배열 모양의 뒤집음
        f = 형식표.get(이름.split(".", 2)[-1] if 이름.startswith("blk.") else 이름, 0)
        if f == 12:
            t.append((이름, 모양, 12, Q4_K(a)))
        elif f == 14:
            t.append((이름, 모양, 14, Q6_K(a)))
        elif f == 1:
            t.append((이름, 모양, 1, a.astype(np.float16).tobytes()))
        elif f == 30:
            t.append((이름, 모양, 30, (a.view(np.uint32) >> 16).astype(np.uint16).tobytes()))
        else:
            t.append((이름, 모양, 0, a.tobytes()))

    def 행렬(n_out, n_in, 배=1.0):
        return rng.normal(0, 배 / np.sqrt(n_in), (n_out, n_in))

    def 정규(n):
        return 1.0 + 0.1 * rng.normal(0, 1, n)

    넣기("token_embd.weight", rng.normal(0, 1, (V, D)))
    표행수 = sum(소수) + 12                                             # 변환기처럼 끝을 채운다
    if 엔진꼴:                                                         # 엔진은 Q5_0 의 표(실제 파일의 형식)만
        t.append(("per_layer_token_embd.weight", [PHD, 표행수], 6, Q5_0(rng.normal(0, 1, (표행수, PHD)))))
    else:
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
