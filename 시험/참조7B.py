#!/usr/bin/env python3
"""22a (2) — 7B 의 끝에서 끝: 글 엔진(엔진/시험_7B.gl — GeulPU 저장소)이 낸 모든 행 로짓(채팅 질문 셋 — 프롬프트 + 생성 16 토큰의 토큰열 S, 행마다)을
CPU 참조(정수 계약의 Qwen2 앞으로 — 계약/정수계약.py, 행렬곱은 행렬곱블라스)와 비트까지 견준다. 다른 칸이 0 이어야 한다.

  python -I 시험/참조7B.py <7B gguf> <글 도구의 출력폴더> <출력.json> [--자체시험만] [--빠른] [--어텐션 KV|QKV|KV8|V8] [--KV8] [--F2] [--F2B]
  (GeulPUv2: --빠른 은 빠른 계약 F1 — 선형층 자리 하나, --어텐션 은 2b단계 F1A 에뮬레이션 — 커널생성의 같은 플래그로 만든 모듈과 비교한다.
   --KV8 은 ③b-2 의 8비트 KV 캐시(계약 F1A′ — 커널생성 --빠른 --KV8 의 모듈) — --빠른 을 함께 뜻한다.
   --F2 는 빠른 어텐션 계약 F2(계약.md 2.2 — 커널생성 --빠른 --F2 의 모듈) — --빠른 · --KV8 을 함께 뜻한다.
   B2-3 — --BF16 [--계열 H|A] [--일꾼 N] 은 계약 1.4(커널생성 --빠른 --BF16 의 모듈 — 문서/BF16행렬곱.md): BF16 행렬을 행렬곱BF16빠른(입력은
   BF16로 — 행렬곱BF16 과 같은 값, 스레드 N 개)으로. 계열은 GPU 의 MMA 계열(H: Hopper · Blackwell, A: Ampere · Ada — 기본 H))

먼저 빠른 판(행렬곱블라스)이 정수계약.행렬곱(자리수=2)과 비트까지 같은지 무작위 값과 7B 층 0 의 실제 가중치 조각으로 본다(문서/22단계.md 에
미리 적은 대로). 앞으로는 층마다 가중치를 한 번 풀어 세 경우의 행을 함께 행렬곱하고, RoPE · 어텐션은 경우마다(위치 0 부터).
37단계 — 구조 qwen3(Qwen3)도: 열쇠 앞머리는 general.architecture 에서, 치우침 텐서가 없으면 0(계약 4.5), RoPE 앞에 머리마다 q · k 정규화
(계약 4.6 — attn_q_norm · attn_k_norm), output.weight 가 없으면 낱말표(묶인 출력), 머리 크기는 key_length(없으면 너비 / 머리 수).
qwen3moe는 qwen3의 어텐션과 공유 전문가가 없는 상위 k 라우팅을 쓴다. CPU 참조 전용이다.
39단계 — 구조 llama(Llama 3.x · Mistral): q · k 무게의 줄을 머리마다 되돌리고(GGUF 변환기의 permute 를 거꾸로 — 계약 4.7), RoPE 표에
늘이기 인자(rope_freqs — 있으면), eps 는 파일의 값.
"""
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, ".."))
for _d in ("시험", "계약"):
    sys.path.insert(0, os.path.join(ROOT, _d))
import gguf읽기 as GR       # noqa: E402
import 정수계약 as C        # noqa: E402

f32 = np.float32
선형자리수 = 2          # GeulPUv2 빠른 계약 F1(--빠른): 선형층의 활성값 자리 하나 — 어텐션은 자리 둘 그대로
BF16길 = False         # B2-3 — 계약 1.4(--BF16): BF16 행렬은 행렬곱BF16빠른
BF16계열 = "H"
BF16일꾼 = 8


def q8(g, name):
    """GGUF Q8_0 · Q4_0 텐서 → (q [N][K] int8 — Q4_0 은 니블 − 8, d [N][K/32] 짧은실수) — GGUF 의 값 그대로(23단계에 Q4_0)."""
    t, dims, raw = g.원(name)
    K, N = dims
    assert t in (GR.Q8_0, GR.Q4_0, GR.Q5_0, GR.IQ4_NL, GR.MXFP4), name
    return q8바이트(t, raw, N, K)


def q8바이트(t, raw, N, K):
    """q8 의 바이트 판(0.24.0 24-2 — 3 차원 텐서의 한 조각 · 헤드마다의 행렬): 형식 t 의 블록 바이트(행 N · 깊이 K) → (q, d)."""
    if t == GR.Q4_0:
        bl = np.asarray(raw).reshape(N, K // 32, 18)
        d = np.ascontiguousarray(bl[:, :, :2]).view(np.float16).reshape(N, K // 32).astype(f32)
        qs = bl[:, :, 2:]
        q = (np.concatenate([qs & 15, qs >> 4], 2).astype(np.int16) - 8).astype(np.int8).reshape(N, K)
        return q, d
    if t == GR.MXFP4:
        return C.풀기MXFP4(raw, N, K)
    if t == GR.IQ4_NL:
        return C.풀기IQ4_NL(raw, N, K)
    if t == GR.Q5_0:                                                # 0.24.0 24-2 — 계약 1 절: Q8_0 식(q ∈ [−16, 15])
        return C.풀기Q5_0(raw, N, K)
    assert t == GR.Q8_0, t
    bl = np.asarray(raw).reshape(N, K // 32, 34)
    d = np.ascontiguousarray(bl[:, :, :2]).view(np.float16).reshape(N, K // 32).astype(f32)
    q = np.ascontiguousarray(bl[:, :, 2:]).view(np.int8).reshape(N, K)
    return q, d


def 가중(g, name):
    """26단계 — 텐서마다 형식: (형식, q [N][K], a, b). Q8_0 · Q4_0 · Q5_0 · IQ4_NL · MXFP4는 (형식, q, d, None) — 계약 1절 4 (y ← 곱해더하기(u, d, y)),
    k-양자화(Q2_K · Q3_K · Q4_K · Q5_K · Q6_K)와 IQ3_S · IQ3_XXS · IQ2_S · IQ2_XS · IQ2_XXS · IQ1_S · IQ1_M은 정수계약.풀기K. 0.12.0 12-3b — F16 · BF16 · F32 는 ("W16", n [N][K′], E [N][K′/32], None)(계약 1.3 —
    16비트 블록 가중치)."""
    t, dims, raw = g.원(name)
    if t in (GR.Q8_0, GR.Q4_0, GR.Q5_0, GR.IQ4_NL, GR.MXFP4):
        q, d = q8(g, name)
        return ("Q4_0" if t == GR.Q4_0 else "Q8_0"), q, d, None            # Q5_0 은 Q8_0 의 식(0.24.0 24-2)
    if BF16길:                                                          # B2-3 — 계약 1.4: 파일의 BF16 비트 그대로 [N][K]
        assert t == GR.BF16, f"{name}: --BF16 은 행렬이 모두 BF16 인 파일만(형식 {t})"
        K, N = dims
        return "BF16", np.asarray(raw).view(np.uint16).reshape(N, K), None, None
    if t in (GR.F16, GR.BF16, GR.F32):
        n, E = C.가중치16(g.풀기(name))
        return "W16", n, E, None
    K, N = dims
    return C.풀기K(t, raw, N, K)


def 곱(h, w, bias):
    """가중치의 형식에 맞는 CPU 참조 행렬곱(행렬곱블라스 · 행렬곱K블라스 · 행렬곱16)."""
    if w[0] in ("Q8_0", "Q4_0"):
        return C.행렬곱블라스(h, w[1], w[2], bias, 자리수=선형자리수)
    if w[0] == "W16":
        return C.행렬곱16(h, w[1], w[2], bias, 자리수=선형자리수)
    if w[0] == "BF16":                                                  # B2-3 — 계약 1.4
        return C.행렬곱BF16빠른(h, w[1], bias, BF16계열, 일꾼=BF16일꾼)
    return C.행렬곱K블라스(h, w, bias, 자리수=선형자리수)


def 가중전문가(g, name, e):
    """[전문가][N][K]에서 선택한 전문가의 바이트만 풀어 가중()과 같은 형식으로 돌려준다."""
    t, dims, raw = g.원(name)
    K, N, E = dims
    if not 0 <= e < E:
        raise ValueError(f"{name}: 전문가 번호 {e}를 {E}개 중에서 고를 수 없습니다.")
    vb, bb = GR.블록[t]
    한 = N * (K // vb * bb)
    r = np.asarray(raw)[e * 한:(e + 1) * 한]
    if t in (GR.Q4_0, GR.Q8_0, GR.Q5_0, GR.IQ4_NL, GR.MXFP4):
        q, d = q8바이트(t, r, N, K)
        return ("Q4_0" if t == GR.Q4_0 else "Q8_0"), q, d, None
    if t in (GR.F16, GR.BF16, GR.F32):
        if t == GR.BF16:
            w = (r.view("<u2").astype("<u4") << 16).view("<f4")
        else:
            w = r.view("<f2" if t == GR.F16 else "<f4")
        n, E = C.가중치16(w.reshape(N, K))
        return "W16", n, E, None
    return C.풀기K(t, r, N, K)


def 선택전문가(g, p, h, 고른, w, 읽기=가중전문가):
    """계약 4.11 — 같은 전문가에 간 행을 모아 SwiGLU를 계산하고 선택 순서대로 합한다."""
    T, D = h.shape
    ys = np.zeros((고른.shape[1], T, D), f32)
    for e in np.unique(고른):
        행, 순위 = np.nonzero(고른 == e)
        he = np.ascontiguousarray(h[행])
        wg = 읽기(g, p + "ffn_gate_exps.weight", e)
        Fe = wg[1].shape[0]
        gg = 곱(he, wg, np.zeros(Fe, f32))
        uu = 곱(he, 읽기(g, p + "ffn_up_exps.weight", e), np.zeros(Fe, f32))
        ys[순위, 행] = 곱(C.swiglu(gg, uu), 읽기(g, p + "ffn_down_exps.weight", e), np.zeros(D, f32))
    return C.전문가합(w, ys)


def qwen3전문가모양(g, p, D):
    """일반 FFN의 폭과 무관한 전문가 모양을 머리만으로 검사한다."""
    m = g.meta
    E, k = m["qwen3moe.expert_count"], m["qwen3moe.expert_used_count"]
    F = m["qwen3moe.expert_feed_forward_length"]
    공유 = m.get("qwen3moe.expert_shared_feed_forward_length", 0) or p + "ffn_gate_shexp.weight" in g.tensors
    if not 0 < k <= E or F <= 0 or 공유:
        raise ValueError(f"{p}전문가 수, 선택 수, 폭 또는 공유 전문가 설정이 다릅니다.")
    for key, shape in (("gate_inp", (D, E)), ("gate_exps", (D, F, E)), ("up_exps", (D, F, E)), ("down_exps", (F, D, E))):
        name = p + "ffn_" + key + ".weight"
        if name not in g.tensors or g.tensors[name][1] != shape:
            raise ValueError(f"{name}의 모양이 {shape}와 다릅니다.")
    return E, k


def qwen3전문가(g, p, h):
    """Qwen3 MoE는 선택한 전문가의 가중합만 잔차에 더한다."""
    E, k = qwen3전문가모양(g, p, h.shape[1])
    l = 곱(h, 가중(g, p + "ffn_gate_inp.weight"), np.zeros(E, f32))
    고른 = C.상위k(l, k)
    w = C.전문가무게(C.소프트맥스전문가(l), 고른)
    return 선택전문가(g, p, h, 고른, w)


def 헤드채움(x, hd, hdp):
    """0.12.0 12-3b — 헤드 [n][hd] 를 32 의 배수 hdp 로 0 을 채운다(어텐션의 블록 — 0 은 최댓값 · 합을 바꾸지 않는다)."""
    return x if hdp == hd else np.concatenate([x, np.zeros((x.shape[0], hdp - hd), f32)], 1)


def 다른칸(a, b):
    a, b = np.asarray(a, f32), np.asarray(b, f32)
    assert a.shape == b.shape, (a.shape, b.shape)
    return int(np.count_nonzero(a.view(np.int32) != b.view(np.int32)))


def 자체시험(g):
    """행렬곱블라스 == 행렬곱(자리수=2)."""
    r = np.random.default_rng(7)
    결과 = []
    for M, K, N in ((5, 256, 96), (37, 1024, 200), (3, 3584, 64)):
        x = (r.standard_normal((M, K)) * 10.0 ** r.uniform(-3, 3, (M, 1))).astype(f32)
        q = r.integers(-128, 128, (N, K), dtype=np.int64).astype(np.int8)
        d = (r.standard_normal((N, K // 32)) * 0.01).astype(np.float16).astype(f32)
        b = r.standard_normal(N).astype(f32)
        a = C.행렬곱블라스(x, q, d, b, 자리수=선형자리수)
        c = C.행렬곱(x, q.T.astype(np.int64), d.T, b, 자리수=선형자리수)
        결과.append({"꼴": f"무작위 M {M} · K {K} · N {N}", "다른 칸": 다른칸(a, c)})
    for t in (12, 13, 14, 11, 10, GR.IQ1_S, GR.IQ1_M, GR.IQ3_S, GR.IQ3_XXS, GR.IQ2_S, GR.IQ2_XS, GR.IQ2_XXS):                                                   # 26단계 — k-양자화: 행렬곱K블라스 == 행렬곱K (무작위 블록)
        bb = GR.블록[t][1]
        for M, K, N in ((5, 256, 96), (3, 3584, 64)):
            raw = r.integers(0, 256, (N, K // 256, bb), dtype=np.uint8)
            hh = (r.standard_normal((N, K // 256, 2)) * 0.01).astype(np.float16).view(np.uint8).reshape(N, K // 256, 4)
            if t == GR.IQ1_M:
                h = raw[:, :, 48:].view("<u2")
                d = hh[:, :, :2].copy().view("<u2")
                h[:] = (h & 4095) | (((d >> np.array([0, 4, 8, 12], np.uint16)) & 15) << 12)
            elif t in (GR.IQ1_S, GR.IQ3_S, GR.IQ3_XXS, GR.IQ2_S, GR.IQ2_XS, GR.IQ2_XXS):
                raw[:, :, :2] = hh[:, :, :2]
            elif t == GR.Q2_K:
                raw[:, :, -4:] = hh
            elif t in (GR.Q3_K, GR.Q6_K):
                raw[:, :, -2:] = hh[:, :, :2]
            else:
                raw[:, :, 0:4] = hh
            w = C.풀기K(t, raw, N, K)
            x = (r.standard_normal((M, K)) * 10.0 ** r.uniform(-3, 3, (M, 1))).astype(f32)
            b = r.standard_normal(N).astype(f32)
            결과.append({"꼴": f"무작위 {w[0]} M {M} · K {K} · N {N}", "다른 칸": 다른칸(C.행렬곱K블라스(x, w, b, 자리수=선형자리수), C.행렬곱K(x, w, b, 자리수=선형자리수))})
    if g.meta.get("general.architecture") == "phi3":
        from 참조phi3 import 분리
        g = 분리(g)
    moe = g.meta.get("general.architecture") == "qwen3moe"
    for 이름 in ("blk.0.ffn_gate.weight", "blk.0.ffn_down.weight"):          # K 는 텐서에서(24단계 — 모양과 상관없이)
        if moe:
            이름 = 이름.replace(".weight", "_exps.weight")
            w = 가중전문가(g, 이름, 0)
        else:
            w = 가중(g, 이름)
        if w[0] == "BF16":                                                      # B2-3 — 빠른 판 = 행렬곱BF16(파일의 열 96 · 행 6)
            K = w[1].shape[1]
            x = (r.standard_normal((6, K)) * 0.5).astype(f32)
            b = np.zeros(96, f32)
            결과.append({"꼴": f"{이름} (BF16, 계열 {BF16계열}) 열 96 · K {K} · 행 6 — 행렬곱BF16빠른 = 행렬곱BF16",
                       "다른 칸": 다른칸(C.행렬곱BF16빠른(x, w[1][:96], b, BF16계열, 일꾼=BF16일꾼, 열덩이=16), C.행렬곱BF16(x, w[1][:96], b, BF16계열))})
            continue
        if w[0] not in ("Q8_0", "Q4_0"):                                       # 26단계 — 파일의 k-양자화
            w = (w[0], w[1][:96], w[2][:96], None if w[3] is None else w[3][:96])
            K = w[1].shape[1]
            x = (r.standard_normal((6, K)) * 0.5).astype(f32)
            결과.append({"꼴": f"{이름} ({w[0]}) 열 96 · K {K} · 행 6",
                       "다른 칸": 다른칸(C.행렬곱K블라스(x, w, np.zeros(96, f32), 자리수=선형자리수), C.행렬곱K(x, w, np.zeros(96, f32), 자리수=선형자리수))})
            continue
        q, d = w[1][:96], w[2][:96]
        K = q.shape[1]
        x = (r.standard_normal((6, K)) * 0.5).astype(f32)
        a = C.행렬곱블라스(x, q, d, np.zeros(96, f32), 자리수=선형자리수)
        c = C.행렬곱(x, q.T.astype(np.int64), np.ascontiguousarray(d.T), np.zeros(96, f32), 자리수=선형자리수)
        결과.append({"꼴": f"{이름} 열 96 · K {K} · 행 6", "다른 칸": 다른칸(a, c)})
    for x in 결과:
        print("자체시험", x, flush=True)
    return 결과


def 설정(g):
    """모델 머리의 설정 — 구조(qwen2 · qwen3 · qwen3moe · llama · phi3 · exaone4), 층 · 머리 · KV 머리, eps, RoPE θ, 머리 크기(key_length — 없으면 None: 너비 / 머리 수)."""
    m = g.meta
    구조 = m.get("general.architecture", "qwen2")
    assert 구조 in ("qwen2", "qwen3", "qwen3moe", "llama", "phi3", "exaone4"), f"받지 않는 구조 {구조}"
    k = 구조 + "."
    assert m.get(k + "rope.scaling.type", "none") == "none", "RoPE 늘이기 열쇠(rope.scaling.*)는 받지 않는다 — llama 의 늘이기는 rope_freqs 텐서로"
    return {"구조": 구조, "층": m[k + "block_count"], "머리": m[k + "attention.head_count"], "KV머리": m[k + "attention.head_count_kv"],
            "eps": float(m[k + "attention.layer_norm_rms_epsilon"]), "θ": float(m[k + "rope.freq_base"]),
            "머리크기": m.get(k + "attention.key_length"), "돌림": m.get(k + "rope.dimension_count")}


def 줄되돌리기(w, 머리수, hd):
    """39단계 — 계약 4.7: llama 의 q · k 무게(줄 = 머리수 × hd)를 머리마다 원래 차례로. GGUF 변환기(convert_hf_to_gguf.py 의 permute)는
    머리 하나를 [2][hd/2] 로 보고 두 축을 바꿔 원래 줄 h · hd/2 + j 를 파일의 줄 2j + h 에 두었다 — 거꾸로 새 줄 j < hd/2 는 파일의 2j,
    hd/2 + j 는 2j + 1. 줄을 통째로 옮길 뿐이다(Q8_0 · k-양자화는 줄마다 따로 양자화되어 있다)."""
    한 = np.concatenate([np.arange(0, hd, 2), np.arange(1, hd, 2)])
    차례 = (np.arange(머리수)[:, None] * hd + 한[None, :]).reshape(-1)
    if isinstance(w, tuple):                                          # (형식, q, d 또는 a, b) — 배열은 줄마다, 형식 · None 은 그대로
        return tuple(a[차례] if isinstance(a, np.ndarray) else a for a in w)
    return np.asarray(w)[차례]


def 치우침(g, 이름, n):
    """치우침 텐서(없으면 0 — 계약 4.5: 치우침 없는 선형은 0 을 더한다)."""
    return g.풀기(이름) if 이름 in g.tensors else np.zeros(n, f32)


def 출력곱(g, h, 행수=4096):
    """W16 출력은 어휘 행만 나눠 푼다. 행마다 내적 깊이와 누적 순서는 그대로다."""
    이름 = "output.weight" if "output.weight" in g.tensors else "token_embd.weight"
    t, (K, N), off = g.tensors[이름]
    if BF16길 or t not in (GR.F16, GR.BF16, GR.F32) or N <= 행수:
        return 곱(h, 가중(g, 이름), np.zeros(N, f32))
    import copy
    부분 = copy.copy(g)
    부분.tensors = g.tensors.copy()
    걸음 = K * GR.블록[t][1]
    y = np.empty((len(h), N), f32)
    for i in range(0, N, 행수):
        n = min(행수, N - i)
        부분.tensors[이름] = t, (K, n), off + i * 걸음
        y[:, i:i + n] = 곱(h, 가중(부분, 이름), np.zeros(n, f32))
    return y


def 층로짓(g, 잔차, 렌즈J=None):
    """계약 5.3 · 5.4 — 행마다 층마다 모은 잔차 [행][층][D](블록 l 의 출력 x_l)를 끝 로짓의 식으로 읽는다 → [행][층][어휘]. 렌즈J: J 파일의
    {원천 층 l: J_l [D][D] 반실수}(5.4 — 그 층은 u_l = J_l x_l 을 읽는다, 끝 층 L − 1 과 없는 층은 x_l 그대로). 행끼리 따로라 값은 같다."""
    R, NL, D = 잔차.shape
    x = np.ascontiguousarray(np.asarray(잔차, f32).transpose(1, 0, 2)).reshape(NL * R, D)          # 층 l 의 행 q 는 l · R + q
    for l, J in sorted((렌즈J or {}).items()):
        if l < NL - 1:
            x[l * R:(l + 1) * R] = C.J곱(J, x[l * R:(l + 1) * R])
    hl = C.rms정규화(x, g.풀기("output_norm.weight"), 설정(g)["eps"])
    zl = 출력곱(g, hl)
    return np.ascontiguousarray(zl.reshape(NL, R, -1).transpose(1, 0, 2))


def 앞으로(g, 경우, 말=True, 끝행만=False, 얀=None, 렌즈행=None, 잔차=False, 문맥=None):
    """정수 계약의 앞으로 — 토큰열들(경우마다 위치 0 부터)의 모든 행 로짓 [Σ 행][어휘]과 경우의 시작 행. 끝행만: 경우마다 끝 행의 로짓만
    [경우][어휘] (탐욕 생성 — 시험/참조생성.py; 행마다의 값은 같다). 얀: YaRN (배, 원래 길이)(계약 4.8) — 서버가 그 요청을 셈할 때 쓴
    배(재현 파일 · 실행 로그의 yarn). 없으면 늘이지 않는다(#23 — 긴 문맥의 서버가 낸 답을 늘이지 않은 RoPE 로 다시 셈해 '다름'이 났다).
    렌즈행: 층 렌즈(계약 5.3, #96) — 이 행들(경우를 이은 행 번호)의 층마다 로짓 [행][층][어휘]을 셋째 값으로 함께 돌려준다.
    잔차: 셋째 값을 로짓 대신 그 행들의 층마다 잔차 x_l [행][층][D] 로 — 층로짓 으로 읽는다(logit lens 와 Jacobian lens 를 앞으로 한 번에)."""
    if g.meta.get("general.architecture") == "phi3":
        from 참조phi3 import 분리
        g = 분리(g)
    s_ = 설정(g)
    NL, NH, NKV, eps, θ = s_["층"], s_["머리"], s_["KV머리"], s_["eps"], s_["θ"]
    qwen3 = s_["구조"] in ("qwen3", "qwen3moe")
    llama = s_["구조"] == "llama"
    엑사 = s_["구조"] == "exaone4"
    if 엑사:
        from 참조exaone4 import 검사, 후잔차, 회전창
        if 얀 is not None:
            raise ValueError("EXAONE 4.0은 rope_freqs만 사용한다")
        엑사인자 = 검사(g)
    if g.tensors["token_embd.weight"][0] in (GR.F16, GR.BF16, GR.F32):            # 0.12.0 12-3b — 임베딩은 파일의 값 그대로(fp32 로 정확)
        D = g.tensors["token_embd.weight"][1][0]
        ew = g.풀기("token_embd.weight")
        x = np.concatenate([ew[S] for S in 경우], 0).astype(f32)
        del ew
    else:
        we = 가중(g, "token_embd.weight")
        D = we[1].shape[1]
        if we[0] in ("Q8_0", "Q4_0"):
            eq, ed = we[1], we[2]
            x = np.concatenate([(eq[S].astype(f32) * np.repeat(ed[S], 32, axis=1)).astype(f32) for S in 경우], 0)
            del eq, ed
        else:
            x = np.concatenate([C.임베딩K(we, S) for S in 경우], 0)              # 26단계
        del we
    HD = int(s_["머리크기"] or D // NH)
    HDp = (HD + 31) // 32 * 32                                         # 0.12.0 12-3b — 어텐션은 32 의 배수로 0 을 채운 헤드로
    돌림 = int(s_["돌림"] or HD)                                       # 0.12.0 12-3b — RoPE 는 앞 돌림 차원만(짝 (i, i + 돌림/2))
    눈금 = f32(1.0 / np.sqrt(np.float64(HD)))                          # 실제 헤드 크기의 점수 스케일(계약 — 헤드 크기 128 의 c 와 같은 자리)
    A = NH * HD                                                       # 질의 폭(1.0.0 1-6a — 너비와 다를 수 있다: Qwen3-0.6B · 4B)
    KVW = NKV * HD
    G_ = NH // NKV
    시작 = np.cumsum([0] + [len(S) for S in 경우])
    인자 = g.풀기("rope_freqs.weight") if llama and "rope_freqs.weight" in g.tensors else None      # 39단계 — 계약 4.7 (2)
    크기 = None
    if 엑사:
        인자 = 엑사인자
    if s_["구조"] == "phi3":
        from 참조phi3 import 긴로프
        인자, 크기 = 긴로프(g, 문맥)
    cos, sin = C.rope표(max(64, int(max(len(S) for S in 경우))), θ, hd=돌림, 인자=인자, 얀=얀, 크기=크기)

    def 돌리기(r, 위치, 회전):
        if not 회전:
            return np.ascontiguousarray(r)
        return C.rope(r, cos, sin, 위치) if 돌림 == HD else np.concatenate([C.rope(r[:, :돌림], cos, sin, 위치), r[:, 돌림:]], 1)
    렌즈들 = []                                 # 층마다 고른 행의 잔차 — 블록 l 의 출력(계약 5.3 의 x_l)
    for l in range(NL):
        tl = time.time()
        p = f"blk.{l}."
        h = x if 엑사 else C.rms정규화(x, g.풀기(p + "attn_norm.weight"), eps)
        ws = [가중(g, p + f"attn_{a}.weight") for a in ("q", "k", "v")]
        bs = [치우침(g, p + f"attn_{a}.bias", w[1].shape[0]) for w, a in zip(ws, ("q", "k", "v"))]
        if llama:                                                                       # 39단계 — 계약 4.7 (1): q · k 의 줄 되돌리기
            ws[0], bs[0] = 줄되돌리기(ws[0], NH, HD), 줄되돌리기(bs[0], NH, HD)
            ws[1], bs[1] = 줄되돌리기(ws[1], NKV, HD), 줄되돌리기(bs[1], NKV, HD)
        if all(w[0] == ws[0][0] and w[0] in ("Q8_0", "Q4_0") for w in ws):          # 22 · 23단계와 같은 길
            qkv = C.행렬곱블라스(h, np.concatenate([w[1] for w in ws]), np.concatenate([w[2] for w in ws]), np.concatenate(bs),
                              자리수=선형자리수)                                        # GeulPUv2 F1 — 이 길도 선형자리수(빠뜨렸던 것)
        else:                                                                           # 26단계 — 텐서마다 형식(열마다 따로라 값은 같다)
            qkv = np.concatenate([곱(h, w, b) for w, b in zip(ws, bs)], 1)
        del ws
        if qwen3 or 엑사:                                                             # 37단계 — 계약 4.6: RoPE 앞, v 는 그대로
            qkv = np.concatenate([C.머리정규화(qkv[:, :A], g.풀기(p + "attn_q_norm.weight"), eps, HD),
                                  C.머리정규화(qkv[:, A:A + KVW], g.풀기(p + "attn_k_norm.weight"), eps, HD), qkv[:, A + KVW:]], 1)
        회전, 창 = 회전창(g.meta, l) if 엑사 else (True, None)
        ys = []
        for s, S in enumerate(경우):
            n = len(S)
            r = qkv[시작[s]:시작[s + 1]]
            위치 = np.arange(n)
            qh = [헤드채움(돌리기(r[:, HD * a:HD * a + HD], 위치, 회전), HD, HDp) for a in range(NH)]
            kh = [헤드채움(돌리기(r[:, A + HD * a:A + HD * a + HD], 위치, 회전), HD, HDp) for a in range(NKV)]
            vh = [헤드채움(np.ascontiguousarray(r[:, A + KVW + HD * a:A + KVW + HD * a + HD]), HD, HDp) for a in range(NKV)]
            ys.append(np.concatenate([C.어텐션(qh[a], kh[a // G_], vh[a // G_], 눈금=눈금, 창=창)[:, :HD] for a in range(NH)], 1))
        y = np.concatenate(ys, 0)
        o = 곱(y, 가중(g, p + "attn_output.weight"), np.zeros(D, f32))
        if 엑사:
            x = 후잔차(x, o, g.풀기(p + "post_attention_norm.weight"), eps)
            h = x
        else:
            x = (x + o).astype(f32)
            h = C.rms정규화(x, g.풀기(p + "ffn_norm.weight"), eps)
        del o
        if s_["구조"] == "qwen3moe":
            x = (x + qwen3전문가(g, p, h)).astype(f32)
        else:
            wg = 가중(g, p + "ffn_gate.weight")
            F = wg[1].shape[0]
            gg = 곱(h, wg, np.zeros(F, f32))
            del wg
            uu = 곱(h, 가중(g, p + "ffn_up.weight"), np.zeros(F, f32))
            f = C.swiglu(gg, uu)
            down = 곱(f, 가중(g, p + "ffn_down.weight"), np.zeros(D, f32))
            x = 후잔차(x, down, g.풀기(p + "post_ffw_norm.weight"), eps) if 엑사 else (x + down).astype(f32)
            del down
        if 렌즈행 is not None:
            렌즈들.append(x[list(렌즈행)].copy())
        if 말:
            print(f"층 {l}: {time.time() - tl:.1f} 초", flush=True)
    if 끝행만:
        x = x[시작[1:] - 1]
    h = C.rms정규화(x, g.풀기("output_norm.weight"), eps)
    로짓 = 출력곱(g, h)
    if 렌즈행 is None:
        return 로짓, 시작
    잔 = np.ascontiguousarray(np.stack(렌즈들, 1))        # [행][층][D]
    if 잔차:
        return 로짓, 시작, 잔
    return 로짓, 시작, 층로짓(g, 잔)                    # 계약 5.3 — 끝 로짓과 같은 식(RMSNorm(output_norm) → 로짓 선형)을 층마다의 행에


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    global 선형자리수
    F2B인자 = "--F2B" in sys.argv                 # 1.0.0 1-4 — F2B(커널생성 --F2B — qwen3): F2 에서 q 의 지수만 블록마다
    if "--빠른" in sys.argv or "--KV8" in sys.argv or "--F2" in sys.argv or F2B인자:
        선형자리수 = 1
    if "--KV8" in sys.argv or "--F2" in sys.argv or F2B인자:     # GeulPUv2 ③b-2 — 8비트 KV 캐시(계약 F1A′)
        C.KV8 = True
    if "--F2" in sys.argv or F2B인자:           # GeulPUv2 빠른 어텐션 계약 F2(계약.md 2.2)
        C.F2 = True
    if F2B인자:
        C.F2B = True
    인자 = list(sys.argv[1:])
    문맥 = None
    if "--문맥" in 인자:
        i = 인자.index("--문맥")
        문맥 = int(인자[i + 1])
        del 인자[i:i + 2]
    global BF16길, BF16계열, BF16일꾼
    if "--BF16" in 인자:                         # B2-3 — 계약 1.4(커널생성 --빠른 --BF16 의 모듈)
        BF16길 = True
        인자.remove("--BF16")
    for 이름, 꼴 in (("--계열", str), ("--일꾼", int)):
        if 이름 in 인자:
            i = 인자.index(이름)
            v = 꼴(인자[i + 1])
            if 이름 == "--계열":
                assert v in ("H", "A"), v
                BF16계열 = v
            else:
                BF16일꾼 = v
            del 인자[i:i + 2]
    if "--F16어텐션" in 인자:                   # GeulPUv2 텐서 코어 어텐션 A3-3 — 계약 2.3(커널생성 --빠른 --BF16 --F16어텐션 의 모듈) — 계열은 --계열
        assert BF16길, "--F16어텐션 은 --BF16 과 함께(계약 2.3 은 16비트 파일의 빠른 모드)"
        C.F16어텐션 = BF16계열
        인자.remove("--F16어텐션")
    if "--어텐션" in 인자:                      # GeulPUv2 2b단계 — F1A 에뮬레이션 · ③b-1 — 8비트 KV 에뮬레이션(커널생성 --어텐션한자리 의 모듈)
        i = 인자.index("--어텐션")
        assert 인자[i + 1] in ("KV", "QKV", "KV8", "V8"), 인자[i + 1]
        C.어텐션한자리 = 인자[i + 1].lower()
        del 인자[i:i + 2]
    gguf, 폴더, 출력 = [a for a in 인자 if not a.startswith("--")][:3]
    g = GR.GGUF(gguf)
    결과 = {"자체시험": 자체시험(g)}
    if BF16길:
        결과["BF16"] = {"계열": BF16계열, "일꾼": BF16일꾼, "F16어텐션": C.F16어텐션}
    if "--자체시험만" in sys.argv:
        json.dump(결과, open(출력, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        return
    # 경우들 — 글 도구가 쓴 토큰열 S 와 로짓
    경우 = []
    i = 0
    while os.path.exists(os.path.join(폴더, f"경우{i}_토큰.bin")):
        S = np.fromfile(os.path.join(폴더, f"경우{i}_토큰.bin"), np.int64)
        경우.append(S)
        i += 1
    print("경우", [len(S) for S in 경우], flush=True)
    t0 = time.time()
    로짓, 시작 = 앞으로(g, 경우, 문맥=문맥)
    V = 로짓.shape[1]
    결과["경우"] = []
    for s, S in enumerate(경우):
        A = np.fromfile(os.path.join(폴더, f"경우{s}_로짓.bin"), f32).reshape(len(S), V)
        R = 로짓[시작[s]:시작[s + 1]]
        한 = {"토큰": len(S), "다른 칸": 다른칸(A, R), "칸": int(A.size), "행마다 다른 칸": [다른칸(A[k], R[k]) for k in range(len(S))]}
        결과["경우"].append(한)
        print(f"경우 {s}: 행 {len(S)} — 다른 칸 {한['다른 칸']} / {한['칸']}", flush=True)
    결과["CPU 참조 초"] = round(time.time() - t0, 1)
    결과["모두 0"] = all(c["다른 칸"] == 0 for c in 결과["경우"]) and all(x["다른 칸"] == 0 for x in 결과["자체시험"])
    print("모두 0:", 결과["모두 0"], flush=True)
    json.dump(결과, open(출력, "w", encoding="utf-8"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
