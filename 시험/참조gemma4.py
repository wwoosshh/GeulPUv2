#!/usr/bin/env python3
"""0.12.0 12-3h-1 — Gemma 4(GGUF 구조 gemma4)의 계약 CPU 참조: 지금의 계약(정수 블록 행렬곱 · 어텐션 · RMSNorm · RoPE)에 계약 4.12(Gemma 4 —
GeGLU · 소프트캡 · 슬라이딩 윈도 · 가중치 없는 v 정규화 · 배율 1 의 어텐션 · 임베딩 × √너비 · 층 배율 — 계약/정수계약.py)를 더한 순전파. 층의 뜻은
시험/gemma4수학.py(llama.cpp 의 src/models/gemma4.cpp 와 같음) 그대로이고, 연산마다 계약의 차례 · 반올림이다. dense(12B · 31B)와 E2B · E4B
(0.24.0 의 24-5 — 계약 4.12 의 7 ~ 9: 층마다의 FFN 폭 · KV 공유 · 층마다의 입력(PLE)), 26B-A4B(계약 4.12 의 10 — MoE: dense 가지 +
전문가 128 개 가운데 8 개. --수학 의 {채팅}라우팅{i}.npy 가 있으면 고른 전문가 집합이 수학 참조와 같은 비율도 낸다).
0.24.0 — Gemma 3(GGUF 구조 gemma3 — 계약 4.14: 헤드 256 의 270M · 1B · 4B · 12B 와 헤드 128 의 27B)도 읽는다(아래 설정 — 4.12 에서 다른
것만).

Gemma 2 는 Q · K 정규화 없이 점수에 소프트캡 50, 출력에 30 을 적용한다. --엔진 으로 대조한다.
  python -I 시험/참조gemma4.py <gemma4 gguf> --수학 <폴더> <출력.json> [--빠른] [--저장된]
  python -I 시험/참조gemma4.py <gemma4 gguf> --엔진 <시험_7B 출력 폴더> <출력.json> [--입력 <시험_7B 의 입력 파일>]

--수학 <폴더>: 시험/gemma4수학.py 의 토큰.json · 수학{i}.npy(fp64 의 이상적인 모델) · 라마{i}.npy(llama.cpp), 그리고 있으면 채팅 확인의
채팅토큰.json · 채팅수학{i}.npy · 채팅라마{i}.npy 와 견준다 — 계약의 손실 KL(수학 ‖ 계약) · 1위 일치, 같은 자리의 KL(수학 ‖ llama.cpp).
채팅(답을 예측하는 행)이 먼저, 글(모든 행)이 다음. 계약의 로짓(소프트캡 뒤 — fp32 그대로)을 {채팅|글}계약{i}.npy 로 남기고,
--저장된 은 순전파 없이 그 파일로 견준다(비교만 다시).
--엔진 <폴더>(0.13.0 12-3h-4): 시험_7B 의 출력과 계약의 순전파를 비트까지 — 잡기시작 0 의 경우는 모든 행(경우{i}_토큰.bin · 경우{i}_로짓.bin
— 참조35.py 의 꼴), 잡기시작 뒤의 행만 남긴 경우(경우{i}_뒤로짓.bin — 1,100 토큰처럼 슬라이딩 윈도 1,024 를 넘는 위치)는 --입력 의 프롬프트와
요약.txt 의 생성 토큰으로 토큰열을 다시 짓고 행 [잡기시작, 끝) 만. 로짓은 견줄 행만 셈한다(행마다 따로라 값은 같다).
"""
import json
import os
import struct
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(ROOT, "계약"))
sys.path.insert(0, HERE)
import gguf읽기 as GR       # noqa: E402
import 정수계약 as C        # noqa: E402
import 참조7B as R7         # noqa: E402
import 참조35 as R35        # noqa: E402 — 임베딩
import gemma4수학 as GM     # noqa: E402 — 윈도층들 · 선형스케일(메타데이터의 뜻)

f32 = np.float32


def 설정(g):
    """구조 gemma4(계약 4.12)와 gemma3(계약 4.14 — 4.12 에서 다른 것: 층의 모양이 모두 같다 · 윈도 층은 l mod P < P − 1 · 전체 층의 RoPE 는
    선형 스케일링 s 로 나눈다 · v 는 정규화하지 않는다 · 점수 스케일 fp32(1/√헤드 크기) — 층이 62 개인 파일(27B)은 fp32(1/√(너비 ÷ 헤드 수)))."""
    m = g.meta
    구조 = m["general.architecture"]
    assert 구조 in ("gemma4", "gemma3", "gemma2"), 구조
    k = lambda x, d=None: m.get(구조 + "." + x, d)                   # noqa: E731
    L = k("block_count")
    hkv = k("attention.head_count_kv")
    hd = k("attention.key_length")
    무늬 = k("attention.sliding_window_pattern", 2 if 구조 == "gemma2" else None)
    assert 구조 != "gemma4" or isinstance(무늬, (list, tuple)), "Gemma 4 의 sliding_window_pattern 은 층마다의 배열"
    s = {"구조": 구조, "층": L, "너비": k("embedding_length"), "머리": k("attention.head_count"),
         "KV머리": list(hkv) if isinstance(hkv, (list, tuple)) else [hkv] * L, "윈도층": GM.윈도층들(무늬, L),
         "헤드": {True: k("attention.key_length_swa", hd), False: hd},
         "돌림": {True: k("rope.dimension_count_swa", k("attention.key_length_swa", hd)), False: k("rope.dimension_count", hd)},
         "θ": {True: float(k("rope.freq_base_swa", 10000.0)), False: float(k("rope.freq_base", 10000.0))},
         "창": k("attention.sliding_window"), "eps": float(k("attention.layer_norm_rms_epsilon")),
         "캡": float(k("final_logit_softcapping", 0.0) or 0.0),
         "qk정규화": 구조 != "gemma2", "점수캡": None,
         "v정규화": True, "눈금": 1.0,                                # Gemma 4 — v 도 정규화(가중치 없이) · 점수 배율 1
         "층입력": int(k("embedding_length_per_layer_input", 0) or 0),  # 계약 4.12 의 9 — 층마다의 입력(PLE)의 너비 n(0 이면 없다)
         "자기KV": L - int(k("attention.shared_kv_layers", 0) or 0),    # 계약 4.12 의 8 — L₀: 그 뒤의 층은 KV 공유
         "전문가": int(k("expert_count", 0) or 0), "고름": int(k("expert_used_count", 0) or 0),    # 계약 4.12 의 10 — MoE(26B-A4B)
         "전문가폭": int(k("expert_feed_forward_length", 0) or 0),
         "인자": g.풀기("rope_freqs.weight") if "rope_freqs.weight" in g.tensors else None}
    if any(f"blk.{l}.ffn_gate_inp.weight" in g.tensors for l in range(L)):
        assert 구조 == "gemma4" and s["전문가"] > 0 and 0 < s["고름"] <= s["전문가"] and s["전문가폭"] % 32 == 0, (
            "MoE: expert_count · expert_used_count · expert_feed_forward_length(32 의 배수)가 있어야 한다")
    for w in (True, False):
        assert s["돌림"][w] == s["헤드"][w], "Gemma 의 RoPE 는 헤드 전체(Gemma 4 의 부분 회전은 rope_freqs 로)"
    L0 = s["자기KV"]
    assert L0 == L or (L0 >= 2 and s["윈도층"][L0 - 2] and not s["윈도층"][L0 - 1]), (
        "KV 공유: 층 L₀ − 2 는 슬라이딩 윈도 층, L₀ − 1 은 전체 어텐션 층이어야 한다(계약 4.12 의 8)")
    assert s["층입력"] % 32 == 0, "층마다의 입력의 너비는 32 의 배수"
    if 구조 == "gemma2":
        # GGUF 에 주기와 점수 배율이 없을 때도 짝수 번째 층(0 부터)이 윈도 층이고, 27B 만 1/√144 다.
        모양 = (s["너비"], k("feed_forward_length"), s["머리"], hkv, hd)
        assert (L, *모양) in ((26, 2304, 9216, 8, 4, 256), (42, 3584, 14336, 16, 8, 256),
                              (46, 4608, 36864, 32, 16, 128)), (L, 모양)
        assert s["헤드"][True] == hd == k("attention.value_length") == k("attention.value_length_swa", hd)
        assert s["자기KV"] == L and "output.weight" not in g.tensors
        assert g.tensors["token_embd.weight"][1] == (s["너비"], 256000)
        assert s["창"] == 4096 and s["윈도층"] == [True, False] * (L // 2) and k("context_length") == 8192
        assert s["인자"] is None and all(t == 10000.0 for t in s["θ"].values())
        assert k("rope.scaling.type", "none") in ("none", "linear")
        assert k("rope.scaling.factor", 1.0) == k("rope.scale_linear", 1.0) == 1.0
        assert not s["층입력"] and not s["전문가"] and f32(s["eps"]) == f32(1e-6)
        assert not any(t.endswith((".attn_q_norm.weight", ".attn_k_norm.weight", ".layer_output_scale.weight")) for t in g.tensors)
        assert all(f"blk.{l}.attn_v.weight" in g.tensors for l in range(L))
        s["점수캡"] = k("attn_logit_softcapping")
        assert s["점수캡"] == 50.0 and s["캡"] == 30.0
        s["눈금"] = C.점수눈금(144 if L == 46 else hd)
        s["v정규화"] = False
    if 구조 == "gemma3":
        assert s["인자"] is None, "Gemma 3 의 rope_freqs 는 받지 않는다"
        assert hd in (128, 256) and s["헤드"][True] == hd, "Gemma 3 는 모든 층이 같은 헤드(256, 27B 는 128)"
        if not s["창"]:                                              # sliding_window 가 없으면 모든 층이 전체 어텐션 층
            s["윈도층"] = [False] * L
        s["v정규화"] = False
        # 점수 스케일(계약 4.14 의 4): fp32(1/√헤드 크기) — 256 이면 1/16(정확). 층이 62 개인 파일(27B)은 llama.cpp 를 따라
        # fp32(1/√(너비 ÷ 헤드 수)) — 5,376 ÷ 32 = 168
        s["눈금"] = C.점수눈금(s["너비"] // s["머리"] if L == 62 else hd)
        스케일 = GM.선형스케일(k)                                         # 전체 층: θ′_i = θ_i / s(계약 4.7 의 2 의 식에 f_i = s)
        s["인자"] = np.full(hd // 2, 스케일, f32) if 스케일 != 1.0 else None
    return s


def 행임베딩K(g, 이름, 경우):
    """K 양자화, Q8_0 또는 실수 표의 행을 [Σ 행][K]로 읽는다. 표 전체를 풀지 않고 나오는 토큰의 행만 푼다
    (Gemma 4 E2B · E4B 의 per_layer_token_embd 는 262,144 행 × 8,960 ~ 10,752 칸이다)."""
    t, dims, raw = g.원(이름)
    K, N = dims
    assert t in (GR.Q4_K, GR.Q5_K, GR.Q6_K, GR.Q8_0, GR.F16, GR.BF16, GR.F32), (이름, t)
    vb, bb = GR.블록[t]
    줄 = K // vb * bb
    쓰인, 자리 = np.unique(np.concatenate([np.asarray(S, np.int64) for S in 경우]), return_inverse=True)
    값 = np.ascontiguousarray(raw.reshape(N, 줄)[쓰인])
    if t == GR.BF16:
        return (값.view("<u2").astype("<u4") << 16).view("<f4")[자리]
    if t in (GR.F16, GR.F32):
        return 값.view("<f2" if t == GR.F16 else "<f4").astype(f32)[자리]
    if t == GR.Q8_0:
        q, d = R7.q8바이트(t, 값, len(쓰인), K)
        return (q.reshape(-1, 32) * d.reshape(-1, 1)).reshape(-1, K)[자리]
    w = C.풀기K(t, 값.reshape(-1), len(쓰인), K)
    return C.임베딩K(w, 자리)


라우팅기록 = {}             # 계약 4.12 의 10 — MoE 층 → [Σ 행][k] 고른 전문가(수학 참조의 라우팅과 비교)


가중전문가 = R7.가중전문가


def MoE(g, p, x, s):
    """계약 4.12 의 10 — 어텐션 잔차 뒤의 x 에서: dense 가지 y₁ = RMSNorm(GeGLU FFN; post_ffw_norm_1), 라우터(입력의 RMSNorm 가중치에 접은
    배율 — 라우터가중) → softmax · 상위 k · 무게(4.11 의 2 ~ 4) × 전문가 배율 → 전문가 GeGLU(합친 gate_up 의 앞 F 행 · 뒤 F 행) → 순위 차례의
    합(4.11 의 6) → y₂ = RMSNorm(·; post_ffw_norm_2). 돌려주는 값은 x 에 더할 RMSNorm(y₁ + y₂; post_ffw_norm)."""
    T, D = x.shape
    eps, F = s["eps"], s["전문가폭"]

    def z0(n):
        return np.zeros(n, f32)
    h = C.rms정규화(x, g.풀기(p + "ffn_norm.weight"), eps)
    wg = R7.가중(g, p + "ffn_gate.weight")
    Fd = wg[1].shape[0]
    gg = R7.곱(h, wg, z0(Fd))
    del wg
    uu = R7.곱(h, R7.가중(g, p + "ffn_up.weight"), z0(Fd))
    y1 = C.rms정규화(R7.곱(C.겔루(gg, uu), R7.가중(g, p + "ffn_down.weight"), z0(D)), g.풀기(p + "post_ffw_norm_1.weight"), eps)
    hr = C.rms정규화(x, C.라우터가중(g.풀기(p + "ffn_gate_inp.scale"), D), eps)
    l = R35.라우터로짓(hr, g, p + "ffn_gate_inp.weight", s["전문가"])
    고른 = C.상위k(l, s["고름"])
    라우팅기록[int(p.split(".")[1])] = 고른.astype(np.int16)
    w = C.전문가배율(C.전문가무게(C.소프트맥스전문가(l), 고른), g.풀기(p + "ffn_down_exps.scale"), 고른)
    h3 = C.rms정규화(x, g.풀기(p + "pre_ffw_norm_2.weight"), eps)
    ys = np.zeros((s["고름"], T, D), f32)
    for e in np.unique(고른):
        행, 순위 = np.nonzero(고른 == e)
        gu = R7.곱(np.ascontiguousarray(h3[행]), 가중전문가(g, p + "ffn_gate_up_exps.weight", e), z0(2 * F))
        ys[순위, 행] = R7.곱(C.겔루(gu[:, :F], gu[:, F:]), 가중전문가(g, p + "ffn_down_exps.weight", e), z0(D))
    y2 = C.rms정규화(C.전문가합(w, ys), g.풀기(p + "post_ffw_norm_2.weight"), eps)
    return C.rms정규화(C.더(y1, y2), g.풀기(p + "post_ffw_norm.weight"), eps)


def 층로짓(g, 잔차):
    """계약 5.3(0.13.0 — gemma4 블록): 행마다 층마다 모은 잔차 [행][층][D](블록 l 의 출력 x_l — 층 배율 뒤, 블록 l + 1 의 입력)를 끝 로짓의
    식(4.12 의 6 — RMSNorm(x; output_norm) · 출력 · 소프트캡)으로 읽는다 → [행][층][어휘]. 마지막 층은 끝 로짓과 같은 값이다. 행끼리 따로라
    값은 같다(참조7B.py 의 층로짓 과 같은 꼴 — Jacobian lens 는 아직)."""
    s = 설정(g)
    R, NL, D = 잔차.shape
    x = np.ascontiguousarray(np.asarray(잔차, f32).transpose(1, 0, 2)).reshape(NL * R, D)          # 층 l 의 행 q 는 l · R + q
    hl = C.rms정규화(x, g.풀기("output_norm.weight"), s["eps"])
    wh = R7.가중(g, "output.weight" if "output.weight" in g.tensors else "token_embd.weight")
    zl = R7.곱(hl, wh, np.zeros(wh[1].shape[0], f32))
    if s["캡"]:
        zl = C.소프트캡(zl, s["캡"])
    return np.ascontiguousarray(zl.reshape(NL, R, -1).transpose(1, 0, 2))


def 앞으로(g, 경우, 말=True, 행=None, 렌즈행=None, 잔차=False):
    """계약의 순전파 — 토큰열들(경우마다 위치 0 부터)의 모든 행 로짓 [Σ 행][어휘](소프트캡 뒤)과 경우의 시작 행. 행 = 경우마다 (a, b) 면
    로짓은 그 행 [a, b) 만(시작 행도 그 행들의 것). 렌즈행(0.13.0 — 층 렌즈, 계약 5.3): 이 행들(경우를 이은 행 번호 — 행 으로 고르기
    전의 것)의 층마다 로짓 [행][층][어휘]을 셋째 값으로 함께 돌려준다. 잔차: 셋째 값을 그 행들의 층마다 잔차 x_l [행][층][D] 로(층로짓 으로
    읽는다 — 참조7B.py 의 앞으로 와 같은 꼴)."""
    s = 설정(g)
    NL, D, H, eps = s["층"], s["너비"], s["머리"], s["eps"]
    e0 = R35.임베딩(g, 경우)
    x = C.곱(e0, C.제곱근(f32(D)))                                # 계약 4.12 — 임베딩 × fp32(√너비)(√ 는 IEEE 바른 반올림)
    층입, n = None, s["층입력"]
    if n:                                                        # 계약 4.12 의 9 — 층마다의 입력 p [Σ 행][층 · n](토큰 번호만의 함수)
        wp = R7.가중(g, "per_layer_model_proj.weight")
        assert wp[1].shape[0] == NL * n, (wp[1].shape, NL, n)
        층입 = C.층입력(행임베딩K(g, "per_layer_token_embd.weight", 경우), R7.곱(e0, wp, np.zeros(NL * n, f32)),
                      g.풀기("per_layer_proj_norm.weight"), n, eps)
        del wp
    del e0
    kv = {}                                                      # 계약 4.12 의 8 — KV 공유 층이 보는 층의 키 · 값(경우마다 헤드마다)
    시작 = np.cumsum([0] + [len(S) for S in 경우])
    최대 = max(64, int(max(len(S) for S in 경우)))
    표 = {True: C.rope표(최대, s["θ"][True], hd=s["돌림"][True]),
         False: C.rope표(최대, s["θ"][False], hd=s["돌림"][False], 인자=s["인자"])}

    def z0(n):
        return np.zeros(n, f32)
    잔들 = []
    for l in range(NL):
        tl = time.time()
        p = f"blk.{l}."
        w = s["윈도층"][l]
        원 = GM.KV원층(l, s["자기KV"], w)                             # 계약 4.12 의 8 — 키 · 값을 만든 층(자기이거나 같은 종류의 마지막 것)
        hd, Hkv = s["헤드"][w], s["KV머리"][원]
        G_ = H // Hkv
        cos, sin = 표[w]
        h = C.rms정규화(x, g.풀기(p + "attn_norm.weight"), eps)
        q = R7.곱(h, R7.가중(g, p + "attn_q.weight"), z0(H * hd))
        if s["qk정규화"]:
            q = C.머리정규화(q, g.풀기(p + "attn_q_norm.weight"), eps, hd)
        if 원 == l:
            k0 = R7.곱(h, R7.가중(g, p + "attn_k.weight"), z0(Hkv * hd))
            v0 = R7.곱(h, R7.가중(g, p + "attn_v.weight"), z0(Hkv * hd)) if p + "attn_v.weight" in g.tensors else k0
            kk = C.머리정규화(k0, g.풀기(p + "attn_k_norm.weight"), eps, hd) if s["qk정규화"] else k0
            vv = C.머리정규화(v0, np.ones(hd, f32), eps, hd) if s["v정규화"] else v0  # 계약 4.12 — v 는 가중치 없이(× 1 은 정확). 4.14 — 그대로
            if l >= s["자기KV"] - 2 and s["자기KV"] < NL:
                kv[l] = []
        ys = []
        for si in range(len(경우)):
            a0, a1 = 시작[si], 시작[si + 1]
            위치 = np.arange(a1 - a0)
            qh = [C.rope(q[a0:a1, hd * a:hd * a + hd], cos, sin, 위치) for a in range(H)]
            if 원 == l:
                kh = [C.rope(kk[a0:a1, hd * a:hd * a + hd], cos, sin, 위치) for a in range(Hkv)]
                vh = [np.ascontiguousarray(vv[a0:a1, hd * a:hd * a + hd]) for a in range(Hkv)]
                if l in kv:
                    kv[l].append((kh, vh))
            else:
                kh, vh = kv[원][si]
            ys.append(np.concatenate([C.어텐션(qh[a], kh[a // G_], vh[a // G_], 눈금=s["눈금"], 창=s["창"] if w else None,
                                            점수캡=s["점수캡"])
                                      for a in range(H)], 1))
        o = R7.곱(np.concatenate(ys, 0), R7.가중(g, p + "attn_output.weight"), z0(D))
        x = C.더(x, C.rms정규화(o, g.풀기(p + "post_attention_norm.weight"), eps))
        if p + "ffn_gate_inp.weight" in g.tensors:                  # 계약 4.12 의 10 — MoE: dense 가지 + 전문가
            x = C.더(x, MoE(g, p, x, s))
        else:
            h = C.rms정규화(x, g.풀기(p + "ffn_norm.weight"), eps)
            wg = R7.가중(g, p + "ffn_gate.weight")
            F = wg[1].shape[0]
            gg = R7.곱(h, wg, z0(F))
            del wg
            uu = R7.곱(h, R7.가중(g, p + "ffn_up.weight"), z0(F))
            f = R7.곱(C.겔루(gg, uu), R7.가중(g, p + "ffn_down.weight"), z0(D))
            x = C.더(x, C.rms정규화(f, g.풀기(p + "post_ffw_norm.weight"), eps))
        if 층입 is not None:                                         # 계약 4.12 의 9 — PLE: FFN 의 잔차 뒤, 층 배율 앞
            gp = R7.곱(x, R7.가중(g, p + "inp_gate.weight"), z0(n))
            o = R7.곱(C.겔루(gp, 층입[:, l * n:(l + 1) * n]), R7.가중(g, p + "proj.weight"), z0(D))
            x = C.더(x, C.rms정규화(o, g.풀기(p + "post_norm.weight"), eps))
        if p + "layer_output_scale.weight" in g.tensors:             # 계약 4.12 — 층 배율(잔차 전체에 곱 하나)
            x = C.곱(x, f32(g.풀기(p + "layer_output_scale.weight")[0]))
        if 렌즈행 is not None:
            잔들.append(np.array(x[list(렌즈행)], f32))                 # 0.13.0 — 계약 5.3 의 x_l(층 배율 뒤)
        if 말:
            print(f"층 {l}({'윈도' if w else '전체'}): {time.time() - tl:.1f} 초", flush=True)
    if 행 is not None:
        x = np.concatenate([x[시작[si] + a:시작[si] + b] for si, (a, b) in enumerate(행)], 0)
        시작 = np.cumsum([0] + [b - a for a, b in 행])
    h = C.rms정규화(x, g.풀기("output_norm.weight"), eps)
    wh = R7.가중(g, "output.weight" if "output.weight" in g.tensors else "token_embd.weight")
    로짓 = R7.곱(h, wh, z0(wh[1].shape[0]))
    if s["캡"]:
        로짓 = C.소프트캡(로짓, s["캡"])
    if 렌즈행 is not None:
        잔 = np.ascontiguousarray(np.stack(잔들, 0).transpose(1, 0, 2))             # [행][층][D]
        return 로짓, 시작, (잔 if 잔차 else 층로짓(g, 잔))
    return 로짓, 시작


def 입력경우들(경로):
    """시험_7B 의 입력 파일 — [최대길이][로짓행][경우 수], 경우마다 [p][n][잡기시작][토큰 p 개](8 바이트 정수) → [(p, n, 잡기, 프롬프트)]"""
    b = open(경로, "rb").read()
    _, _, k = struct.unpack_from("<qqq", b, 0)
    o, 경우 = 24, []
    for _ in range(k):
        p, n, 잡기 = struct.unpack_from("<qqq", b, o)
        경우.append((p, n, 잡기, np.frombuffer(b, np.int64, p, o + 24).copy()))
        o += 24 + 8 * p
    return 경우


def 엔진대조(gguf, 폴더, 출력, 입력=None):
    """12-3h-4 — 시험_7B 의 출력(경우마다 토큰열과 로짓)을 계약의 순전파와 비트까지."""
    g = GR.GGUF(gguf)
    입력경우 = 입력경우들(입력) if 입력 else None
    생성 = {}
    요약 = os.path.join(폴더, "요약.txt")
    if os.path.exists(요약):
        for 줄 in open(요약, encoding="utf-8"):
            w = 줄.split()
            if len(w) > 2 and w[0] == "경우" and w[2] == "토큰":
                생성[int(w[1])] = [int(t) for t in w[3:]]
    경우, 구간, 파일, 번호 = [], [], [], []
    i = 0
    while True:
        tp, bp = os.path.join(폴더, f"경우{i}_토큰.bin"), os.path.join(폴더, f"경우{i}_뒤로짓.bin")
        if os.path.exists(tp):
            S = np.fromfile(tp, np.int64)
            경우.append(S), 구간.append((0, len(S))), 파일.append(os.path.join(폴더, f"경우{i}_로짓.bin")), 번호.append(i)
        elif os.path.exists(bp) and 입력경우 is not None:
            p, n, 잡기, 프롬프트 = 입력경우[i]
            S = np.concatenate([프롬프트, np.asarray(생성[i][:n - 1], np.int64)])
            경우.append(S), 구간.append((잡기, len(S))), 파일.append(bp), 번호.append(i)
        elif os.path.exists(bp):
            print(f"경우 {i}: 잡기시작 뒤의 로짓만 있다 — --입력 이 없어 건너뜀", flush=True)
        else:
            break
        i += 1
    print("경우", [(번호[k], len(S), 구간[k]) for k, S in enumerate(경우)], flush=True)
    t0 = time.time()
    로짓, 시작 = 앞으로(g, 경우, 행=구간)
    V = 로짓.shape[1]
    결과 = {"gguf": os.path.basename(gguf), "모드": "F1" if R7.선형자리수 == 1 else "정밀", "경우": []}
    for k in range(len(경우)):
        a, b = 구간[k]
        A = np.fromfile(파일[k], f32).reshape(b - a, V)
        R = 로짓[시작[k]:시작[k + 1]]
        한 = {"경우": 번호[k], "토큰": len(경우[k]), "행": [int(a), int(b)], "다른 칸": R7.다른칸(A, R), "칸": int(A.size),
             "행마다 다른 칸": [R7.다른칸(A[j], R[j]) for j in range(b - a)]}
        결과["경우"].append(한)
        print(f"경우 {번호[k]}: 행 {a} … {b - 1} — 다른 칸 {한['다른 칸']} / {한['칸']}", flush=True)
    결과["CPU 참조 초"] = round(time.time() - t0, 1)
    결과["모두 0"] = bool(결과["경우"]) and all(c["다른 칸"] == 0 for c in 결과["경우"])
    print("모두 0:", 결과["모두 0"], flush=True)
    json.dump(결과, open(출력, "w", encoding="utf-8"), ensure_ascii=False, indent=1)


def 라우팅비교(폴더, 앞머리, 시작, n):
    """계약 4.12 의 10 — 층마다 고른 전문가의 집합이 수학 참조(시험/gemma4수학.py 의 {앞머리}{i}.npy — [MoE 층][행][k])와 같은 (층, 행)의
    비율과 겹치는 전문가의 비율(모든 행). 라우팅기록 이 비었거나 파일이 없으면 None."""
    if not 라우팅기록:
        return None
    우리 = np.stack([라우팅기록[l] for l in sorted(라우팅기록)])          # [MoE 층][Σ 행][k]
    같은집합, 겹침, 칸 = 0, 0, 0
    for i in range(n):
        경로 = os.path.join(폴더, f"{앞머리}{i}.npy")
        if not os.path.exists(경로):
            continue
        수 = np.sort(np.load(경로).astype(np.int64), -1)
        우 = np.sort(우리[:, 시작[i]:시작[i + 1]].astype(np.int64), -1)
        같은집합 += int((수 == 우).all(-1).sum())
        겹침 += int(sum(np.isin(우[a, b], 수[a, b]).sum() for a in range(수.shape[0]) for b in range(수.shape[1])))
        칸 += 수.shape[0] * 수.shape[1]
    if not 칸:
        return None
    r = {"같은 집합 %": 100 * 같은집합 / 칸, "겹침 %": 100 * 겹침 / (칸 * 우리.shape[2]), "(층, 행)": 칸}
    print("라우팅:", r, flush=True)
    return r


def 로그소프트맥스(x):
    x = np.asarray(x, np.float64)
    x = x - x.max(-1, keepdims=True)
    return x - np.log(np.exp(x).sum(-1, keepdims=True))


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    if "--빠른" in sys.argv:
        R7.선형자리수 = 1
    저장된 = "--저장된" in sys.argv
    인자 = [a for a in sys.argv[1:] if not a.startswith("--")]
    gguf = 인자[0]
    if "--엔진" in sys.argv:
        폴더e = sys.argv[sys.argv.index("--엔진") + 1]
        입력 = sys.argv[sys.argv.index("--입력") + 1] if "--입력" in sys.argv else None
        엔진대조(gguf, 폴더e, [a for a in 인자[1:] if a not in (폴더e, 입력)][0], 입력)
        return
    폴더 = sys.argv[sys.argv.index("--수학") + 1]
    출력 = [a for a in 인자[1:] if a != 폴더][0]
    g = GR.GGUF(gguf)
    묶음들 = []                                                      # (이름, 토큰열들, 수학 파일 앞머리, llama.cpp 파일 앞머리, 견줄 행의 [시작, 끝)들)
    경로 = os.path.join(폴더, "채팅토큰.json")
    if os.path.exists(경로):                                         # 프롬프트 P 토큰 + 답 — 답을 예측하는 행은 P − 1 … 끝 − 2
        경우 = json.load(open(경로, encoding="utf-8"))["경우"]
        묶음들.append(("채팅", [e[0] for e in 경우], "채팅수학", "채팅라마", [(e[1] - 1, len(e[0]) - 1) for e in 경우]))
    토큰들 = json.load(open(os.path.join(폴더, "토큰.json"), encoding="utf-8"))["토큰"]
    묶음들.append(("글", 토큰들, "수학", "라마", [(0, len(t)) for t in 토큰들]))
    결과 = {"gguf": os.path.basename(gguf), "모드": "F1" if R7.선형자리수 == 1 else "정밀", "묶음": {}}
    for 이름, 토큰열들, 수학, 라마, 구간들 in 묶음들:
        t0 = time.time()
        파일 = [os.path.join(폴더, f"{이름}계약{i}.npy") for i in range(len(토큰열들))]
        라우팅 = None
        if 저장된:
            로짓들 = [np.load(p) for p in 파일]
        else:
            라우팅기록.clear()
            로짓, 시작 = 앞으로(g, [np.asarray(t, np.int64) for t in 토큰열들])
            로짓들 = [로짓[시작[i]:시작[i + 1]] for i in range(len(토큰열들))]
            for p, z in zip(파일, 로짓들):
                np.save(p, z)
            라우팅 = 라우팅비교(폴더, 수학.replace("수학", "라우팅"), 시작, len(토큰열들))
        모든 = {"계약": [], "라마": [], "같음계약": 0, "같음라마": 0, "행": 0}
        글들 = []
        for i in range(len(토큰열들)):
            pc = 로그소프트맥스(로짓들[i])
            pm = np.load(os.path.join(폴더, f"{수학}{i}.npy")).astype(np.float64)
            pr = 로그소프트맥스(np.load(os.path.join(폴더, f"{라마}{i}.npy")))
            a, b = 구간들[i]
            pm, pc, pr = pm[a:b], pc[a:b], pr[a:b]
            em = np.exp(pm)
            kc, kr = (em * (pm - pc)).sum(-1), (em * (pm - pr)).sum(-1)
            같c, 같r = int((pm.argmax(1) == pc.argmax(1)).sum()), int((pm.argmax(1) == pr.argmax(1)).sum())
            한 = {"행": len(kc), "KL(수학‖계약)": float(kc.mean()), "최대": float(kc.max()), "1위 일치(계약)": 같c,
                 "KL(수학‖llama.cpp)": float(kr.mean()), "1위 일치(llama.cpp)": 같r}
            글들.append(한)
            모든["계약"].append(kc)
            모든["라마"].append(kr)
            모든["같음계약"] += 같c
            모든["같음라마"] += 같r
            모든["행"] += len(kc)
            print(f"{이름} {i}: {한}", flush=True)
        kc, kr = np.concatenate(모든["계약"]), np.concatenate(모든["라마"])
        결과["묶음"][이름] = {"글": 글들, "초": round(time.time() - t0),
                          "모두": {"KL(수학‖계약)": float(kc.mean()), "1위 일치(계약) %": 100 * 모든["같음계약"] / 모든["행"],
                                 "KL(수학‖llama.cpp)": float(kr.mean()), "1위 일치(llama.cpp) %": 100 * 모든["같음라마"] / 모든["행"],
                                 "비(계약 / llama.cpp)": float(kc.mean() / kr.mean())}}
        if 라우팅:
            결과["묶음"][이름]["라우팅"] = 라우팅
        print(f"{이름} 모두:", 결과["묶음"][이름]["모두"], flush=True)
        json.dump(결과, open(출력, "w", encoding="utf-8"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
