#!/usr/bin/env python3
"""0.26.0 26-1 — Qwen4(GGUF 구조 qwen4exp)의 계약 CPU 참조: 지금의 계약(정수 블록 행렬곱 · 어텐션 · RMSNorm · RoPE · SwiGLU · 4.9 의 출력
게이트 · 4.10 의 GDN · 4.11 의 MoE)에 계약 4.16(하이퍼커넥션 · QSA · n-gram 임베딩 — 계약/정수계약.py)을 더한 순전파. 층의 뜻은
시험/qwen4수학.py 그대로이고, 연산마다 계약의 차례 · 반올림이다(문서/0.26.0.md).

  python -I -X utf8 시험/참조qwen4.py <gguf> --수학 <폴더> <출력.json> [--채팅] [--일꾼 N] [--헤드일꾼 N]
  python -I -X utf8 시험/참조qwen4.py <gguf> --엔진 <시험_7B 출력 폴더> <출력.json>

--수학 <폴더>: 시험/qwen4수학.py 가 남긴 토큰.json · 수학{i}.npy · 라마{i}.npy · 라우팅{i}.npy · 블록{i}.npy · 블록점수차{i}.npy 와 견준다 —
계약의 손실 KL(수학 ‖ 계약) · 1위 일치, 같은 행의 KL(수학 ‖ llama.cpp), 고른 전문가 · QSA 블록이 수학 참조와 같은 비율(다른 (층, 행)은 수학
참조의 점수 차와 함께). --채팅: 채팅 확인의 파일(채팅토큰.json · 채팅수학{i} · 채팅라마{i} …) — 판정은 답의 행(qwen4수학.py --chat 과 같은 행).
--일꾼 N: 경우마다 프로세스 하나(같은 파일을 메모리 맵으로 함께 읽는다). --헤드일꾼 N: GDN 의 순환과 어텐션을 헤드(묶음)마다
프로세스 N 개로(헤드끼리 따로라 같은 비트 — 긴 경우는 토큰 차례의 GDN 순환이 시간의 대부분이다).
--엔진 <폴더>(26-4): 시험_7B 가 남긴 경우{i}_토큰.bin · 경우{i}_로짓.bin(모든 행)과 계약의 순전파를 비트까지.
"""
import json
import os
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
import 참조35 as R35        # noqa: E402 — MoE · 임베딩(계약 4.11 · 4 의 5)
import qwen4수학 as M4      # noqa: E402 — 설정(모델 의 메타데이터) · n-gram 표의 행(표행)

f32 = np.float32
블록기록 = []            # QSA 층마다 [(경우의 행, 고른 블록 정렬)] — 수학 참조의 블록{i}.npy 와 견준다
헤드일꾼 = 1             # --헤드일꾼 N: GDN 의 순환(계약 4.10 5 — 토큰 차례)과 어텐션을 헤드(묶음)마다 프로세스 하나로. 헤드끼리 따로라 같은 비트
_헤드풀 = None
_원가중전문가 = R35.가중전문가


def _GDN한묶음(인자):
    q, k, v, b, g = 인자
    return C.GDN(q, k, v, b, g)[0]


def _풀():
    global _헤드풀
    if _헤드풀 is None:
        from concurrent.futures import ProcessPoolExecutor
        _헤드풀 = ProcessPoolExecutor(헤드일꾼)
    return _헤드풀


def GDN나눠(q, k, v, β, γ):
    """C.GDN 의 출력 o [T][H][128] — 헤드일꾼 > 1 이면 헤드를 묶음으로 나눠 프로세스마다 셈하고 헤드 차례로 잇는다."""
    n = min(헤드일꾼, q.shape[1])
    if n <= 1:
        return C.GDN(q, k, v, β, γ)[0]
    쪽 = np.array_split(np.arange(q.shape[1]), n)
    return np.concatenate(list(_풀().map(_GDN한묶음, [(q[:, s], k[:, s], v[:, s], β[:, s], γ[:, s]) for s in 쪽])), 1)


def _어텐션한헤드(인자):
    q, k, v, 눈금, 선택 = 인자
    return C.어텐션(q, k, v, 눈금=눈금, 선택=선택)


def 어텐션나눠(일들):
    """헤드마다의 C.어텐션 — 헤드일꾼 > 1 이면 헤드마다 프로세스(헤드끼리 따로라 같은 비트)."""
    if 헤드일꾼 <= 1:
        return [_어텐션한헤드(a) for a in 일들]
    return list(_풀().map(_어텐션한헤드, 일들))


def _가중전문가(g, name, e):
    """참조35.가중전문가 에 F16 · BF16 · F32 전문가(합성 파일)를 더한 것 — 1.3 의 16비트 블록(나머지 형식은 그대로 넘긴다)."""
    t = g.tensors[name][0]
    if t in (GR.F32, GR.F16, GR.BF16):
        n, E = C.가중치16(g.풀기(name)[e])
        return "W16", n, E, None
    return _원가중전문가(g, name, e)


R35.가중전문가 = _가중전문가


def z0(n):
    return np.zeros(n, f32)


def 섞기(g, m, 접두, x, 주입=True):
    """계약 4.16 1 · 2 · 3 — (블록 입력 [행][D], 주입 무게 [행][흐름] 또는 None)."""
    흐름, D, r = m.흐름, m.D, m.랭크
    n = C.흐름정규화(x, g.풀기(접두 + "_norm.weight"), 흐름, m.eps)
    if 접두 + "_down_inject.weight" in g.tensors:
        z = R7.곱(n, R7.가중(g, 접두 + "_down_inject.weight"), z0(r + 흐름))
        lo, zi = z[:, :r], z[:, r:r + 흐름]
    else:
        lo = R7.곱(n, R7.가중(g, 접두 + "_down.weight"), z0(r))
        zi = R7.곱(n, R7.가중(g, 접두 + "_inject.weight"), z0(흐름)) if 주입 else None
    lo = C.실루(C.곱(np.ascontiguousarray(lo), f32(1.0 / 흐름)))
    gg = C.시그모이드(R7.곱(lo, R7.가중(g, 접두 + "_up.weight"), z0(흐름 * D)))
    return C.흐름섞기(n, gg, 흐름), (C.흐름주입무게(np.ascontiguousarray(zi), 흐름) if 주입 else None)


def PLE(g, m, l, x, 경우, 시작):
    """계약 4.16 8 · 9 · 10 — n-gram 임베딩: 행(해시) → 표의 값(파일의 값 그대로) → 키 · 값 → 흐름 게이트 → 합성곱 · SiLU → 더하기."""
    p = f"blk.{l}."
    흐름, D = m.흐름, m.D
    e = []
    for S in 경우:
        행, _ = C.엔그램행(S, [m.eos] * (m.ple간격 - 1), m.곱수, m.시작, m.크기, m.eos, m.헤드당)
        e.append(M4.표행(g, "per_layer_token_embd.weight", 행.reshape(-1)).reshape(len(S), -1))
    e = np.ascontiguousarray(np.concatenate(e), f32)
    키 = C.흐름정규화(R7.곱(e, R7.가중(g, p + "ple_key.weight"), z0(흐름 * D)), g.풀기(p + "ple_norm_key.weight"), 흐름, m.eps)
    값 = R7.곱(e, R7.가중(g, p + "ple_value.weight"), z0(D))
    질의 = C.흐름정규화(x, g.풀기(p + "ple_norm_query.weight"), 흐름, m.eps)
    게 = C.PLE게이트(키, 질의, 흐름)
    v = np.concatenate([C.곱(np.broadcast_to(게[:, s:s + 1], 값.shape), 값) for s in range(흐름)], 1)
    rr = C.흐름정규화(v, g.풀기(p + "ple_norm_conv.weight"), 흐름, m.eps)
    w = g.풀기(p + "ple_conv1d.weight")                                 # [채널][탭] — 칸 0 이 가장 오래된 토큰
    u = C.실루(np.concatenate([C.팽창합성곱(rr[시작[i]:시작[i + 1]], w, m.ple간격)[0] for i in range(len(경우))]))
    return C.더(x, C.더(v, u))


def 어텐션층(g, m, l, h, 경우, 시작, cos, sin):
    """계약 4.6 · 4.9 · 2 절의 어텐션, 계약 4.16 5 · 6 · 7 의 QSA(어텐션 의 선택)."""
    p = f"blk.{l}."
    H, Hkv, hd, rot, eps = m.H, m.Hkv, m.hd, m.rot, m.eps
    qg = R7.곱(h, R7.가중(g, p + "attn_q.weight"), z0(2 * H * hd)).reshape(-1, H, 2, hd)
    q = np.ascontiguousarray(qg[:, :, 0]).reshape(-1, H * hd)
    gate = np.ascontiguousarray(qg[:, :, 1]).reshape(-1, H * hd)
    kk = R7.곱(h, R7.가중(g, p + "attn_k.weight"), z0(Hkv * hd))
    vv = R7.곱(h, R7.가중(g, p + "attn_v.weight"), z0(Hkv * hd))
    q = C.머리정규화(q, g.풀기(p + "attn_q_norm.weight"), eps, hd)
    kk = C.머리정규화(kk, g.풀기(p + "attn_k_norm.weight"), eps, hd)
    qsa = m.압축[l] > 0
    if qsa:
        IH, ihd, bs = m.인덱서헤드, m.인덱서hd, m.블록크기
        iqa = C.머리정규화(R7.곱(h, R7.가중(g, p + "indexer.q_proj.weight"), z0(IH * ihd)), g.풀기(p + "indexer.q_norm.weight"), eps, ihd)
        ika = R7.곱(h, R7.가중(g, p + "indexer.k_proj.weight"), z0(ihd))
        kn = g.풀기(p + "indexer.k_norm.weight")
    눈금 = f32(1.0 / np.sqrt(np.float64(hd)))
    G_ = H // Hkv
    ys, 기록 = [], []
    for si in range(len(경우)):
        a0, a1 = 시작[si], 시작[si + 1]
        T = a1 - a0
        위치 = np.arange(T)

        def 돌(r, 위=위치):
            return np.concatenate([C.rope(r[:, :rot], cos, sin, 위), r[:, rot:]], 1)
        qh = [돌(q[a0:a1, hd * a:hd * a + hd]) for a in range(H)]
        kh = [돌(kk[a0:a1, hd * a:hd * a + hd]) for a in range(Hkv)]
        vh = [np.ascontiguousarray(vv[a0:a1, hd * a:hd * a + hd]) for a in range(Hkv)]
        선택 = None
        if qsa and T > m.예산 + bs - 1:                                  # 이 길이부터 고르기가 있다(그 앞은 모든 키 — 선택 없음과 같다)
            iq = np.concatenate([돌(iqa[a0:a1, ihd * j:ihd * j + ihd]) for j in range(IH)], 1)
            kb = C.머리정규화(C.블록평균(ika[a0:a1], bs), kn, eps, ihd)
            kb = 돌(kb, np.arange(kb.shape[0]) * bs)                      # 블록 첫 위치의 RoPE
            점수 = C.QSA점수(iq, kb, IH, ihd)
            선택 = C.QSA고르기(점수, 위치, T, bs, m.예산)
            한도 = m.예산 // bs
            for t in range(T):
                c = (t + 1) // bs
                if c > 한도:
                    기록.append((si, t, np.nonzero(선택[t, :c * bs:bs])[0].astype(np.int16)))
        ys.append(np.concatenate(어텐션나눠([(qh[a], kh[a // G_], vh[a // G_], 눈금, 선택) for a in range(H)]), 1))
    if qsa:
        블록기록.append(기록)
    y = C.게이트(np.concatenate(ys, 0), gate)
    return R7.곱(y, R7.가중(g, p + "attn_output.weight"), z0(m.D))


def GDN층(g, m, l, h, 경우, 시작):
    """계약 4.10 — 합친 행렬(attn_qkv_gate = [qkv | z] · ssm_beta_alpha = [β | α])을 나누고, 출력 게이트는 σ(z)(4.9 의 σ — 계약 4.16)."""
    p = f"blk.{l}."
    d, Hk, Hv, eps = m.d, m.Hk, m.Hv, m.eps
    if p + "attn_qkv_gate.weight" in g.tensors:
        w = R7.가중(g, p + "attn_qkv_gate.weight")
        qkvz = R7.곱(h, w, z0(w[1].shape[0]))
        qkv, zg = np.ascontiguousarray(qkvz[:, :-Hv * d]), np.ascontiguousarray(qkvz[:, -Hv * d:])
    else:
        w = R7.가중(g, p + "attn_qkv.weight")
        qkv = R7.곱(h, w, z0(w[1].shape[0]))
        zg = R7.곱(h, R7.가중(g, p + "attn_gate.weight"), z0(Hv * d))
    if p + "ssm_beta_alpha.weight" in g.tensors:
        ba = R7.곱(h, R7.가중(g, p + "ssm_beta_alpha.weight"), z0(2 * Hv))
        bb, aa = np.ascontiguousarray(ba[:, :Hv]), np.ascontiguousarray(ba[:, Hv:])
    else:
        bb = R7.곱(h, R7.가중(g, p + "ssm_beta.weight"), z0(Hv))
        aa = R7.곱(h, R7.가중(g, p + "ssm_alpha.weight"), z0(Hv))
    cw = g.풀기(p + "ssm_conv1d.weight")
    dt, A_ = g.풀기(p + "ssm_dt.bias"), g.풀기(p + "ssm_a")
    nw = g.풀기(p + "ssm_norm.weight")
    짝 = np.arange(Hv) % Hk
    kd = Hk * d
    os_ = []
    for si in range(len(경우)):
        a0, a1 = 시작[si], 시작[si + 1]
        T = a1 - a0
        yc = C.실루(C.합성곱4(qkv[a0:a1], cw)[0])
        qn = C.곱(C.L2정규화(yc[:, :kd], eps, d), C.눈금128)
        kn = C.L2정규화(yc[:, kd:2 * kd], eps, d)
        o = GDN나눠(np.ascontiguousarray(qn.reshape(T, Hk, d)[:, 짝]), np.ascontiguousarray(kn.reshape(T, Hk, d)[:, 짝]),
                    np.ascontiguousarray(yc[:, 2 * kd:]).reshape(T, Hv, d), C.시그모이드(bb[a0:a1]),
                    C.적힌지수(C.곱(C.소프트플러스(C.더(aa[a0:a1], dt[None, :])), A_[None, :])))
        o = C.머리정규화(np.ascontiguousarray(o).reshape(T, Hv * d), nw, eps, d)
        os_.append(C.곱(o, C.시그모이드(zg[a0:a1])))
    return R7.곱(np.concatenate(os_, 0), R7.가중(g, p + "ssm_out.weight"), z0(m.D))


def 앞으로(g, m, 경우, 말=True):
    """계약의 순전파 — 토큰열들(경우마다 위치 0 부터 · 상태는 0 부터)의 모든 행 로짓 [Σ 행][어휘]과 경우의 시작 행."""
    assert m.d == 128, "GDN 의 계약(4.10)은 헤드 128"
    시작 = np.cumsum([0] + [len(S) for S in 경우])
    cos, sin = C.rope표(max(64, int(max(len(S) for S in 경우))), m.theta, hd=m.rot)
    x = np.tile(R35.임베딩(g, 경우), (1, m.흐름))
    for l in range(m.L):
        tl = time.time()
        if l in m.ple층:
            x = PLE(g, m, l, x, 경우, 시작)
        h, w = 섞기(g, m, f"blk.{l}.hc_attn", x)
        y = GDN층(g, m, l, h, 경우, 시작) if m.선형층인가(l) else 어텐션층(g, m, l, h, 경우, 시작, cos, sin)
        x = C.흐름더하기(x, y, w, m.흐름)
        h, w = 섞기(g, m, f"blk.{l}.hc_ffn", x)
        x = C.흐름더하기(x, R35.MoE(g, f"blk.{l}.", h, {"전문가": m.전문가수, "고름": m.고름수}), w, m.흐름)
        if 말:
            print(f"층 {l}({'GDN' if m.선형층인가(l) else '어텐션'}{' · PLE' if l in m.ple층 else ''} · MoE): {time.time() - tl:.1f} 초", flush=True)
    out, _ = 섞기(g, m, "output_hc", x, 주입=False)
    wh = R7.가중(g, "token_embd.weight" if m.묶인출력 else "output.weight")
    return R7.곱(out, wh, z0(wh[1].shape[0])), 시작


def 로그소프트맥스(x):
    x = np.asarray(x, np.float64)
    x = x - x.max(-1, keepdims=True)
    return x - np.log(np.exp(x).sum(-1, keepdims=True))


def _한경우(인자):
    """경우 하나(프로세스 하나) — 계약의 순전파와 수학 참조 · llama.cpp 의 비교(로짓은 돌려보내지 않는다)."""
    global 헤드일꾼
    gguf, 폴더, 앞, i, S, 답, 말, 헤드일꾼 = 인자
    g = GR.GGUF(gguf)
    m = M4.모델(gguf)
    R35.라우팅기록.clear()
    블록기록.clear()
    t0 = time.time()
    로짓, _ = 앞으로(g, m, [np.asarray(S, np.int64)], 말)
    초 = time.time() - t0
    수학 = np.load(os.path.join(폴더, f"{앞}수학{i}.npy"), mmap_mode="r")
    라마 = np.load(os.path.join(폴더, f"{앞}라마{i}.npy"), mmap_mode="r")
    T = len(S)
    kc, kr = np.empty(T), np.empty(T)
    같c, 같r = np.empty(T, bool), np.empty(T, bool)
    for a in range(0, T, 256):                                        # 행 묶음마다(어휘 24.8 만 · 행 수천의 fp64 를 한꺼번에 두지 않게)
        b = min(T, a + 256)
        pm = np.asarray(수학[a:b], np.float64)
        pc, pr = 로그소프트맥스(로짓[a:b]), 로그소프트맥스(라마[a:b])
        em = np.exp(pm)
        kc[a:b], kr[a:b] = (em * (pm - pc)).sum(-1), (em * (pm - pr)).sum(-1)
        같c[a:b], 같r[a:b] = pm.argmax(1) == pc.argmax(1), pm.argmax(1) == pr.argmax(1)
    del 로짓
    행 = slice(답[0], 답[1]) if 답 else slice(0, T)
    한 = {"토큰": T, "행": 행.stop - 행.start, "KL(수학‖계약)": float(kc[행].mean()), "최대": float(kc[행].max()),
         "1위 일치(계약)": int(같c[행].sum()), "KL(수학‖llama.cpp)": float(kr[행].mean()), "1위 일치(llama.cpp)": int(같r[행].sum()),
         "모든 행 KL(수학‖계약)": float(kc.mean()), "모든 행 KL(수학‖llama.cpp)": float(kr.mean()), "초": round(초, 1)}
    if T > 2051:                                                      # QSA 가 고르는 행과 그 앞의 행을 따로
        한["행 2,051 앞 · 뒤 KL(수학‖계약)"] = [float(kc[:2051].mean()), float(kc[2051:].mean())]
        한["행 2,051 앞 · 뒤 KL(수학‖llama.cpp)"] = [float(kr[:2051].mean()), float(kr[2051:].mean())]
    경로 = os.path.join(폴더, f"{앞}라우팅{i}.npy")
    if os.path.exists(경로):                                         # 고른 전문가(집합)가 수학 참조와 같은가
        수 = np.sort(np.load(경로).astype(np.int64), -1)
        우 = np.sort(np.stack(R35.라우팅기록).astype(np.int64), -1)
        같 = (수 == 우).all(-1)
        한["라우팅"] = {"같은 집합": int(같.sum()), "(층, 행)": int(같.size)}
    경로 = os.path.join(폴더, f"{앞}블록{i}.npy")
    if os.path.exists(경로) and 블록기록:                              # QSA 가 고른 블록이 수학 참조와 같은가
        수 = np.load(경로)
        차 = np.load(os.path.join(폴더, f"{앞}블록점수차{i}.npy"))
        같음, 칸, 다른 = 0, 0, []
        for a, 기록 in enumerate(블록기록):
            for _, t, 우b in 기록:
                칸 += 1
                if np.array_equal(np.sort(수[a, t].astype(np.int64)), np.sort(우b.astype(np.int64))):
                    같음 += 1
                else:
                    다른.append([a, int(t), float(차[a, t]), int(len(set(수[a, t].tolist()) ^ set(우b.tolist())) // 2)])
        한["QSA"] = {"같은 집합": 같음, "(층, 행)": 칸, "다른 것 [층, 행, 수학의 점수 차, 바뀐 블록 수]": 다른[:40]}
    return 한


def 수학대조(gguf, 폴더, 출력, 채팅, 일꾼):
    if 채팅:
        경우 = json.load(open(os.path.join(폴더, "채팅토큰.json"), encoding="utf-8"))["경우"]
        일들 = [(gguf, 폴더, "채팅", i, ids, (P - 1, len(ids) - 1), 일꾼 <= 1, 헤드일꾼) for i, (ids, P) in enumerate(경우)]
    else:
        토큰들 = json.load(open(os.path.join(폴더, "토큰.json"), encoding="utf-8"))["토큰"]
        일들 = [(gguf, 폴더, "", i, ids, None, 일꾼 <= 1, 헤드일꾼) for i, ids in enumerate(토큰들)]
    t0 = time.time()
    if 일꾼 > 1:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(min(일꾼, len(일들))) as ex:
            글 = list(ex.map(_한경우, 일들))
    else:
        글 = [_한경우(a) for a in 일들]
    for i, 한 in enumerate(글):
        print(f"경우 {i}: {한}", flush=True)
    행 = sum(c["행"] for c in 글)
    kc = sum(c["KL(수학‖계약)"] * c["행"] for c in 글) / 행
    kr = sum(c["KL(수학‖llama.cpp)"] * c["행"] for c in 글) / 행
    결과 = {"gguf": os.path.basename(gguf), "채팅": 채팅, "초": round(time.time() - t0), "경우": 글,
          "모두": {"행": 행, "KL(수학‖계약)": kc, "1위 일치(계약) %": 100 * sum(c["1위 일치(계약)"] for c in 글) / 행,
                 "KL(수학‖llama.cpp)": kr, "1위 일치(llama.cpp) %": 100 * sum(c["1위 일치(llama.cpp)"] for c in 글) / 행,
                 "비(계약 / llama.cpp)": kc / kr if kr > 0 else None}}
    if all("라우팅" in c for c in 글):
        결과["모두"]["라우팅 같은 집합 %"] = 100 * sum(c["라우팅"]["같은 집합"] for c in 글) / sum(c["라우팅"]["(층, 행)"] for c in 글)
    if any("QSA" in c for c in 글):
        칸 = sum(c["QSA"]["(층, 행)"] for c in 글 if "QSA" in c)
        결과["모두"]["QSA 같은 집합"] = f"{sum(c['QSA']['같은 집합'] for c in 글 if 'QSA' in c)} / {칸}"
    print("모두:", 결과["모두"], flush=True)
    json.dump(결과, open(출력, "w", encoding="utf-8"), ensure_ascii=False, indent=1)


def 엔진대조(gguf, 폴더, 출력):
    """26-4 — 시험_7B 의 출력(경우마다 토큰열 S 와 모든 행의 로짓)을 계약의 순전파와 비트까지."""
    g = GR.GGUF(gguf)
    m = M4.모델(gguf)
    경우 = []
    while os.path.exists(os.path.join(폴더, f"경우{len(경우)}_토큰.bin")):
        경우.append(np.fromfile(os.path.join(폴더, f"경우{len(경우)}_토큰.bin"), np.int64))
    print("경우", [len(S) for S in 경우], flush=True)
    t0 = time.time()
    로짓, 시작 = 앞으로(g, m, 경우)
    V = 로짓.shape[1]
    결과 = {"gguf": os.path.basename(gguf), "경우": []}
    for i, S in enumerate(경우):
        A = np.fromfile(os.path.join(폴더, f"경우{i}_로짓.bin"), f32).reshape(len(S), V)
        R = 로짓[시작[i]:시작[i + 1]]
        한 = {"토큰": len(S), "다른 칸": R7.다른칸(A, R), "칸": int(A.size), "행마다 다른 칸": [R7.다른칸(A[k], R[k]) for k in range(len(S))]}
        결과["경우"].append(한)
        print(f"경우 {i}: 행 {len(S)} — 다른 칸 {한['다른 칸']} / {한['칸']}", flush=True)
    결과["CPU 참조 초"] = round(time.time() - t0, 1)
    결과["모두 0"] = all(c["다른 칸"] == 0 for c in 결과["경우"])
    print("모두 0:", 결과["모두 0"], flush=True)
    json.dump(결과, open(출력, "w", encoding="utf-8"), ensure_ascii=False, indent=1)


def main():
    global 헤드일꾼
    sys.stdout.reconfigure(encoding="utf-8")
    옵, 남, a = {}, [], sys.argv[1:]
    k = 0
    while k < len(a):
        if a[k] in ("--수학", "--엔진", "--일꾼", "--헤드일꾼"):          # 값을 받는 옵션
            옵[a[k]] = a[k + 1]
            k += 2
        elif a[k].startswith("--"):
            옵[a[k]] = True
            k += 1
        else:
            남.append(a[k])
            k += 1
    gguf, 출력 = 남[0], 남[1]
    헤드일꾼 = int(옵.get("--헤드일꾼", 1))
    if "--엔진" in 옵:
        엔진대조(gguf, 옵["--엔진"], 출력)
        return
    수학대조(gguf, 옵["--수학"], 출력, "--채팅" in 옵, int(옵.get("--일꾼", 1)))


if __name__ == "__main__":
    main()
