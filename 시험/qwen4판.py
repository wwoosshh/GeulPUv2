#!/usr/bin/env python3
"""0.26.0 26-3 — Qwen4 의 판(커널생성 qwen4큰 — 커널/생성qwen4.gl)을 CPU 참조(계약/정수계약.py — 계약 4.16)와 비트까지. 무작위 값으로
  1. 흐름정규화q4 — 흐름정규화(흐름 4, 가중치는 흐름마다)
  2. HC가운데q4 — SiLU(z · ¼)(z 의 앞 랭크 칸)
  3. HC섞기q4 — 흐름섞기(n, σ(u)) · 흐름주입무게(z 의 뒤 4 칸) · y 를 0 으로(주입 1 · 0)
  4. HC주입q4 — 흐름더하기 · 흐름펼치기q4 — 임베딩을 흐름 넷에
  5. 엔그램모으기q4 · 엔그램역사q4 — 엔그램행(EOS 가 낀 토큰 · 덩이 셋으로 나눠 역사를 잇는다) + Q5_0 표의 값
  6. PLE게이트q4 — PLE게이트 · v = 게이트 · 값(z = ±0 · 아주 작은 값의 행 포함)
  7. PLE합성곱q4 · PLE합성곱상태q4 — 팽창합성곱(간격 3) + SiLU, 덩이 넷(행 1 · 2 · 13 · 4 — 상태가 덩이 앞으로)
  8. PLE더하기q4 — x + (v + u)
  9. GDN출력시그q4 — 머리정규화(o) · σ(z)
 QSA(0.26.0 26-4b — 위치 --QSA행(기본 1,200) · 예산 --예산(기본 64 — 위치 67 부터 고른다)):
 10. 인덱서질의q4 — 헤드마다 머리정규화 → RoPE(앞 64) → 자리로(둘)(위치 0 부터 · 5 부터)
 11. 인덱서키저장q4 · 인덱서블록키q4 — 덩이 넷(블록이 덩이 사이에 걸친다): 원래 키 · 블록평균 → 머리정규화 → RoPE(4b) → 자리로
 12. QSA점수q4 — QSA점수(고르기가 있는 행의 다 찬 블록)
 13. QSA고르기q4 — QSA고르기(GPU 점수 · 값 여섯 가지뿐인 점수 — 같은 값의 차례)
 14. 어텐션선택q4(프롬프트 — 모든 행) · 조각선택q4 → 조각묶음256 → 접기256(생성 걸음 — 위치 여럿, 묶음 둘) — 어텐션(선택=고른 키)
너비 D 는 모듈의 것(--너비 — 모듈을 만든 너비, 기본 256).

  python -I 시험/qwen4판.py <ptx> <출력.json> [--너비 256] [--행 37] [--QSA행 1200] [--예산 64]
마지막 줄 "모두 0: True|False".
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(ROOT, "계약"))
sys.path.insert(0, HERE)
import 정수계약 as C        # noqa: E402
from 젬마판 import 장치, 다른칸    # noqa: E402

f32 = np.float32
EPS = 1e-6


def 올림(a, b):
    return (a + b - 1) // b


def Q5_0행(rng, 행수):
    """[행수][128] 의 Q5_0 표 바이트와 그 값(q · d — 계약/정수계약.풀기Q5_0)"""
    a = rng.normal(0, 1, (행수 * 4, 32))
    amax = np.abs(a).max(1)
    d = np.where(amax > 0, amax / 15.0, 1.0).astype(np.float16)
    q = np.clip(np.rint(a / d.astype(np.float64)[:, None]) + 16, 0, 31).astype(np.int64)
    b = np.zeros((행수 * 4, 22), np.uint8)
    b[:, 0:2] = d.view(np.uint8).reshape(-1, 2)
    b[:, 2:6] = ((((q >> 4) & 1) << np.arange(32)).sum(1).astype("<u4")).view(np.uint8).reshape(-1, 4)
    b[:, 6:] = ((q[:, :16] & 15) | ((q[:, 16:] & 15) << 4)).astype(np.uint8)
    qv, dv = C.풀기Q5_0(b.reshape(-1), 행수, 128)
    값 = (qv.reshape(행수, 4, 32).astype(f32) * dv[..., None]).astype(f32).reshape(행수, 128)
    return b.tobytes(), 값


def QSA(dv, rng, 견주기, T, 예산):
    """10 ~ 14 — QSA(계약 4.16 5 · 6 · 7, 0.26.0 26-4b). 위치 0 … T − 1, 블록 4 · 예산(작게 — 행 예산 + 3 부터 고른다), 헤드 256 어텐션은
    질의 헤드 2 · KV 헤드 1(머리정규화256 · RoPEKV정수로256 이 캐시를 쓴다), 최대길이 = T 를 1024 로 올림(묶음 둘 이상이면 묶음끼리의 접기도)."""
    P = lambda x: (True, x)     # noqa: E731
    I = lambda x: (False, int(x))     # noqa: E731
    IH, IHD, 블록 = 4, 128, 4
    한도 = 예산 // 블록
    최대길이 = (T + 1023) // 1024 * 1024
    최대블록, 선택폭 = 최대길이 // 4, 최대길이 // 256
    cos, sin = C.rope표(최대길이, 1e7, hd=64)
    pcos, psin = dv.up(cos), dv.up(sin)
    위치 = np.arange(T)

    def 돌(x, 위):
        return np.concatenate([C.rope(x[:, :64], cos, sin, 위), x[:, 64:]], 1)

    # 10. 인덱서질의q4 — 한 번에(위치 0 부터)와 덩이(1 · 나머지)
    iq = (rng.normal(0, 1, (T, IH * IHD)) * 10.0 ** rng.uniform(-1, 1, (T, 1))).astype(f32)
    qnw = (1 + 0.1 * rng.normal(0, 1, IHD)).astype(f32)
    iqf = np.concatenate([돌(C.머리정규화(np.ascontiguousarray(iq[:, h * IHD:(h + 1) * IHD]), qnw, EPS, IHD), 위치) for h in range(IH)], 1)
    qD, qE = zip(*[C.자리로(np.ascontiguousarray(iqf[:, h * IHD:(h + 1) * IHD]), 2) for h in range(IH)])
    기대자리 = np.stack([np.stack([d[j] for d in qD], 1) for j in range(2)]).astype(np.int8)       # [2][T][4][128]
    기대E = np.stack(qE, 1).astype(np.int64)                                                         # [T][4][4]
    piq, pqnw = dv.up(iq), dv.up(qnw)
    pqd, pqE = dv.up(np.zeros((2, T, IH, IHD), np.int8)), dv.up(np.zeros((T, IH, 4), np.int64))
    dv.띄우기("인덱서질의q4", (T * IH, 1), 128, [P(piq), P(pqnw), P(pcos), P(psin), P(pqd), P(pqE), I(T), I(0)])
    견주기("인덱서질의q4 자리", dv.down(pqd, (2, T, IH, IHD), np.int8), 기대자리)
    견주기("인덱서질의q4 지수", dv.down(pqE, (T, IH, 4), np.int64), 기대E)
    a1 = 5
    pqd2, pqE2 = dv.up(np.zeros((2, T - a1, IH, IHD), np.int8)), dv.up(np.zeros((T - a1, IH, 4), np.int64))
    dv.띄우기("인덱서질의q4", ((T - a1) * IH, 1), 128, [P(dv.up(iq[a1:])), P(pqnw), P(pcos), P(psin), P(pqd2), P(pqE2), I(T - a1), I(a1)])
    견주기("인덱서질의q4 자리(위치 5 부터)", dv.down(pqd2, (2, T - a1, IH, IHD), np.int8), 기대자리[:, a1:])

    # 11. 인덱서키저장q4 · 인덱서블록키q4 — 덩이 넷(1 · 6 · 293 · 나머지 — 블록이 덩이 사이에 걸친다)
    ik = (rng.normal(0, 1, (T, IHD)) * 10.0 ** rng.uniform(-1, 1, (T, 1))).astype(f32)
    knw = (1 + 0.1 * rng.normal(0, 1, IHD)).astype(f32)
    B = T // 블록
    kbf = 돌(C.머리정규화(C.블록평균(ik, 블록), knw, EPS, IHD), np.arange(B) * 블록)
    kD, kE = C.자리로(kbf, 2)
    pknw, p원 = dv.up(knw), dv.up(np.zeros((최대길이, IHD), f32))
    pkd, pkE = dv.up(np.zeros((2, 최대블록, IHD), np.int8)), dv.up(np.zeros((최대블록, 4), np.int64))
    for a, b in ((0, 1), (1, 7), (7, 300), (300, T)):
        n = b - a
        dv.띄우기("인덱서키저장q4", (올림(n * IHD, 256), 1), 256, [P(dv.up(ik[a:b])), P(p원), I(n), I(a)])
        dv.띄우기("인덱서블록키q4", (n, 1), 128, [P(p원), P(pknw), P(pcos), P(psin), P(pkd), P(pkE), I(n), I(a), I(최대블록)])
    견주기("인덱서키저장q4", dv.down(p원, (최대길이, IHD))[:T], ik)
    kdG = dv.down(pkd, (2, 최대블록, IHD), np.int8)[:, :B]
    견주기("인덱서블록키q4 자리", kdG, np.stack([kD[0], kD[1]]).astype(np.int8))
    견주기("인덱서블록키q4 지수", dv.down(pkE, (최대블록, 4), np.int64)[:B], kE.astype(np.int64))

    # 12. QSA점수q4 — c > 한도인 행의 블록 b < c
    점수참 = C.QSA점수(iqf, kbf, IH, IHD)                                                            # [T][B]
    p점 = dv.up(np.zeros((T, 최대블록), f32))
    dv.띄우기("QSA점수q4", (올림(최대블록, 256), T), 256, [P(pqd), P(pqE), P(pkd), P(pkE), P(p점), I(T), I(0), I(최대블록), I(한도)])
    점G = dv.down(p점, (T, 최대블록))
    c = (위치 + 1) // 블록
    행들 = np.nonzero(c > 한도)[0]
    견주기("QSA점수q4", np.concatenate([점G[t, :c[t]] for t in 행들]), np.concatenate([점수참[t, :c[t]] for t in 행들]))

    # 13. QSA고르기q4 — GPU 점수로, 그리고 같은 값이 많은 점수(값 여섯 가지)로
    def 비트풀기(sel):
        b = ((sel[:, :, None] >> np.arange(64)) & 1).astype(bool).reshape(sel.shape[0], -1)        # [행][블록]
        키 = np.repeat(b, 블록, 1)[:, :T]
        return 키 & (np.arange(T)[None, :] <= 위치[:, None])

    for 이름, 점 in (("GPU 점수", 점G), ("같은 값이 많은 점수", np.floor(rng.uniform(0, 6, (T, 최대블록))).astype(f32) * f32(0.5))):
        p점2, p선 = dv.up(점), dv.up(np.zeros((T, 선택폭), np.int64))
        dv.띄우기("QSA고르기q4", (T, 1), 256, [P(p점2), P(p선), I(T), I(0), I(최대블록), I(선택폭), I(한도)])
        기대 = C.QSA고르기(점[:, :max(B, 1)], 위치, T, 블록, 예산)
        견주기(f"QSA고르기q4({이름})", 비트풀기(dv.down(p선, (T, 선택폭), np.int64)), 기대)
    p선 = dv.up(np.zeros((T, 선택폭), np.int64))
    dv.띄우기("QSA고르기q4", (T, 1), 256, [P(p점), P(p선), I(T), I(0), I(최대블록), I(선택폭), I(한도)])
    선G = dv.down(p선, (T, 선택폭), np.int64)
    선택 = C.QSA고르기(점수참, 위치, T, 블록, 예산)

    # 14. 고른 블록만 보는 어텐션 — 헤드 256(질의 2 · KV 1): 프롬프트(어텐션선택q4 — 문턱 0 이라 모든 행)와 생성 걸음(조각선택q4 → 조각묶음256 →
    #     접기256 — 행 하나)
    H, HKV, HD = 2, 1, 256
    폭 = H * 512 + HKV * 512
    qkv = (rng.normal(0, 1, (T, 폭)) * 10.0 ** rng.uniform(-0.5, 0.5, (1, 폭))).astype(f32)
    qw, kw = (1 + 0.1 * rng.normal(0, 1, HD)).astype(f32), (1 + 0.1 * rng.normal(0, 1, HD)).astype(f32)
    qn = qkv.copy()
    for a in range(H):
        qn[:, a * 512:a * 512 + HD] = C.머리정규화(qkv[:, a * 512:a * 512 + HD], qw, EPS, HD)
    kb0 = H * 512
    qn[:, kb0:kb0 + HKV * HD] = C.머리정규화(qkv[:, kb0:kb0 + HKV * HD], kw, EPS, HD)
    qh = [돌(qn[:, a * 512:a * 512 + HD], 위치) for a in range(H)]
    kh = [돌(qn[:, kb0 + a * HD:kb0 + (a + 1) * HD], 위치) for a in range(HKV)]
    vh = [np.ascontiguousarray(qn[:, kb0 + HKV * HD + a * HD:kb0 + HKV * HD + (a + 1) * HD]) for a in range(HKV)]
    o참 = np.concatenate([C.어텐션(qh[a], kh[a // (H // HKV)], vh[a // (H // HKV)], 눈금=f32(0.0625), 선택=선택) for a in range(H)], 1)
    pq, pqw, pkw = dv.up(qkv), dv.up(qw), dv.up(kw)
    pad, paE = dv.up(np.zeros((2, T, H * HD), np.int8)), dv.up(np.zeros((T, H * 8), np.int64))
    pkc, pkcE = dv.up(np.zeros((2, HKV, 최대길이, HD), np.int8)), dv.up(np.zeros((HKV, 최대길이, 8), np.int64))
    pvc, pvcE = dv.up(np.zeros((2, HKV, 최대길이, HD), np.int8)), dv.up(np.zeros((HKV, 최대길이, 8), np.int64))
    dv.띄우기("머리정규화256", (올림(T * (H + HKV), 4), 1), 128, [P(pq), P(pqw), P(pkw), I(T), I(H), I(HKV), I(폭)])
    dv.띄우기("RoPEKV정수로256", (올림((H + 2 * HKV) * 8, 32), T), 256,
              [P(pq), P(pad), P(paE), P(pkc), P(pkcE), P(pvc), P(pvcE), P(pcos), P(psin), I(T), I(H), I(HKV), I(폭), I(0), I(최대길이)])
    p선G = dv.up(선G)
    po = dv.up(np.zeros((T, H * HD), f32))
    dv.띄우기("어텐션선택q4", (H, T), 256, [P(pad), P(paE), P(pkc), P(pkcE), P(pvc), P(pvcE), P(po), P(p선G), I(T), I(H), I(HKV), I(0),
                                         I(최대길이), I(선택폭), I(0)])
    견주기("어텐션선택q4(프롬프트 — 모든 행)", dv.down(po, (T, H * HD)), o참)
    adG = dv.down(pad, (2, T, H * HD), np.int8)
    aEG = dv.down(paE, (T, H * 8), np.int64)
    조각수, 묶음수 = 최대길이 // 64, 최대길이 // 1024
    p조, p묶, po1 = dv.up(np.zeros((H, 조각수, 260), f32)), dv.up(np.zeros((H, 묶음수, 260), f32)), dv.up(np.zeros(H * HD, f32))
    얻음, 기대1 = [], []
    for p in sorted({x for x in (0, 1, 예산 + 2, 예산 + 3, 예산 + 4, 63, 64, 300, 1023, 1024, 1100, T - 1) if 0 <= x < T}):
        dv.띄우기("조각선택q4", (H * 64, 1), 256, [P(dv.up(np.ascontiguousarray(adG[:, p:p + 1]))), P(dv.up(aEG[p:p + 1])), P(pkc), P(pkcE),
                                                 P(pvc), P(pvcE), P(p조), P(dv.up(선G[p:p + 1])), I(1), I(H), I(HKV), I(p), I(최대길이),
                                                 I(선택폭)])
        dv.띄우기("조각묶음256", (H * 묶음수, 1), 256, [P(p조), P(p묶), I(1), I(H), I(p), I(최대길이)])
        dv.띄우기("접기256", (H, 1), 256, [P(p묶), P(po1), I(1), I(H), I(p), I(최대길이)])
        얻음.append(dv.down(po1, (H * HD,)))
        기대1.append(o참[p])
    견주기("조각선택q4 → 조각묶음256 → 접기256(생성 걸음 — 위치 여럿)", np.stack(얻음), np.stack(기대1))


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ptx, 출력 = sys.argv[1], sys.argv[2]
    인자 = lambda 이름, d: sys.argv[sys.argv.index(이름) + 1] if 이름 in sys.argv else d    # noqa: E731
    D = int(인자("--너비", 256))
    M = int(인자("--행", 37))
    H = 4 * D
    랭크 = 256
    dv = 장치(ptx)
    rng = np.random.default_rng(5)
    결과 = {}

    def P(x):
        return (True, x)

    def I(x):
        return (False, int(x))

    def 견주기(이름, a, b):
        n = 다른칸(a, b)
        결과[이름] = n
        print(f"{이름}: 다른 칸 {n} / {np.asarray(a).size}", flush=True)

    # 1. 흐름정규화q4
    x = (rng.normal(0, 1, (M, H)) * rng.uniform(0.1, 30, (M, 1))).astype(f32)
    w = (1 + 0.1 * rng.normal(0, 1, H)).astype(f32)
    px, pw, po = dv.up(x), dv.up(w), dv.up(np.zeros((M, H), f32))
    dv.띄우기("흐름정규화q4", (M * 4, 1), 256, [P(px), P(pw), P(po)])
    견주기("흐름정규화q4", dv.down(po, (M, H)), C.흐름정규화(x, w, 4, EPS))

    # 2. HC가운데q4 · 3. HC섞기q4
    for z폭 in (랭크 + 4, 랭크):
        z = rng.normal(0, 3, (M, z폭)).astype(f32)
        pz, plo = dv.up(z), dv.up(np.zeros((M, 랭크), f32))
        dv.띄우기("HC가운데q4", (올림(M * 랭크, 256), 1), 256, [P(pz), P(plo), I(M), I(랭크), I(z폭)])
        견주기(f"HC가운데q4(z폭 {z폭})", dv.down(plo, (M, 랭크)), C.실루(C.곱(np.ascontiguousarray(z[:, :랭크]), f32(0.25))))
        n = rng.normal(0, 1, (M, H)).astype(f32)
        u = rng.normal(0, 3, (M, H)).astype(f32)
        주입 = 1 if z폭 == 랭크 + 4 else 0
        pn, pu = dv.up(n), dv.up(u)
        ph, pwt, py = dv.up(np.zeros((M, D), f32)), dv.up(np.full((M, 4), 7, f32)), dv.up(np.ones((M, D), f32))
        dv.띄우기("HC섞기q4", (올림(M * D, 256), 1), 256, [P(pn), P(pu), P(pz), P(ph), P(pwt), P(py), I(M), I(랭크), I(z폭), I(주입)])
        견주기(f"HC섞기q4 섞기(주입 {주입})", dv.down(ph, (M, D)), C.흐름섞기(n, C.시그모이드(u), 4))
        if 주입:
            견주기("HC섞기q4 주입 무게", dv.down(pwt, (M, 4)), C.흐름주입무게(np.ascontiguousarray(z[:, 랭크:랭크 + 4]), 4))
        견주기(f"HC섞기q4 y = 0(주입 {주입})", dv.down(py, (M, D)), np.zeros((M, D), f32))

    # 4. HC주입q4 · 흐름펼치기q4
    x = rng.normal(0, 1, (M, H)).astype(f32)
    y = rng.normal(0, 1, (M, D)).astype(f32)
    wt = rng.uniform(0, 2, (M, 4)).astype(f32)
    px, py, pwt = dv.up(x), dv.up(y), dv.up(wt)
    dv.띄우기("HC주입q4", (올림(M * H, 256), 1), 256, [P(px), P(py), P(pwt), I(M)])
    견주기("HC주입q4", dv.down(px, (M, H)), C.흐름더하기(x, y, wt, 4))
    pe, px2 = dv.up(y), dv.up(np.zeros((M, H), f32))
    dv.띄우기("흐름펼치기q4", (올림(M * H, 256), 1), 256, [P(pe), P(px2), I(M)])
    견주기("흐름펼치기q4", dv.down(px2, (M, H)), np.tile(y, (1, 4)))

    # 5. 엔그램모으기q4 · 엔그램역사q4 — 헤드 = D / 128(차수 3 · 헤드당 = 헤드 / 2), 덩이 셋으로 역사를 잇는다
    헤드 = D // 128
    헤드당 = 헤드 // 2
    V, eos = 5000, 4999
    크기 = [101, 103, 107, 109, 113, 127, 131, 137, 139, 149, 151, 157, 163, 167, 173, 179][:헤드]
    시작 = np.concatenate([[0], np.cumsum(크기)[:-1]]).astype(np.int64)
    곱수 = [23703573157769, 20109073645365, 8052911324071]
    표바이트, 표값 = Q5_0행(rng, int(sum(크기)) + 3)
    T = 29
    토큰 = rng.integers(0, V - 1, T).astype(np.int64)
    토큰[[0, 5, 6, 14, 22]] = eos
    행, _ = C.엔그램행(토큰, [eos, eos], 곱수, 시작, 크기, eos, 헤드당)
    기대 = np.concatenate([표값[행[t]].reshape(-1) for t in range(T)]).reshape(T, 헤드 * 128)
    p표 = dv.up(np.frombuffer(표바이트, np.uint8))
    p곱 = dv.up(np.array(곱수 + list(크기) + list(시작), np.int64))
    p역사 = dv.up(np.zeros(2, np.int64))
    얻음 = []
    for a, b in ((0, 1), (1, 3), (3, T)):
        pt = dv.up(토큰[a:b])
        pe = dv.up(np.zeros((b - a, 헤드 * 128), f32))
        dv.띄우기("엔그램모으기q4", (올림((b - a) * 헤드 * 128, 256), 1), 256,
                  [P(pt), P(p역사), P(p표), P(p곱), P(pe), I(b - a), I(헤드), I(헤드당), I(eos)])
        dv.띄우기("엔그램역사q4", (1, 1), 32, [P(pt), P(p역사), I(b - a)])
        얻음.append(dv.down(pe, (b - a, 헤드 * 128)))
    견주기("엔그램모으기q4(덩이 1 · 2 · 26)", np.concatenate(얻음), 기대)
    견주기("엔그램역사q4", dv.down(p역사, (2,), np.int64), 토큰[-2:] + 1)

    # 6. PLE게이트q4 — 행 0 은 z = 0(키 0), 행 1 은 아주 작은 z
    키 = rng.normal(0, 1, (M, H)).astype(f32)
    물음 = rng.normal(0, 1, (M, H)).astype(f32)
    키[0] = 0
    키[1] *= f32(1e-9)
    값 = rng.normal(0, 1, (M, D)).astype(f32)
    pk, pq, pv, pvv = dv.up(키), dv.up(물음), dv.up(값), dv.up(np.zeros((M, H), f32))
    dv.띄우기("PLE게이트q4", (M * 4, 1), 256, [P(pk), P(pq), P(pv), P(pvv)])
    게 = C.PLE게이트(키, 물음, 4)
    견주기("PLE게이트q4", dv.down(pvv, (M, H)), np.concatenate([C.곱(np.broadcast_to(게[:, s:s + 1], 값.shape), 값) for s in range(4)], 1))

    # 7. PLE합성곱q4 · 상태 — 덩이 넷
    T2 = 20
    r = rng.normal(0, 1, (T2, H)).astype(f32)
    cw = rng.normal(0, 0.5, (H, 4)).astype(f32)
    기대u, 기대상태 = C.팽창합성곱(r, cw, 3)
    기대u = C.실루(기대u)
    pcw, p상태 = dv.up(cw), dv.up(np.zeros((9, H), f32))
    얻음 = []
    for a, b in ((0, 1), (1, 3), (3, 16), (16, T2)):
        pr, pu = dv.up(r[a:b]), dv.up(np.zeros((b - a, H), f32))
        dv.띄우기("PLE합성곱q4", (올림((b - a) * H, 256), 1), 256, [P(pr), P(pcw), P(p상태), P(pu), I(b - a), I(H)])
        dv.띄우기("PLE합성곱상태q4", (올림(H, 256), 1), 256, [P(pr), P(p상태), I(b - a), I(H)])
        얻음.append(dv.down(pu, (b - a, H)))
    견주기("PLE합성곱q4(덩이 1 · 2 · 13 · 4)", np.concatenate(얻음), 기대u)
    견주기("PLE합성곱상태q4", dv.down(p상태, (9, H)), 기대상태)

    # 8. PLE더하기q4
    x = rng.normal(0, 1, (M, H)).astype(f32)
    v = rng.normal(0, 1, (M, H)).astype(f32)
    u = rng.normal(0, 1, (M, H)).astype(f32)
    px, pv, pu = dv.up(x), dv.up(v), dv.up(u)
    dv.띄우기("PLE더하기q4", (올림(M * H, 256), 1), 256, [P(px), P(pv), P(pu), I(M * H)])
    견주기("PLE더하기q4", dv.down(px, (M, H)), C.더(x, C.더(v, u)))

    # 9. GDN출력시그q4 — v 헤드 4
    Hv = 4
    o = rng.normal(0, 1, (M, Hv * 128)).astype(f32)
    z = rng.normal(0, 2, (M, Hv * 128)).astype(f32)
    nw = (1 + 0.1 * rng.normal(0, 1, 128)).astype(f32)
    po, pz, pw, pout = dv.up(o), dv.up(z), dv.up(nw), dv.up(np.zeros((M, Hv * 128), f32))
    dv.띄우기("GDN출력시그q4", (올림(M * Hv, 4), 1), 128, [P(po), P(pz), P(pw), P(pout), I(M), I(Hv)])
    견주기("GDN출력시그q4", dv.down(pout, (M, Hv * 128)), C.곱(C.머리정규화(o, nw, EPS, 128), C.시그모이드(z)))

    QSA(dv, rng, 견주기, int(인자("--QSA행", 1200)), int(인자("--예산", 64)))

    모두 = all(n == 0 for n in 결과.values())
    json.dump({"ptx": os.path.basename(ptx), "너비": D, "행": M, "다른 칸": 결과, "모두 0": 모두}, open(출력, "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print("모두 0:", 모두)


if __name__ == "__main__":
    main()
