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
너비 D 는 모듈의 것(--너비 — 모듈을 만든 너비, 기본 256).

  python -I 시험/qwen4판.py <ptx> <출력.json> [--너비 256] [--행 37]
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

    모두 = all(n == 0 for n in 결과.values())
    json.dump({"ptx": os.path.basename(ptx), "너비": D, "행": M, "다른 칸": 결과, "모두 0": 모두}, open(출력, "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print("모두 0:", 모두)


if __name__ == "__main__":
    main()
