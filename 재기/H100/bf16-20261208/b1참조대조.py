#!/usr/bin/env python3
"""BF16 행렬곱 B1 — 계약 1.4 의 CPU 참조(계약/정수계약.py 의 텐서곱합)를 하드웨어 출력과 비트로 견준다(문서/BF16행렬곱.md 'B1 — 판단 기준').

  python -I -X utf8 b1참조대조.py <B0 의 b0.npz> <RTX 4070 Ti 의 mma_out.bin> <결과.json> [--경우 <시험/bf16텐서경우.json 로 쓸 경로>]

  계열 H 대 H100(B0 — bf16비트.py gpu 의 출력): (가) mma.sync 한 번 · (나) wgmma m64n64k16 한 번 · (라) 깊이 4,096 의 사슬
  계열 A 대 RTX 4070 Ti(llama.cpp 재현의 타당성 시험 2026-11-04 — mma_check.cu 의 m16n8k16.f32.bf16.bf16.f32 기록): 입력에 NaN · 무한이 없는 것
  두 계열이 같은 입력에서 다른가(기록)
--경우: 계열마다 넷(문제 하나 = A [16][16] · B [16][8] bf16 비트, C · D [16][8] fp32 비트 — 16 진 글)을 계약 자체 시험의 경우 파일로.
"""
import argparse
import json
import os
import sys
import time

import numpy as np

뿌리 = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
sys.path.insert(0, os.path.join(뿌리, "계약"))
import 정수계약 as C        # noqa: E402

f32 = np.float32


def 다른(a, b):
    return int(np.count_nonzero(np.asarray(a, f32).view(np.uint32) != np.asarray(b, f32).view(np.uint32)))


def 한번(A, B, Cm, 계열, 청크):
    """A [T][M][16] · B [T][16][N] bf16 비트, Cm [T][M][N] fp32 → 텐서곱합 [T][M][N] (청크마다)."""
    out = []
    for i in range(0, A.shape[0], 청크):
        a, b = A[i:i + 청크], B[i:i + 청크]
        T, M, _ = a.shape
        N = b.shape[2]
        av = np.broadcast_to(a[:, :, None, :], (T, M, N, 16))
        bv = np.broadcast_to(b.transpose(0, 2, 1)[:, None, :, :], (T, M, N, 16))
        out.append(C.텐서곱합(av, bv, Cm[i:i + 청크], 계열))
    return np.concatenate(out)


def 라마덤프(경로):
    """mma_check.cu 의 기록: kind(u8) mode(u8) A[256 u16] B[128 u16](n×k) C[128] D[128] — kind 2 = f32.bf16.bf16.f32(C · D u32)."""
    d = open(경로, "rb").read()
    p = 0
    A, B, Cm, D, 모드 = [], [], [], [], []
    while p < len(d):
        kind, mode = d[p], d[p + 1]
        p += 2
        a = np.frombuffer(d, np.uint16, 256, p).reshape(16, 16)
        p += 512
        b = np.frombuffer(d, np.uint16, 128, p).reshape(8, 16)
        p += 256
        n = 2 if kind == 1 else 4
        c = np.frombuffer(d, np.uint16 if kind == 1 else np.uint32, 128, p).reshape(16, 8)
        p += 128 * n
        dd = np.frombuffer(d, np.uint16 if kind == 1 else np.uint32, 128, p).reshape(16, 8)
        p += 128 * n
        if kind == 2:
            A.append(a)
            B.append(b.T.copy())                                   # [k][n]
            Cm.append(c.view(f32))
            D.append(dd.view(f32))
            모드.append(mode)
    return np.stack(A), np.stack(B), np.stack(Cm), np.stack(D), np.array(모드)


def 유한(A, B, Cm):
    """문제마다 입력에 NaN · 무한이 없는가 — bf16 · fp32 의 지수가 모두 1 이 아닌 것."""
    ab = lambda u: ((u >> 7) & 0xFF) == 0xFF                                       # noqa: E731
    return ~(ab(A).any((1, 2)) | ab(B).any((1, 2)) | (((Cm.view(np.uint32) >> 23) & 0xFF) == 0xFF).any((1, 2)))


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("b0")
    ap.add_argument("라마")
    ap.add_argument("출력")
    ap.add_argument("--경우", default="")
    a = ap.parse_args()
    t0 = time.time()
    z = np.load(a.b0)
    A1, B1, C1, D1 = (z[k] for k in ("A1", "B1", "C1", "D1"))
    A2, B2, C2, D2 = (z[k] for k in ("A2", "B2", "C2", "D2"))
    A4, B4, D4 = (z[k] for k in ("A4", "B4", "D4"))
    결과 = {"정수계약 텐서곱합 대 하드웨어": {}}
    H1 = 한번(A1, B1, C1, "H", 512)
    H2 = 한번(A2, B2, C2, "H", 16)
    d = np.zeros((A4.shape[0], 16, 8), f32)
    for s in range(A4.shape[1]):
        d = 한번(A4[:, s], B4[:, s], d, "H", 64)
    결과["정수계약 텐서곱합 대 하드웨어"]["H — H100 (가) mma.sync 한 번"] = {"출력": int(H1.size), "다른 비트": 다른(H1, D1)}
    결과["정수계약 텐서곱합 대 하드웨어"]["H — H100 (나) wgmma 한 번"] = {"출력": int(H2.size), "다른 비트": 다른(H2, D2)}
    결과["정수계약 텐서곱합 대 하드웨어"]["H — H100 (라) 깊이 4,096 의 사슬"] = {"출력": int(d.size), "다른 비트": 다른(d, D4)}
    LA, LB, LC, LD, 모드 = 라마덤프(a.라마)
    좋 = 유한(LA, LB, LC)
    A_ = 한번(LA[좋], LB[좋], LC[좋], "A", 512)
    결과["정수계약 텐서곱합 대 하드웨어"]["A — RTX 4070 Ti m16n8k16 bf16(입력이 유한한 것)"] = {
        "문제": int(좋.sum()), "그 가운데 무작위 비트": int((모드[좋] == 0).sum()), "그 가운데 정규 분포 값": int((모드[좋] == 1).sum()),
        "뺀 문제(NaN · 무한 입력)": int((~좋).sum()), "출력": int(A_.size), "다른 비트": 다른(A_, LD[좋])}
    # 두 계열이 같은 입력에서 다른가(기록)
    HA1 = 한번(A1, B1, C1, "A", 512)
    AH = 한번(LA[좋], LB[좋], LC[좋], "H", 512)
    결과["두 계열의 차(같은 입력)"] = {"H100 의 (가) 입력을 A 로": {"출력": int(HA1.size), "다른 비트": 다른(HA1, H1)},
                                "4070 Ti 의 입력을 H 로": {"출력": int(AH.size), "다른 비트": 다른(AH, A_)}}
    결과["판정"] = {"1 (계열 H = H100)": all(v["다른 비트"] == 0 for k, v in 결과["정수계약 텐서곱합 대 하드웨어"].items() if k.startswith("H")),
                 "2 (계열 A = 4070 Ti)": 결과["정수계약 텐서곱합 대 하드웨어"]["A — RTX 4070 Ti m16n8k16 bf16(입력이 유한한 것)"]["다른 비트"] == 0}
    결과["초"] = round(time.time() - t0, 1)
    if a.경우:
        def 글(x, 폭):
            return " ".join(f"{int(v):0{폭}x}" for v in np.asarray(x).reshape(-1))
        경우 = []
        for t in (0, 3, 5, 2):                                     # 넓음 · 상쇄 · c 가 0 · −0 · 작음 · 특수(bf16비트.py 의 종류 t % 6)
            경우.append({"계열": "H", "출처": f"H100 NVL MIG 3g.47gb mma.sync m16n8k16 bf16 (B0 (가) 문제 {t})",
                       "A": 글(A1[t], 4), "B": 글(B1[t], 4), "C": 글(C1[t].view(np.uint32), 8), "D": 글(D1[t].view(np.uint32), 8)})
        idx = np.nonzero(좋)[0]
        고른 = [i for i in idx if 모드[i] == 1][:2] + [i for i in idx if 모드[i] == 0][:2]
        for i in 고른:
            경우.append({"계열": "A", "출처": f"RTX 4070 Ti mma.sync m16n8k16 bf16 (llama.cpp 재현 mma_check 의 bf16 기록 {int(i)}, "
                                           f"{'정규 분포 값' if 모드[i] == 1 else '무작위 비트'})",
                       "A": 글(LA[i], 4), "B": 글(LB[i], 4), "C": 글(LC[i].view(np.uint32), 8), "D": 글(LD[i].view(np.uint32), 8)})
        json.dump({"설명": "계약 1.4 의 CPU 참조(텐서곱합)를 하드웨어 출력과 견주는 경우 — 문제 하나 = A [16][16] · B [16 k][8 n] bf16 비트, "
                         "C · D [16][8] fp32 비트(행 우선, 16 진). 재기/H100/bf16-20261208/b1참조대조.py 가 만든다.", "경우": 경우},
                  open(a.경우, "w", encoding="utf-8", newline="\n"), ensure_ascii=False, indent=1)
        결과["경우 파일"] = {"문제": len(경우)}
    print(json.dumps(결과, ensure_ascii=False, indent=1), flush=True)
    json.dump(결과, open(a.출력, "w", encoding="utf-8"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
