#!/usr/bin/env python3
"""IQ1_S · IQ1_M의 번호, 격자 이동, 16칸 또는 32칸별 척도와 자리 내적을 검사한다."""

import hashlib
from pathlib import Path
import struct
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "계약"))
import gguf읽기 as G
import 정수계약 as C


def 검사(t, raw):
    N, S, B = raw.shape
    assert G.블록[t] == (256, B)
    K = S * 256
    형식, q, a, b = w = C.풀기K(t, raw, N, K)
    assert 형식 == G.이름[t] and b is None and a.dtype == np.float32
    원본 = np.empty((N, K), np.float32)
    for n in range(N):
        for s in range(S):
            블록 = raw[n, s].tobytes()
            if t == G.IQ1_S:
                d, = struct.unpack_from("<e", 블록)
            else:
                낱말 = struct.unpack_from("<4H", 블록, 48)
                비트 = sum((v >> 12) << (4 * i) for i, v in enumerate(낱말))
                d, = struct.unpack("<e", struct.pack("<H", 비트))
            for j in range(32):
                if t == G.IQ1_S:
                    h, = struct.unpack_from("<H", 블록, 34 + 2 * (j // 4))
                    번호 = 블록[2 + j] + 256 * ((h >> (3 * (j % 4))) & 7)
                    음수 = h >> 15
                    척 = (h >> 12) & 7
                    칸 = 8 * s + j // 4
                else:
                    h = 블록[32 + j // 2] >> (4 * (j % 2))
                    번호 = 블록[j] + 256 * (h & 7)
                    음수 = (h >> 3) & 1
                    척 = (낱말[j // 8] >> (3 * ((j // 2) % 4))) & 7
                    칸 = 16 * s + j // 2
                assert a[n, 칸] == d * (2 * 척 + 1) / 8
                for k in range(8):
                    i = s * 256 + j * 8 + k
                    v = int(C._IQ1표[번호, k]) + (-0.125 if 음수 else 0.125)
                    assert int(q[n, i]) == v * 8
                    원본[n, i] = d * (2 * 척 + 1) * v
    np.testing.assert_array_equal(C.임베딩K(w, np.arange(N)), 원본)
    위치 = np.arange(0, K, 16) + np.arange(K // 16) % 16
    x = np.eye(K, dtype=np.float32)[위치]
    for 자리 in (1, 2):
        for 곱 in (C.행렬곱K, C.행렬곱K블라스):
            np.testing.assert_array_equal(곱(x, w, np.zeros(N, np.float32), 자리수=자리), 원본[:, 위치].T)
    print(f"통과  {형식} 정수 {q.size}개 · 척도 {a.size}개")


if __name__ == "__main__":
    assert hashlib.sha256(C._IQ1표.tobytes()).hexdigest() == "07540ffc1aeaf6ad4d97e96b0fcc765aae39671d4ae4a27bbd0e796fde167c6a"
    for t in (G.IQ1_S, G.IQ1_M):
        # 모든 격자 번호를 양쪽 이동으로 한 번씩 읽는다.
        raw = np.random.default_rng(t).integers(0, 256, (64, 2, G.블록[t][1]), dtype=np.uint8)
        번호 = np.arange(4096).reshape(64, 2, 32)
        d = np.array([1, 0.125], dtype="<f2")
        위 = (번호[..., :1] // 256).astype(np.uint16)
        if t == G.IQ1_S:
            raw[..., :2] = d.view(np.uint8).reshape(2, 2)
            raw[..., 2:34] = 번호 % 256
            h = raw[..., 34:].view("<u2")
            h[:] = (h & 0x7000) | ((위 & 7) * 585) | ((위 >> 3) << 15)
        else:
            raw[..., :32] = 번호 % 256
            raw[..., 32:48] = 위 * 17
            h = raw[..., 48:].view("<u2")
            for i in range(4):
                h[..., i] = (h[..., i] & 4095) | (((d.view("<u2") >> (4 * i)) & 15) << 12)
        검사(t, raw)
        x = np.random.default_rng(t).standard_normal((5, 512)).astype(np.float32)
        w = C.풀기K(t, raw, 64, 512)
        b = np.arange(64, dtype=np.float32)
        np.testing.assert_array_equal(C.행렬곱K(x, w, b).view("u4"), C.행렬곱K블라스(x, w, b).view("u4"))
    for 이름 in sys.argv[1:]:
        g = G.GGUF(이름)
        확인 = False
        for t in (G.IQ1_S, G.IQ1_M):
            자료 = [g.원(n)[2].reshape(-1, G.블록[t][1])[[0, -1]] for n, (f, _, _) in g.tensors.items() if t == f]
            if 자료:
                검사(t, np.stack(자료))
                확인 = True
        assert 확인, 이름
