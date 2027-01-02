#!/usr/bin/env python3
"""IQ2_S · IQ2_XS · IQ2_XXS의 번호, 부호, 16칸 또는 32칸별 척도와 자리 내적을 검사한다."""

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
            d, = struct.unpack_from("<e", 블록)
            for j in range(32):
                if t == G.IQ2_XXS:
                    offset = 2 + 8 * (j // 4)
                    조합, = struct.unpack_from("<I", 블록, offset + 4)
                    척 = d * (0.5 + (조합 >> 28)) / 4
                    assert a[n, 8 * s + j // 4] == 척
                    번호 = 블록[offset + j % 4]
                    부호 = (조합 >> (7 * (j % 4))) & 127
                    부호 |= (부호.bit_count() % 2) << 7
                    표 = C._IQ2XXS표
                else:
                    척 = d * (0.5 + ((블록[-8 + j // 4] >> (4 * (j // 2 % 2))) & 15)) / 4
                    assert a[n, 16 * s + j // 2] == 척
                if t == G.IQ2_XS:
                    부호, 번호 = divmod(struct.unpack_from("<H", 블록, 2 + j * 2)[0], 512)
                    부호 |= (sum((부호 >> k) & 1 for k in range(7)) % 2) << 7
                    표 = C._IQ2XS표
                elif t == G.IQ2_S:
                    부호 = 블록[34 + j]
                    번호 = 블록[2 + j] + 256 * ((블록[66 + j // 4] >> (2 * (j % 4))) & 3)
                    표 = C._IQ2S표
                for k in range(8):
                    i = s * 256 + j * 8 + k
                    정수 = int(표[번호, k]) * (-1 if 부호 & (1 << k) else 1)
                    assert int(q[n, i]) == 정수
                    원본[n, i] = 척 * 정수
    np.testing.assert_array_equal(C.임베딩K(w, np.arange(N)), 원본)
    위치 = np.arange(0, K, 16) + np.arange(K // 16) % 16
    x = np.eye(K, dtype=np.float32)[위치]
    for 자리 in (1, 2):
        for 곱 in (C.행렬곱K, C.행렬곱K블라스):
            np.testing.assert_array_equal(곱(x, w, np.zeros(N, np.float32), 자리수=자리), 원본[:, 위치].T)
    print(f"통과  {형식} 정수 {q.size}개 · 척도 {a.size}개")


if __name__ == "__main__":
    # llama.cpp b12662의 격자를 각각 대조한다.
    assert hashlib.sha256(C._IQ2XXS표.tobytes()).hexdigest() == "05826b5d3e472a3a78f196be62ac78acf81df0f909626e12ab9fa2a5d490dd54"
    assert int(C._IQ2XXS표.sum(axis=1).max()) == 203
    assert hashlib.sha256(C._IQ2S표.tobytes()).hexdigest() == "e1aa1473412b0552c2174c30ef22ab4073f6a181b85a17056e8249bd2932fd88"
    assert hashlib.sha256(C._IQ2XS표.tobytes()).hexdigest() == "06e47aaca60b4dc1d9b5a3f34540437058a6b142b4d7a59d5ded769b4d1bf1de"
    for t in (G.IQ2_S, G.IQ2_XS, G.IQ2_XXS):
        raw = np.random.default_rng(t).integers(0, 256, (16, 2, G.블록[t][1]), dtype=np.uint8)
        raw[:, :, :2] = np.array([1, 0.125], dtype="<f2").view(np.uint8).reshape(2, 2)
        번호 = np.arange(1024).reshape(16, 2, 32)
        if t == G.IQ2_XXS:
            raw[:, :, 2:].reshape(16, 2, 8, 8)[..., :4] = (번호 % 256).reshape(16, 2, 8, 4)
        elif t == G.IQ2_S:
            raw[:, :, 2:34] = 번호 % 256
            raw[:, :, 66:74] = (번호[:, :, :1] // 256) * 85
        else:
            raw[:, :, 2:66] = ((번호 % 512) + (번호 % 128) * 512).astype("<u2").view(np.uint8)
        검사(t, raw)
    for 이름 in sys.argv[1:]:
        g = G.GGUF(이름)
        확인 = False
        for t in (G.IQ2_S, G.IQ2_XS, G.IQ2_XXS):
            자료 = [g.원(n)[2].reshape(-1, G.블록[t][1])[[0, -1]] for n, (f, _, _) in g.tensors.items() if t == f]
            if 자료:
                검사(t, np.stack(자료))
                확인 = True
        assert 확인, 이름
