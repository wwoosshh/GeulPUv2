#!/usr/bin/env python3
"""선택한 전문가 한 명과 같은 가중치의 2차원 GGUF 행렬을 CPU에서 비교한다.

python -I -X utf8 시험/전문가참조시험.py
"""
from pathlib import Path
import sys
import tempfile

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import 참조gemma4 as R
import 정수계약 as C
import gguf읽기 as G
from 모델모양 import 머리텐서


def 열기(폴더, 이름, 형식, 차원, 자료):
    경로 = 폴더 / (이름 + ".gguf")
    경로.write_bytes(머리텐서([], [(이름, 차원, 형식)]) + 자료)
    return G.GGUF(경로)


def 대조(폴더, 형식, 폭):
    # 원본의 전문가 번호 0, 127과 중간 번호. 시험은 행을 줄여 둔다.
    수, 행 = 128, 3
    난수 = np.random.default_rng(436)
    if 형식 in (G.F16, G.BF16, G.F32):
        값 = 난수.standard_normal((수, 행, 폭), dtype=np.float32)
        값[0, 0] = 0
        if 형식 == G.BF16:
            자료 = (값.view("<u4") >> 16).astype("<u2")
        else:
            자료 = 값.astype("<f2" if 형식 == G.F16 else "<f4")
    else:
        칸, 바이트 = G.블록[형식]
        자료 = 난수.integers(0, 256, (수, 행, 폭 // 칸, 바이트), dtype=np.uint8)
        척도 = np.array([0.0625], dtype="<f2").view(np.uint8)
        if 형식 == G.MXFP4:
            자료[..., 0] = 난수.integers(110, 128, 자료.shape[:-1], dtype=np.uint8)
        elif 형식 == G.Q6_K:
            자료[..., -2:] = 척도
        else:
            자료[..., :2] = 척도
            if 형식 in (G.Q4_K, G.Q5_K, G.Q5_1):
                자료[..., 2:4] = 척도
    g = 열기(폴더, "experts", 형식, [폭, 행, 수], 자료.tobytes())
    입력 = 난수.standard_normal((2, 폭), dtype=np.float32)
    for e in (0, 71, 수 - 1):
        하나 = 열기(폴더, str(e), 형식, [폭, 행], 자료[e].tobytes())
        기대 = R.R7.가중(하나, str(e))
        결과 = R.가중전문가(g, "experts", e)
        assert 기대[0] == 결과[0]
        for a, b in zip(기대[1:], 결과[1:]):
            np.testing.assert_array_equal(a, b)

        def 곱(w):
            return R.R7.곱(입력, w, np.zeros(행, np.float32)).view("<u4")

        np.testing.assert_array_equal(곱(기대), 곱(결과))
    for e in (-1, 수):
        try:
            R.가중전문가(g, "experts", e)
        except ValueError:
            continue
        raise AssertionError(e)
    print(f"통과  {G.이름[형식]} · 깊이 {폭} · 전문가 3명과 범위 밖 2개")


def MXFP4대조(폴더):
    # 한 블록에서 코드 16개와 역순을 함께 읽는다. e=0과 1의 비정규수도 비트로 비교한다.
    raw = np.empty((256, 17), np.uint8)
    raw[:, 0] = np.arange(256)
    raw[:, 1:] = [i | ((15 - i) << 4) for i in range(16)]
    q, d = C.풀기MXFP4(raw, 256, 32)
    양수 = np.array([0, 1, 2, 3, 4, 6, 8, 12], np.int8)
    표 = np.r_[양수, -양수]
    기대 = np.broadcast_to(np.r_[표, 표[::-1]], q.shape)
    척도 = np.array([2.0 ** (e - 128) for e in range(256)], dtype=np.float32)
    assert d.dtype == np.float32 and q.dtype == np.int8
    np.testing.assert_array_equal(q, 기대)
    np.testing.assert_array_equal(d[:, 0].view("<u4"), 척도.view("<u4"))
    g = 열기(폴더, "mxfp4", G.MXFP4, [32, 252], raw[:252].tobytes())
    np.testing.assert_array_equal(g.풀기("mxfp4").view("<u4"), (기대[:252] * 척도[:252, None]).view("<u4"))
    print("통과  MXFP4 지수 256개 · 코드 16개 · 아래와 위 니블")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as 폴더:
        MXFP4대조(Path(폴더))
    for 형식 in (G.F16, G.BF16, G.F32, G.Q4_0, G.Q5_0, G.Q8_0, G.Q4_K, G.Q5_K, G.Q6_K, G.IQ4_XS, G.IQ3_S, G.IQ4_NL, G.Q5_1, G.MXFP4):
        for 폭 in ((704, 2816) if G.블록[형식][0] <= 32 else (2816,)):
            with tempfile.TemporaryDirectory() as 폴더:
                대조(Path(폴더), 형식, 폭)
