"""GPT-OSS 20B의 라우팅·게이트·싱크 및 선택 전문가에 대한 합성 시험."""
import math
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import 참조gptoss as R  # noqa: E402

F = np.float32


class 작은전문가:
    """치우침과 선택한 전문가의 행만 영향을 주는 폭 64의 MXFP4 자료."""

    def __init__(self):
        self.점수 = np.zeros((32, 64), F)
        self.치우침 = np.zeros(32, F)
        self.치우침[[23, 7, 16, 2]] = 4
        self.영 = np.zeros((32, 64, 2, 17), np.uint8)
        self.영[:, :, :, 0] = 127
        self.아래 = self.영.copy()

    def 풀기(self, name):
        if name == "ffn_gate_inp.weight":
            return self.점수
        if name == "ffn_gate_inp.bias":
            return self.치우침
        if name == "ffn_down_exps.bias":
            return np.repeat(np.arange(32, dtype=F)[:, None], 64, axis=1)
        if name in ("ffn_gate_exps.bias", "ffn_up_exps.bias"):
            return np.ones((32, 64), F)
        raise KeyError(name)

    def 원(self, name):
        if name == "ffn_gate_inp.weight":
            return R.GR.F32, [64, 32], self.점수.view("u1").reshape(-1)
        if name not in ("ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"):
            raise KeyError(name)
        blocks = self.아래 if name == "ffn_down_exps.weight" else self.영
        return R.GR.MXFP4, [64, 64, 32], blocks.reshape(-1)


class 시험(unittest.TestCase):
    def test_동점과_상위네개(self):
        scores = np.zeros((2, 32), F)
        scores[1, [19, 1, 4, 27]] = [4, 3, 2, 1]
        ids, w = R.고르기(scores)
        self.assertEqual(ids.tolist(), [[0, 1, 2, 3], [19, 1, 4, 27]])
        np.testing.assert_array_equal(w[0], np.full(4, 0.25, F))
        expected = np.exp(-np.arange(4, dtype=float))
        np.testing.assert_allclose(w[1], expected / expected.sum(), rtol=1e-6)

    def test_비대칭_게이트(self):
        g = np.array([-9, -7, -1, 2, 7, 9], F)
        u = np.array([-8, -7, -1, 0, 7, 8], F)
        expected = []
        for a, b in zip(g, u):
            a = min(float(a), 7)
            expected.append((1 + max(-7, min(7, float(b)))) * a / (1 + math.exp(-1.702 * a)))
        np.testing.assert_allclose(R.문(g, u), expected, rtol=3e-6, atol=1e-9)

    def test_128창과_머리별_싱크(self):
        q = np.zeros((129, 4096), F)
        k = np.zeros((129, 512), F)
        v = np.zeros_like(k)
        v[0] = np.repeat(np.arange(1, 9, dtype=F), 64)
        table = R.C.rope표(129, 150000, hd=64, 얀=(32, 4096))
        sinks = np.zeros(64, F)
        sinks[0] = 1
        for layer in (0, 1):
            out = R.어텐션(q, k, v, table, sinks, layer)
            expected = np.repeat(np.arange(1, 9), 8)
            for pos in (0, 127, 128):
                answer = expected / (pos + 1 + np.exp(sinks))
                if layer == 0 and pos == 128:
                    answer *= 0
                np.testing.assert_allclose(out[pos, ::64], answer, rtol=2e-6)

    def test_전문가_치우침과_묶음(self):
        g = 작은전문가()
        x = np.zeros((3, 64), F)
        z = R.전문가(g, "", x)
        np.testing.assert_array_equal(z, np.full_like(x, 12))
        g.아래[23, :, :, 1:] = 17
        changed = R.전문가(g, "", x)
        self.assertTrue(np.all(changed != z))
        single = R.전문가(g, "", x[:1])
        np.testing.assert_array_equal(changed.view("u4"), np.repeat(single, 3, axis=0).view("u4"))


if __name__ == "__main__":
    unittest.main()
