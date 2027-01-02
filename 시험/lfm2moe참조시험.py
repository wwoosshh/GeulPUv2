"""LFM2.5 MoE의 점수 보정과 선택, 일반층과 전문가층의 전환을 작은 텐서로 검사한다."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import 참조lfm2moe as R  # noqa: E402
from 참조lfm2시험 import 작은모델  # noqa: E402

f32 = np.float32


def 작은전문가모델():
    """일반 합성곱 한 층 뒤에 어텐션과 전문가를 둔다. 전문가는 같은 행렬과 서로 다른 척을 쓴다."""
    g = 작은모델()
    p = "blk.1."
    for role in ("gate", "up", "down"):
        name = p + "ffn_" + role + ".weight"
        kind, (k, n), raw = g.원(name)
        assert kind == R.G.Q8_0
        blocks = np.tile(np.frombuffer(raw, np.uint8).copy().reshape(1, -1, 34), (32, 1, 1))
        del raw
        if role == "down":
            blocks[:, :, :2] = (np.arange(1, 33) / 8192).astype("<f2").view(np.uint8).reshape(32, 1, 2)
        del g.tensors[name]
        g.tensors[p + "ffn_" + role + "_exps.weight"] = (kind, (k, n, 32), len(g.b))
        g.b.extend(blocks.tobytes())
    g.tensors[p + "ffn_gate_inp.weight"] = (R.G.F32, (128, 32), len(g.b))
    g.b.extend(np.zeros((32, 128), "<f4").tobytes())
    g.tensors[p + "exp_probs_b.bias"] = (R.G.F32, (32,), len(g.b))
    bias = np.zeros(32, "<f4")
    bias[[1, 5, 9, 21]] = [1, 2, 3, 4]
    g.b.extend(bias.tobytes())
    return g


class 전문가시험(unittest.TestCase):
    def test_보정은선택에만(self):
        x = np.zeros((2, 32), f32)
        x[0, 9], x[1, 21] = -23, 3
        b = np.zeros(32, f32)
        b[9] = 1
        n, w = R.라우팅(x, b)
        self.assertEqual(n.tolist(), [[9, 0, 1, 2], [9, 21, 0, 1]])
        self.assertLess(w[0, 0], 1e-8)
        self.assertGreater(w[1, 1], w[1, 0])
        np.testing.assert_array_equal(w[0, 1:], f32(.5) / f32(1.500001))

    def test_작은분모와동점(self):
        x = np.full((2, 32), -30, f32)
        x[1] = 0
        n, w = R.라우팅(x, np.zeros(32, f32))
        self.assertEqual(n.tolist(), [[0, 1, 2, 3]] * 2)
        sig = R.C.시그모이드(x[:, 0])
        expected = sig / (sig * f32(4) + f32(1e-6))
        np.testing.assert_array_equal(w, np.broadcast_to(expected[:, None], w.shape))
        self.assertTrue(np.isfinite(w).all())
        self.assertLess(w[1, 0], .25)

    def test_잘못된입력(self):
        for shape, bias in [((31,), 32), ((2, 31), 32), ((2, 32), 1)]:
            with self.assertRaises(ValueError):
                R.라우팅(np.zeros(shape, f32), np.zeros(bias, f32))
        for n in (-1, 0, 3):
            with self.assertRaises(ValueError):
                R.L.혼합층(None, [[1]], ([0, 1], f32(1e-5), 1e6), 일반층=n)

    def test_전환과요청분리(self):
        g = 작은전문가모델()
        called = []

        def expert(model, name, h):
            called.append(name)
            return R.전문가(model, name, h)

        def run(batch):
            return R.L.혼합층(g, batch, ([0, 1], f32(1e-5), 5000000), False, 일반층=1, 전문가=expert)

        a, b = [1, 3, 5, 2], [5, 4]
        y, start = run([a, b, a[:2]])
        self.assertEqual(called, ["blk.1."])
        self.assertEqual(start.tolist(), [0, 4, 6, 8])
        self.assertTrue(np.isfinite(y).all())
        self.assertTrue(y.any())
        separate = np.concatenate([run([x])[0] for x in (a, b, a[:2])])
        np.testing.assert_array_equal(y.view("u4"), separate.view("u4"))
        np.testing.assert_array_equal(y[:2].view("u4"), y[-2:].view("u4"))
        offset = g.tensors["blk.1.ffn_down_exps.weight"][2]
        size = 128 * 256 // 32 * 34
        for e in (7, 21):
            i = offset + e * size
            g.b[i:i + size] = bytes(size)
            changed = run([a])[0]
            self.assertEqual(np.array_equal(y[:4].view("u4"), changed.view("u4")), e == 7)


if __name__ == "__main__":
    unittest.main()
