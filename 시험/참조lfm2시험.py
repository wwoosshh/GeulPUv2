"""LFM2의 인과 이력과 요청 분리 검사. 실제 모델 파일은 필요 없다."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import 참조lfm2 as R  # noqa: E402

GR = R.GR
f32 = np.float32


def 작은모델():
    """합성곱 한 층과 GQA 한 층. Q8_0 블록과 F32 가중치를 메모리 안에 만든다."""
    g = GR.GGUF.__new__(GR.GGUF)
    g.meta = {"general.architecture": "lfm2", "lfm2.embedding_length": 128,
              "lfm2.feed_forward_length": 256, "lfm2.attention.head_count": 2,
              "lfm2.attention.head_count_kv": [0, 1], "lfm2.vocab_size": 32, "lfm2.block_count": 2,
              "lfm2.shortconv.l_cache": 3, "lfm2.rope.freq_base": 1e6,
              "lfm2.attention.layer_norm_rms_epsilon": 1e-5}
    g.data0, g.tensors, g.b = 0, {}, bytearray()
    rng = np.random.default_rng(902)

    def add(name, *shape):
        fp = len(shape) == 1 or shape[0] == 3
        g.tensors[name + ".weight"] = (GR.F32 if fp else GR.Q8_0, shape, len(g.b))
        if fp:
            g.b.extend(rng.uniform(0.5, 1.5, shape).astype("<f4").tobytes())
        else:
            raw = rng.integers(-32, 33, (np.prod(shape) // 32, 34), dtype=np.int8)
            raw[:, :2] = np.array([1/256], "<f2").view(np.int8)
            g.b.extend(raw.tobytes())

    add("token_embd", 128, 32)
    add("token_embd_norm", 128)
    for p in ("blk.0.", "blk.1."):
        add(p + "attn_norm", 128)
        add(p + "ffn_norm", 128)
        add(p + "ffn_gate", 128, 256)
        add(p + "ffn_up", 128, 256)
        add(p + "ffn_down", 256, 128)
    add("blk.0.shortconv.conv", 3, 128)
    add("blk.0.shortconv.in_proj", 128, 384)
    add("blk.0.shortconv.out_proj", 128, 128)
    for a in ("q", "k"):
        add("blk.1.attn_" + a + "_norm", 64)
    for a in ("q", "k", "v", "output"):
        add("blk.1.attn_" + a, 128, 64 if a in ("k", "v") else 128)
    return g


class LFM2시험(unittest.TestCase):
    def test_탭과곱순서(self):
        u = np.array([[2, 5, 3], [1, 3, 2], [-1, 2, 4], [3, -2, 1]], f32)
        y, state = R.합성곱(u, [[7, 2, -1]])
        np.testing.assert_array_equal(y[:, 0], [-30, 30, 100, -6])
        np.testing.assert_array_equal(state[:, 0], [-4, 3])

    def test_토큰분할(self):
        rng = np.random.default_rng(234)
        u = rng.normal(size=(19, 39)).astype(f32)
        w = rng.normal(size=(13, 3)).astype(f32)
        y, state = R.합성곱(u, w)
        for cuts in ([1, 3, 4, 14, 18], range(1, len(u))):
            out, s = [], None
            for chunk in np.split(u, cuts):
                z, s = R.합성곱(chunk, w, s)
                out.append(z)
            np.testing.assert_array_equal(np.concatenate(out).view("u4"), y.view("u4"))
            np.testing.assert_array_equal(s.view("u4"), state.view("u4"))

    def test_두층요청분리(self):
        g = 작은모델()
        a, b = [1, 2, 3, 4], [5, 6, 7]
        y, pos = R.앞으로(g, [a, b, a], False)
        np.testing.assert_array_equal(pos, [0, 4, 7, 11])
        self.assertTrue(np.isfinite(y).all() and np.any(y))
        for start, ids in [(0, a), (4, b), (7, a)]:
            r, _ = R.앞으로(g, [ids], False)
            np.testing.assert_array_equal(r.view("u4"), y[start:start + len(ids)].view("u4"))
        prefix, _ = R.앞으로(g, [a[:2]], False)
        np.testing.assert_array_equal(prefix.view("u4"), y[:2].view("u4"))

    def test_잘못된층거부(self):
        for key, value in [("attention.head_count_kv", [1, 0]), ("attention.head_count_kv", 1),
                           ("attention.head_count_kv", [0, 3]), ("attention.head_count_kv", [0]),
                           ("shortconv.l_cache", 4), ("rope.dimension_count", 32)]:
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                g = 작은모델()
                g.meta["lfm2." + key] = value
                R.설정(g)

    def test_잘못된텐서거부(self):
        for name, dims in [("blk.0.shortconv.conv.weight", (128, 3)), ("blk.1.attn_q_norm.weight", (128,)),
                           ("output.weight", (128, 32)), ("blk.0.shortconv.in_proj.bias", (384,))]:
            with self.subTest(name=name), self.assertRaises(ValueError):
                g = 작은모델()
                g.tensors[name] = (GR.F32, dims, 0)
                R.설정(g)


if __name__ == "__main__":
    unittest.main()
