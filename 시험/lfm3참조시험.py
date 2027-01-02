"""LFM3의 독립 참조용 합성 시험."""
import unittest
from pathlib import Path
from types import SimpleNamespace
import sys
from unittest.mock import patch

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import 참조lfm3 as R       # noqa: E402
from 모델모양 import LFM3모형  # noqa: E402


def 모형(n=5, k=True):
    meta, a = LFM3모형(n, k)
    return SimpleNamespace(meta=meta, tensors=a, 풀기=lambda key: np.ones(a[key][1][::-1], np.float32))


class LFM3시험(unittest.TestCase):
    def test_합성곱이력과탭(self):
        rng = np.random.default_rng(104)
        x = rng.standard_normal((17, 3 * 2048), dtype=np.float32)
        w = rng.standard_normal((2048, 7), dtype=np.float32)
        한번, 끝 = R.합성곱(x, w)
        for i in range(1, len(x)):
            앞, s = R.합성곱(x[:i], w)
            뒤, u = R.합성곱(x[i:], w, s)
            np.testing.assert_array_equal(np.concatenate([앞, 뒤]).view("u4"), 한번.view("u4"))
            np.testing.assert_array_equal(u.view("u4"), 끝.view("u4"))
        b, c, z = np.split(x, 3, axis=1)
        bx = R.C.곱(b, z)
        np.testing.assert_array_equal(끝.view("u4"), bx[-6:].view("u4"))
        for i in range(7):
            w0 = np.zeros_like(w)
            w0[:, i] = 1
            y, _ = R.합성곱(x, w0)
            self.assertTrue((y[:6-i] == 0).all())
            np.testing.assert_array_equal(y[6-i:].view("u4"), R.C.곱(c[6-i:], bx[:11+i]).view("u4"))
        with self.assertRaises(ValueError):
            R.합성곱(x, w[:, :-1])
        with self.assertRaises(ValueError):
            R.합성곱(x, w, 끝[1:])

    def test_머리문(self):
        rng = np.random.default_rng(105)
        x = rng.standard_normal((17, 2048), dtype=np.float32)
        u = rng.standard_normal((17, 16), dtype=np.float32)
        y = R.머리문(x, u)
        for h in range(16):
            p = slice(128*h, 128*(h+1))
            a = x[:, p] * R.C.시그모이드(u[:, h:h+1])
            np.testing.assert_array_equal(y[:, p].view("u4"), a.view("u4"))
        np.testing.assert_array_equal(R.머리문(x, np.zeros_like(u)), x * np.float32(0.5))
        with self.assertRaises(ValueError):
            R.머리문(x, u[:, :4])
        with self.assertRaises(ValueError):
            R.머리문(x[:, :1024], u)

    def test_배치(self):
        for k in [False, True]:
            g = 모형(24, k)
            kv, 창 = R.설정(g)
            self.assertEqual(len(g.tensors), 287)
            self.assertEqual([i for i, x in enumerate(창) if x], [4, 8, 12, 16, 20])
            self.assertEqual(sum(not h for h in kv), 13)
            self.assertEqual(sum(h > 0 and not x for h, x in zip(kv, 창)), 6)

    def test_제외(self):
        for key, val in (("attention.head_count_kv", 4), ("attention.sliding_window_pattern", [0, 0, 0, 0, 1]),
                         ("attention.causal", False), ("shortconv.l_cache", 3), ("rope.freq_base_swa", 1e6),
                         ("rope.scaling.type", "linear"), ("expert_count", 4), ("attention.sliding_window", 512)):
            with self.subTest(key=key), self.assertRaises(ValueError):
                g = 모형()
                g.meta["lfm3." + key] = val
                R.설정(g)
        for name in ["output.weight", "blk.0.post_ffw_norm.weight", "blk.2.attn_gate.weight", "blk.4.attn_v.weight"]:
            with self.subTest(name=name), self.assertRaises(ValueError):
                g = 모형()
                g.tensors[name] = (8, (2048, 512), 0)
                R.설정(g)

    def test_회전표(self):
        g = 모형()
        g.풀기 = lambda k: np.full(64, 2, np.float32)
        전체, 이동 = R.위치표(g, 5)
        for j in (0, 1):
            np.testing.assert_array_equal(전체[j][2], R.C.rope표(2, 1e6, hd=128)[j][1])
            np.testing.assert_array_equal(이동[j], R.C.rope표(5, 1e4, hd=128)[j])
        for f in [0, -1, np.inf, np.nan]:
            g.풀기 = lambda k: np.full(64, f, np.float32)
            with self.subTest(f=f), self.assertRaises(ValueError):
                R.위치표(g, 2)

    def test_인과와머리(self):
        rng = np.random.default_rng(862)
        a, b, c = [rng.standard_normal((5, n), dtype=np.float32) for n in (2048, 512, 512)]
        표 = R.C.rope표(5, 1e4, hd=128)
        z = R.어텐션(a, b, c, 표, True)
        np.testing.assert_array_equal(z[:3], R.어텐션(a[:3], b[:3], c[:3], 표, True))
        for i in (0, 3, 4, 15):
            p = slice(i * 128, (i + 1) * 128)
            u = slice(i // 4 * 128, (i // 4 + 1) * 128)
            ref = R.C.어텐션(R.C.rope(a[:, p], *표, np.arange(5)), R.C.rope(b[:, u], *표, np.arange(5)),
                          c[:, u], 창=256, 눈금=np.float32(1 / np.sqrt(128)))
            np.testing.assert_array_equal(z[:, p].view("u4"), ref.view("u4"))

    def test_창경계(self):
        q = np.zeros((257, 128), np.float32)
        v = q.copy()
        v[0, :] = 1
        local = R.C.어텐션(q, q, v, 창=256)
        self.assertTrue((local[255] > 0).all())
        self.assertTrue((local[256] == 0).all())
        self.assertTrue((R.C.어텐션(q, q, v)[256] > 0).all())

    def test_잔차와요청(self):
        x = np.arange(3 * 2048, dtype=np.float32).reshape(3, 2048)
        with patch.object(R.R35, "임베딩", return_value=x), patch.object(R.R35, "출력곱", side_effect=lambda g, h: h), \
                patch.object(R.R7, "가중", return_value=None), patch.object(R.R7, "곱", side_effect=lambda h, w, b: np.zeros((3, len(b)), np.float32)), \
                patch.object(R.C, "rms정규화", side_effect=lambda h, w, eps: h) as norm, \
                patch.object(R.C, "머리정규화", side_effect=lambda h, w, eps, hd: h), \
                patch.object(R, "어텐션", side_effect=lambda q, k, v, 표, 이동: q) as attn:
            y, 시작 = R.앞으로(모형(), [[2], [3, 4]], False)
            np.testing.assert_array_equal(시작, [0, 1, 3])
            np.testing.assert_array_equal(y, x)
            self.assertEqual(norm.call_count, 5 * 4 + 1)
            self.assertEqual([(len(c.args[0]), c.args[-1]) for c in attn.call_args_list],
                             [(1, False), (2, False), (1, True), (2, True)])


if __name__ == "__main__":
    unittest.main()
