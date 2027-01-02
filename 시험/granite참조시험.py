"""모델 파일 없이 Granite 3.3의 공유 낱말표, 네 배율과 요청 경계를 검사한다."""
from pathlib import Path
from types import SimpleNamespace
import sys
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import 참조granite as R  # noqa: E402

G = R.GR


def 모형(hd=64, k=True):
    d, f = 32 * hd, 8192 if hd == 64 else 12800
    m = {"general.architecture": "granite", "granite.embedding_length": d, "granite.block_count": 1,
         "granite.context_length": 131072, "granite.vocab_size": 49159, "granite.feed_forward_length": f,
         "granite.attention.head_count": 32, "granite.attention.head_count_kv": 8,
         "granite.attention.scale": 1 / hd, "granite.rope.dimension_count": hd, "granite.rope.freq_base": 1e7,
         "granite.attention.layer_norm_rms_epsilon": 1e-5, "granite.embedding_scale": 12,
         "granite.logit_scale": hd // 8, "granite.residual_scale": 0.22}
    a, b = (G.Q4_K, G.Q6_K) if k else (G.Q8_0, G.Q8_0)
    t = {"output_norm.weight": (G.F32, (d,), 0), "token_embd.weight": (b, (d, 49159), 0)}
    for name in ("attn_norm", "ffn_norm"):
        t["blk.0." + name + ".weight"] = (G.F32, (d,), 0)
    for name, x, y, mode in (("attn_q", d, d, a), ("attn_k", d, 8 * hd, a), ("attn_v", d, 8 * hd, b),
                              ("attn_output", d, d, a), ("ffn_up", d, f, a), ("ffn_gate", d, f, a),
                              ("ffn_down", f, d, b)):
        t["blk.0." + name + ".weight"] = (mode, (x, y), 0)
    return SimpleNamespace(meta=m, tensors=t, 풀기=lambda name: np.ones(d, np.float32))


class Granite시험(unittest.TestCase):
    def test_공유표(self):
        for hd in (64, 128):
            for k in (False, True):
                self.assertEqual(R.설정(모형(hd, k)), (1, hd))

    def test_배율과모양(self):
        for name, v in (("attention.scale", 0.125), ("embedding_scale", float("nan")),
                        ("residual_scale", 1), ("logit_scale", 0), ("rope.dimension_count", 32),
                        ("vocab_size", 49152), ("attention.head_count_kv", 16), ("rope.scaling.type", "linear")):
            with self.subTest(name=name), self.assertRaises(ValueError):
                g = 모형()
                g.meta["granite." + name] = v
                R.설정(g)

    def test_잘못된텐서(self):
        for name in ("output.weight", "token_embd.weight", "blk.0.ffn_up.weight", "blk.0.attn_v.weight"):
            with self.subTest(name=name), self.assertRaises(ValueError):
                g = 모형()
                g.tensors[name] = (G.F32, (128,), 0)
                R.설정(g)

    def test_잔차와어텐션(self):
        rng = np.random.default_rng(99)
        for hd in (64, 128):
            q, k, v = (rng.standard_normal((3, h * hd), dtype=np.float32) for h in (8, 2, 2))
            tables = R.C.rope표(64, 1e7, hd=hd)
            a = R.어텐션(q, k, v, tables, hd)
            b = R.어텐션(q[:2], k[:2], v[:2], tables, hd)
            np.testing.assert_array_equal(a[:2].view("u4"), b.view("u4"))
            row = np.arange(len(q))
            q0 = R.R7.줄되돌리기(q.T, 8, hd).T
            k0 = R.R7.줄되돌리기(k.T, 2, hd).T
            for h in (0, 3, 4, 7):
                i = slice(h * hd, (h + 1) * hd)
                j = slice(h // 4 * hd, (h // 4 + 1) * hd)
                ref = R.C.어텐션(R.C.rope(q0[:, i], *tables, row), R.C.rope(k0[:, j], *tables, row),
                              v[:, j], 눈금=np.float32(1 / hd))
                np.testing.assert_array_equal(a[:, i].view("u4"), ref.view("u4"))
            np.testing.assert_array_equal(R.잔차(q, a).view("u4"), (q + np.float32(0.22) * a).view("u4"))

    def test_입출력배율(self):
        for hd in (64, 128):
            x = np.ones((2, hd * 32), np.float32)
            z = np.ones((2, 49159), np.float32)
            with patch.object(R.R35, "임베딩", return_value=x), patch.object(R.R35, "출력곱", return_value=z), \
                    patch.object(R.R7, "가중", return_value=None), patch.object(R.R7, "곱", side_effect=lambda x, w, b: np.zeros((2, len(b)), np.float32)), \
                    patch.object(R.C, "rms정규화", side_effect=lambda x, w, eps: x) as norm, \
                    patch.object(R, "어텐션", side_effect=lambda q, k, v, 표, hd: q):
                y, offsets = R.앞으로(모형(hd), [[1], [2]], False)
                np.testing.assert_array_equal(offsets, [0, 1, 2])
                np.testing.assert_array_equal(norm.call_args_list[0].args[0], x * 12)
                np.testing.assert_array_equal(y, z / (hd // 8))


if __name__ == "__main__":
    unittest.main()
