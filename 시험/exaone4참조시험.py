"""EXAONE 4.0 1.2B · 32B의 층별 어텐션, 후정규화와 출력을 대조한다."""
import os
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import 참조7B as R  # noqa: E402
import 참조exaone4 as E  # noqa: E402


class 엑사시험(unittest.TestCase):
    def setUp(self):
        self.meta = {"general.architecture": "exaone4"}
        self.meta.update({"exaone4." + k: v for k, v in {
            "block_count": 1, "embedding_length": 2048, "feed_forward_length": 4096, "vocab_size": 102400,
            "attention.head_count": 32, "attention.head_count_kv": 8, "attention.key_length": 64,
            "attention.value_length": 64, "attention.layer_norm_rms_epsilon": 1e-5,
            "context_length": 65536, "rope.freq_base": 1e6,
        }.items()})
        self.rf = np.linspace(1, 16, 32, dtype=np.float32)

    def test_구조(self):
        t = {"token_embd.weight": (14, (2048, 102400), 0), "output_norm.weight": (0, (2048,), 0),
             "rope_freqs.weight": (0, (32,), 0)}
        for k, n in (("post_attention_norm", 2048), ("post_ffw_norm", 2048), ("attn_q_norm", 64), ("attn_k_norm", 64)):
            t["blk.0." + k + ".weight"] = (0, (n,), 0)
        for k, n in (("attn_q", 2048), ("attn_k", 512), ("attn_v", 512), ("attn_output", 2048),
                     ("ffn_gate", 4096), ("ffn_up", 4096)):
            t["blk.0." + k + ".weight"] = (12, (2048, n), 0)
        t["blk.0.ffn_down.weight"] = (14, (4096, 2048), 0)

        def 검사(변경=None, 대체=None):
            g = SimpleNamespace(meta=self.meta | (변경 or {}), tensors=t | (대체 or {}), 풀기=lambda k: self.rf)
            return E.검사(g)

        np.testing.assert_array_equal(검사(), self.rf)
        for k, v in (("block_count", 31), ("attention.sliding_window", 4096), ("rope.dimension_count", 32),
                     ("rope.scaling.type", "yarn"), ("attention.head_count_kv", 32)):
            self.assertRaises(ValueError, 검사, {"exaone4." + k: v})
        for k, v in (("output.weight", t["token_embd.weight"]), ("rope_freqs.weight", (1, (32,), 0)),
                     ("blk.0.attn_k_norm.weight", (0, (128,), 0)), ("blk.0.attn_k.weight", (8, (2048, 512), 0))):
            self.assertRaises(ValueError, 검사, None, {k: v})
        for v in (np.nan, np.inf, 0, 17):
            self.rf[7] = v
            self.assertRaises(ValueError, 검사)

    def test_교대창_구조(self):
        패턴 = [True, True, True, False] * 16
        m = self.meta | {"exaone4." + k: v for k, v in {
            "block_count": 64, "embedding_length": 5120, "feed_forward_length": 27392,
            "attention.head_count": 40, "attention.key_length": 128, "attention.value_length": 128,
            "context_length": 131072, "attention.sliding_window": 4096, "attention.sliding_window_pattern": 패턴,
        }.items()}
        t = {"token_embd.weight": (12, (5120, 102400), 0), "output_norm.weight": (0, (5120,), 0),
             "rope_freqs.weight": (0, (64,), 0), "output.weight": (14, (5120, 102400), 0)}
        for i in range(64):
            p = f"blk.{i}."
            for k, n in (("post_attention_norm", 5120), ("post_ffw_norm", 5120), ("attn_q_norm", 128), ("attn_k_norm", 128)):
                t[p + k + ".weight"] = (0, (n,), 0)
            for k, n in (("attn_q", 5120), ("attn_k", 1024), ("attn_v", 1024), ("attn_output", 5120),
                         ("ffn_gate", 27392), ("ffn_up", 27392)):
                t[p + k + ".weight"] = (12, (5120, n), 0)
            t[p + "ffn_down.weight"] = (14, (27392, 5120), 0)
        rf = np.linspace(1, 16, 64, dtype=np.float32)

        def 검사(변경=None, 대체=None):
            return E.검사(SimpleNamespace(meta=m | (변경 or {}), tensors=t | (대체 or {}), 풀기=lambda k: rf))

        np.testing.assert_array_equal(검사(), rf)
        self.assertEqual([E.회전창(m, i) for i in range(64)], ([(True, 4096)] * 3 + [(False, None)]) * 16)
        for k, v in (("block_count", 65), ("attention.sliding_window", 0), ("attention.sliding_window", 8192),
                     ("attention.sliding_window_pattern", 패턴[:-1]), ("attention.sliding_window_pattern", 패턴[:-1] + [True]),
                     ("attention.sliding_window_pattern", [int(x) for x in 패턴]), ("nextn_predict_layers", 1),
                     ("rope.freq_base_swa", 10000), ("attention.key_length", 64), ("vocab_size", 153600)):
            self.assertRaises(ValueError, 검사, {"exaone4." + k: v})
        for k, v in (("output.weight", t["token_embd.weight"]), ("rope_freqs.weight", (0, (32,), 0)),
                     ("blk.63.attn_k.weight", (12, (5120, 512), 0)), ("blk.63.attn_output.weight", (14, (5120, 5120), 0))):
            self.assertRaises(ValueError, 검사, None, {k: v})

    def test_교대창_경계(self):
        # 첫 키만 값을 가진다. 4097번째 행에서 이동 창만 그 값을 잃는다.
        q = np.zeros((4097, 128), "f4")
        v = np.zeros_like(q)
        v[0] = 1
        m = {"exaone4.attention.sliding_window": 4096, "exaone4.attention.sliding_window_pattern": [True] * 3 + [False]}
        for i in (2, 3):
            회전, 창 = E.회전창(m, i)
            y = R.C.어텐션(q, q, v, 첫행=4095, 창=창)
            self.assertTrue((y[0] > 0).all())
            self.assertEqual(회전, i == 2)
            self.assertTrue((y[1] == 0).all() if i == 2 else (y[1] > 0).all())

    def test_교대창_네층(self):
        # 치수 검사는 따로 하고, 2칸 창과 3토큰으로 첫 키를 가리거나 남긴 결과를 직접 비교한다.
        rng = np.random.default_rng(432)
        m = self.meta | {"exaone4." + k: v for k, v in {
            "embedding_length": 128, "feed_forward_length": 128, "attention.head_count": 1,
            "attention.head_count_kv": 1, "attention.key_length": 128, "attention.value_length": 128,
            "vocab_size": 8, "block_count": 4, "attention.sliding_window": 2,
            "attention.sliding_window_pattern": [True, True, True, False],
        }.items()}
        w = {"token_embd.weight": rng.normal(size=(8, 128)).astype("f4"), "output_norm.weight": np.ones(128, "f4"),
             "output.weight": rng.normal(0, 0.1, (8, 128)).astype("f4")}
        for i in range(4):
            for k in ("post_attention_norm", "post_ffw_norm", "attn_q_norm", "attn_k_norm"):
                w[f"blk.{i}.{k}.weight"] = rng.uniform(0.5, 1.5, 128).astype("f4")
            for k in ("attn_q", "attn_k", "attn_v", "attn_output", "ffn_gate", "ffn_up", "ffn_down"):
                w[f"blk.{i}.{k}.weight"] = rng.normal(0, 0.1, (128, 128)).astype("f4")
        t = {k: (R.GR.F32, x.shape[::-1], 0) for k, x in w.items()}
        g = SimpleNamespace(meta=m, tensors=t, 풀기=w.__getitem__, 원=t.__getitem__)
        rf = np.linspace(1, 16, 64, dtype=np.float32)
        with patch.object(E, "검사", return_value=rf):
            실제, _ = R.앞으로(g, [[2, 5, 4]], 말=False)

        def 선형(x, 이름):
            a = w[이름]
            n, e = R.C.가중치16(a)
            return R.C.행렬곱16(x, n, e, np.zeros(len(a), "f4"), 자리수=R.선형자리수)

        def 층(x, k):
            return 선형(x, p + k + ".weight")

        def 정규(x, k):
            return R.C.rms정규화(x, w[p + k + ".weight"], 1e-5)

        x = w["token_embd.weight"][[2, 5, 4]]
        cos, sin = R.C.rope표(3, 1e6, hd=128, 인자=rf)
        for i in range(4):
            p = f"blk.{i}."
            q = 정규(층(x, "attn_q"), "attn_q_norm")
            k = 정규(층(x, "attn_k"), "attn_k_norm")
            v = 층(x, "attn_v")
            if i < 3:
                q, k = (R.C.rope(a, cos, sin, np.arange(3)) for a in (q, k))
                y = np.concatenate((R.C.어텐션(q[:2], k[:2], v[:2]), R.C.어텐션(q[1:], k[1:], v[1:])[1:]))
            else:
                y = R.C.어텐션(q, k, v)
            x = x + 정규(층(y, "attn_output"), "post_attention_norm")
            f = R.C.swiglu(층(x, "ffn_gate"), 층(x, "ffn_up"))
            x = x + 정규(층(f, "ffn_down"), "post_ffw_norm")
        기대 = 선형(R.C.rms정규화(x, w["output_norm.weight"], 1e-5), "output.weight")
        np.testing.assert_array_equal(실제.view("u4"), 기대.view("u4"))

    def test_후정규화_한층(self):
        # 작은 합성 행렬로 전체 실행 순서를 비교한다. 치수 검사는 위 시험에서 별도로 수행한다.
        rng = np.random.default_rng(413)
        self.meta.update({"exaone4.embedding_length": 128, "exaone4.feed_forward_length": 128,
                          "exaone4.attention.head_count": 2, "exaone4.attention.head_count_kv": 1,
                          "exaone4.vocab_size": 8})
        w = {"token_embd.weight": rng.normal(size=(8, 128)).astype("f4"), "output_norm.weight": np.ones(128, "f4")}
        for k, n in (("post_attention_norm", 128), ("post_ffw_norm", 128), ("attn_q_norm", 64), ("attn_k_norm", 64)):
            w["blk.0." + k + ".weight"] = rng.uniform(0.5, 1.5, n).astype("f4")
        for k in ("attn_q", "attn_k", "attn_v", "attn_output", "ffn_gate", "ffn_up", "ffn_down"):
            w["blk.0." + k + ".weight"] = rng.normal(0, 0.1, (64 if k in ("attn_k", "attn_v") else 128, 128)).astype("f4")
        t = {k: (R.GR.F32, x.shape[::-1], 0) for k, x in w.items()}
        g = SimpleNamespace(meta=self.meta, tensors=t, 풀기=w.__getitem__, 원=t.__getitem__)
        with patch.object(E, "검사", return_value=self.rf):
            실제, _ = R.앞으로(g, [[2, 5, 4]], 말=False)

        def 선형(x, 이름):
            a = w[이름]
            n, e = R.C.가중치16(a)
            return R.C.행렬곱16(x, n, e, np.zeros(len(a), "f4"), 자리수=R.선형자리수)

        def 층(x, k):
            return 선형(x, "blk.0." + k + ".weight")

        def 정규(x, k):
            return R.C.rms정규화(x, w["blk.0." + k + ".weight"], 1e-5)

        x = w["token_embd.weight"][[2, 5, 4]]
        cos, sin = R.C.rope표(3, 1e6, hd=64, 인자=self.rf)
        키 = R.C.rope(정규(층(x, "attn_k"), "attn_k_norm"), cos, sin, np.arange(3))
        값 = 층(x, "attn_v")
        머리 = []
        for 질의 in np.split(층(x, "attn_q"), 2, axis=1):
            q = R.C.rope(정규(질의, "attn_q_norm"), cos, sin, np.arange(3))
            머리.append(R.C.어텐션(q, 키, 값, 눈금=np.float32(0.125)))
        x = x + 정규(층(np.concatenate(머리, 1), "attn_output"), "post_attention_norm")
        f = R.C.swiglu(층(x, "ffn_gate"), 층(x, "ffn_up"))
        x = x + 정규(층(f, "ffn_down"), "post_ffw_norm")
        기대 = 선형(R.C.rms정규화(x, w["output_norm.weight"], 1e-5), "token_embd.weight")
        np.testing.assert_array_equal(실제.view("u4"), 기대.view("u4"))


if __name__ == "__main__":
    unittest.main()
