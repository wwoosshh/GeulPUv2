#!/usr/bin/env python3
"""합친 Phi 투영을 독립적으로 읽은 결과와 행 구간으로 나눈 결과를 대조한다."""
import os
import sys
import tempfile
import unittest
from types import SimpleNamespace
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import 참조7B as R  # noqa: E402
import 참조phi3 as P  # noqa: E402
import GGUF쓰기  # noqa: E402


class 파이3시험(unittest.TestCase):
    def test_재현_문맥(self):
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "도구"))
        try:
            from repro_check import 로프문맥
        finally:
            sys.path.remove(str(Path(__file__).resolve().parents[1] / "도구"))
        g = SimpleNamespace(meta={"general.architecture": "phi3", "phi3.context_length": 131072})
        self.assertEqual(로프문맥(g, {"context": 1024, "rope_context": 8192}, None), 8192)
        self.assertEqual(로프문맥(g, {"context": 1024}, 4096), 4096)
        self.assertEqual(로프문맥(g, {}, 262144), 131072)
        self.assertRaises(SystemExit, 로프문맥, g, {"context": 1024}, None)
        self.assertRaises(SystemExit, 로프문맥, g, {"context": 8192}, 4096)
        self.assertRaises(SystemExit, 로프문맥, g, {"rope_context": 8192}, 4096)
        g.meta["phi3.context_length"] = 4096
        self.assertIsNone(로프문맥(g, {}, None))

    def test_파이4미니(self):
        메타 = {"general.architecture": "phi3"}
        메타.update({"phi3." + k: v for k, v in {
            "embedding_length": 3072, "feed_forward_length": 8192, "attention.head_count": 24,
            "attention.head_count_kv": 8, "block_count": 32, "attention.layer_norm_rms_epsilon": 1e-5,
            "rope.dimension_count": 96, "rope.freq_base": 10000., "context_length": 131072,
            "attention.sliding_window": 262144, "rope.scaling.original_context_length": 4096,
            "rope.scaling.attn_factor": 1.190238118171692,
        }.items()})
        표 = "token_embd.weight"
        t = {표: (14, (3072, 200064), 0), "output_norm.weight": (0, (3072,), 0),
             "rope_factors_short.weight": (0, (48,), 0), "rope_factors_long.weight": (0, (48,), 0)}
        for i in range(32):
            t.update({f"blk.{i}." + k + ".weight": v for k, v in {
                "attn_qkv": (13, (3072, 5120), 0), "attn_output": (12, (3072, 3072), 0),
                "ffn_up": (12, (3072, 16384), 0), "ffn_down": (14, (8192, 3072), 0),
                "attn_norm": (0, (3072,), 0), "ffn_norm": (0, (3072,), 0),
            }.items()})
        g = SimpleNamespace(meta=메타, tensors=t)
        v = P.분리(g)
        self.assertEqual(v.tensors["blk.31.attn_k.weight"][1], (3072, 1024))
        self.assertEqual(v.tensors["blk.31.attn_v.weight"][2], 4096 * (3072 // 256) * R.GR.블록[13][1])
        self.assertNotIn("output.weight", v.tensors)
        self.assertNotIn("blk.31.attn_v.weight", g.tensors)
        for 양자 in (R.GR.Q8_0, R.GR.BF16, R.GR.IQ4_XS):
            w = {k: (양자 if 형식 else 형식, 모양, 위치) for k, (형식, 모양, 위치) in t.items()}
            if 양자 == R.GR.IQ4_XS:
                w[표] = t[표]
            self.assertEqual(P.분리(SimpleNamespace(meta=메타, tensors=w)).tensors["blk.31.attn_k.weight"][0], 양자)
            w["blk.31.attn_output.weight"] = (R.GR.F16, (3072, 3072), 0)
            self.assertRaises(ValueError, P.분리, SimpleNamespace(meta=메타, tensors=w))
        for k, 값 in (("rope.dimension_count", 128), ("attention.key_length", 96), ("block_count", 33)):
            self.assertRaises(ValueError, P.분리, SimpleNamespace(meta=메타 | {"phi3." + k: 값}, tensors=t))
        # Q4_0에서 첫 Q4_1 down이 뒤늦게 나타나도 합친 행의 경계는 Q4_0 단위다.
        w = {k: (R.GR.Q4_0 if 형식 and k != 표 else 형식, 모양, 위치) for k, (형식, 모양, 위치) in t.items()}
        self.assertRaises(ValueError, P.분리, SimpleNamespace(meta=메타, tensors=w))
        for i in (7, 15, 23, 31):
            w[f"blk.{i}.ffn_down.weight"] = (R.GR.Q4_1, (8192, 3072), 0)
        v = P.분리(SimpleNamespace(meta=메타, tensors=w))
        self.assertEqual(v.tensors["blk.31.attn_v.weight"], (R.GR.Q4_0, (3072, 1024), 4096 * (3072 // 32) * 18))
        self.assertEqual(v.tensors["blk.31.ffn_up.weight"][2], 8192 * (3072 // 32) * 18)
        for 이름 in ("attn_qkv", "attn_output", "ffn_up"):
            k = f"blk.31.{이름}.weight"
            self.assertRaises(ValueError, P.분리, SimpleNamespace(meta=메타, tensors=w | {k: (R.GR.Q4_1, *w[k][1:])}))
        for 표형식, q, o, 위, 아래 in (
            (14, 3, 3, 3, 3), (8, 10, 11, 10, 11), (14, 11, 11, 11, 11), (14, 12, 13, 11, 13), (8, 12, 13, 11, 13),
            (8, 14, 13, 13, 13), (8, 14, 13, 13, 14), (8, 14, 14, 14, 14),
            (8, 13, 12, 12, 14), (14, 12, 12, 11, 13), (14, 10, 11, 10, 11), (14, 20, 20, 20, 20),
            (14, 12, 12, 21, 21), (14, 21, 21, 18, 21), (13, 18, 21, 18, 18), (13, 22, 21, 22, 21),
        ):
            w = t | {표: (표형식, (3072, 200064), 0)}
            for l in range(32):
                for 이름, 형식 in zip(("attn_qkv", "attn_output", "ffn_up", "ffn_down"), (q, o, 위, 아래)):
                    k = f"blk.{l}.{이름}.weight"
                    w[k] = (형식, *t[k][1:])
            v = P.분리(SimpleNamespace(meta=메타, tensors=w))
            self.assertEqual(v.tensors["blk.31.attn_v.weight"][:2], (q, (3072, 1024)))
            self.assertEqual(v.tensors["blk.31.ffn_up.weight"][2], 8192 * (3072 // R.GR.블록[위][0]) * R.GR.블록[위][1])
            w["blk.31.attn_output.weight"] = (10, (3072, 3072), 0)
            self.assertRaises(ValueError, P.분리, SimpleNamespace(meta=메타, tensors=w))
        for 변경 in ({"output.weight": t[표]}, {표: (12, (3072, 200064), 0)}):
            self.assertRaises(ValueError, P.분리, SimpleNamespace(meta=메타, tensors=t | 변경))

    def test_긴로프(self):
        짧은표, 긴표 = "rope_factors_short.weight", "rope_factors_long.weight"
        쌍 = {짧은표: np.ones(48, np.float32), 긴표: np.full(48, 64, np.float32)}
        m = 1.190238118171692
        g = SimpleNamespace(meta={"phi3.context_length": 131072, "phi3.rope.scaling.attn_factor": m},
                            tensors={k: (R.GR.F32, (48,), 0) for k in 쌍}, 풀기=쌍.__getitem__)
        for 길이, 키 in ((4096, 짧은표), (4097, 긴표), (131072, 긴표), (1024, 짧은표)):
            인자, 크기 = P.긴로프(g, 길이)
            self.assertIs(인자, 쌍[키])
            self.assertEqual(크기, m)
            cos, sin = R.C.rope표(2, 10000, hd=96, 인자=인자, 크기=크기)
            np.testing.assert_array_equal(cos[0], np.full(48, m, np.float32))
            self.assertEqual(sin[1, 0], np.float32(m * np.sin(1.0 / float(인자[0]))))
        for 길이 in (None, 0, 131073):
            self.assertRaises(ValueError, P.긴로프, g, 길이)
        self.assertRaises(ValueError, R.C.rope표, 2, 10000, 96, 인자, (2, 4096), m)
        for 잘못 in (0, -1, np.inf, np.nan, 129):
            쌍[긴표][47] = 잘못
            self.assertRaises(ValueError, P.긴로프, g, 1024)
        del g.tensors[짧은표]
        self.assertRaises(ValueError, P.긴로프, g, 8192)

    def test_블록별_구간(self):
        for t in (R.GR.Q8_0, R.GR.Q4_0, R.GR.Q4_1, R.GR.Q2_K, R.GR.Q3_K, R.GR.IQ3_S, R.GR.IQ3_XXS, R.GR.IQ2_S, R.GR.IQ2_XS, R.GR.IQ2_XXS, R.GR.IQ4_NL, R.GR.Q4_K, R.GR.Q5_K, R.GR.Q6_K, R.GR.IQ4_XS, R.GR.F16):
            단위, 바이트 = R.GR.블록[t]
            행 = 512 // 단위 * 바이트
            텐서 = {"gu": (t, (512, 6), 64)}
            P.구간(텐서, "gu", 512, [("gate", 3), ("gu", 3)])
            self.assertEqual(텐서["gate"], (t, (512, 3), 64))
            self.assertEqual(텐서["gu"], (t, (512, 3), 64 + 행 * 3))

    def test_합친투영(self):
        rng = np.random.default_rng(318)
        def 블록(n):
            척도 = np.full((n, 1), 0.03125, "<f2").view(np.uint8)
            값 = rng.integers(0, 256, (n, 32), dtype=np.uint8)
            return np.concatenate([척도, 값], axis=1).tobytes()

        # 질의 머리는 넷, KV 머리는 하나. gate와 up의 순서가 바뀌면 SwiGLU 값이 다르다.
        자료 = GGUF쓰기.짓기([], [("qkv", [32, 6], R.GR.Q8_0, 블록(6)),
                                ("up", [32, 10], R.GR.Q8_0, 블록(10))], 32)
        with tempfile.TemporaryDirectory() as d:
            파일 = Path(d) / "phi.gguf"
            파일.write_bytes(자료)
            g = R.GR.GGUF(파일)
            try:
                x = rng.normal(size=(3, 32))
                def 곱(k):
                    return x @ g.풀기(k).astype(np.float64).T

                def 활성(a, b):
                    return a / (1 + np.exp(-a)) * b

                qkv = 곱("qkv")
                gate, up = np.split(곱("up"), 2, axis=1)
                P.구간(g.tensors, "qkv", 32, [("q", 4), ("k", 1), ("v", 1)])
                P.구간(g.tensors, "up", 32, [("gate", 5), ("up", 5)])
                np.testing.assert_allclose(np.hstack([곱(k) for k in "qkv"]), qkv, atol=1e-12, rtol=1e-12)
                np.testing.assert_allclose(활성(곱("gate"), 곱("up")), 활성(gate, up), atol=1e-12, rtol=1e-12)
            finally:
                g.b.close()
                g._f.close()

    def test_IQ2_투영_비트(self):
        # IQ2_XS와 IQ2_XXS는 척도의 묶음과 블록 크기가 다르다. 한 행에 블록을 둘씩 둔다.
        rng = np.random.default_rng(702)
        x = rng.normal(size=(3, 512)).astype(np.float32)
        for t in (R.GR.IQ2_XS, R.GR.IQ2_XXS):
            for 이름, 구간 in (("qkv", [("q", 8), ("k", 2), ("v", 2)]), ("up", [("gate", 6), ("up", 6)])):
                with self.subTest(형식=t, 행렬=이름), tempfile.TemporaryDirectory() as d:
                    행 = sum(n for _, n in 구간)
                    날 = rng.integers(0, 256, (행, 2, R.GR.블록[t][1]), dtype=np.uint8)
                    척도 = rng.uniform(0.001, 0.02, (행, 2, 1)).astype("<f2")
                    날[:, :, :2] = 척도.view(np.uint8)
                    파일 = Path(d) / "packed.gguf"
                    파일.write_bytes(GGUF쓰기.짓기([], [(이름, [512, 행], t, 날.tobytes())], 32))
                    g = R.GR.GGUF(파일)
                    try:
                        기대 = R.C.행렬곱K(x, R.C.풀기K(t, 날, 행, 512), np.zeros(행, np.float32), 자리수=2)
                        P.구간(g.tensors, 이름, 512, 구간)
                        실제 = np.hstack([R.곱(x, R.가중(g, k), np.zeros(n, np.float32)) for k, n in 구간])
                        np.testing.assert_array_equal(실제.view(np.uint32), 기대.view(np.uint32))
                    finally:
                        g.b.close()
                        g._f.close()

    def test_Q41_낱말표와_투영(self):
        # 두 블록의 d와 m을 다르게 두어 번호의 앞 · 뒤 16칸과 블록 경계를 함께 확인한다.
        rng = np.random.default_rng(410)
        q = rng.integers(0, 16, size=(6, 2, 32), dtype=np.uint8)
        d = np.full((6, 2), [0.125, 0.03125], dtype="<f2")
        m = np.full((6, 2), [-0.5, 0.0625], dtype="<f2")
        dm = np.stack([d, m], axis=-1).view(np.uint8)
        날 = np.concatenate([dm, q[:, :, :16] | (q[:, :, 16:] << 4)], axis=-1)
        x = rng.normal(size=(3, 64)).astype(np.float32)
        w = ("Q4_1", q.reshape(6, 64), d.astype(np.float32), -m.astype(np.float32))
        기대 = R.C.행렬곱K(x, w, np.zeros(6, np.float32), 자리수=2)
        with tempfile.TemporaryDirectory() as 폴더:
            파일 = Path(폴더) / "q41.gguf"
            파일.write_bytes(GGUF쓰기.짓기([], [("qkv", [64, 6], R.GR.Q4_1, 날.tobytes())], 32))
            g = R.GR.GGUF(파일)
            try:
                표 = R.C.임베딩K(R.가중(g, "qkv"), [5, 2, 0])
                원 = (q.astype(np.float32) * d[:, :, None] + m[:, :, None]).reshape(6, 64)
                np.testing.assert_array_equal(표.view(np.uint32), 원[[5, 2, 0]].view(np.uint32))
                P.구간(g.tensors, "qkv", 64, [("q", 4), ("k", 1), ("v", 1)])
                실제 = np.hstack([R.곱(x, R.가중(g, k), np.zeros(n, np.float32)) for k, n in zip("qkv", (4, 1, 1))])
                np.testing.assert_array_equal(실제.view(np.uint32), 기대.view(np.uint32))
            finally:
                g.b.close()
                g._f.close()

    def test_공유출력_나누기(self):
        rng = np.random.default_rng(4401)
        x = rng.normal(size=(3, 64)).astype(np.float32)
        w = rng.normal(size=(13, 64)).astype(np.float32)
        for t, raw in [(R.GR.F16, w.astype(np.float16)), (R.GR.F32, w),
                       (R.GR.BF16, (w.view(np.uint32) >> 16).astype(np.uint16))]:
            for 이름 in ("token_embd.weight", "output.weight"):
                with self.subTest(t=t, 이름=이름), tempfile.TemporaryDirectory() as 폴더:
                    파일 = Path(폴더) / "w.gguf"
                    앞 = ("padding", [8], R.GR.F32, bytes(32))
                    파일.write_bytes(GGUF쓰기.짓기([], [앞, (이름, [64, 13], t, raw.tobytes())], 32))
                    g = R.GR.GGUF(파일)
                    try:
                        원본 = g.tensors.copy()
                        기대 = R.곱(x, R.가중(g, 이름), np.zeros(13, np.float32))
                        실제 = R.출력곱(g, x, 행수=4)
                        np.testing.assert_array_equal(실제.view(np.uint32), 기대.view(np.uint32))
                        self.assertEqual(g.tensors, 원본)
                    finally:
                        g.b.close()
                        g._f.close()

    def test_거부(self):
        for t, 폭, 행 in [(R.GR.Q5_1, 32, 6), (R.GR.Q8_0, 32, 5), (R.GR.Q4_K, 32, 6)]:
            with self.assertRaises(ValueError):
                P.구간({"gu": (t, (폭, 행), 0)}, "gu", 폭, [("gate", 3), ("gu", 3)])
        with self.assertRaises(ValueError):
            P.구간({"gu": (R.GR.Q8_0, (32, 6), 0), "gate": None}, "gu", 32, [("gate", 3), ("gu", 3)])


if __name__ == "__main__":
    unittest.main()
