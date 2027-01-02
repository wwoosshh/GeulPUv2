"""실제 가중치 없이 Spark-X 4B의 회전과 머리 게이트를 확인한다."""
from pathlib import Path
from types import SimpleNamespace
import sys
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import 참조spark as S  # noqa: E402
from 모델모양 import Spark모형  # noqa: E402


class Spark파일(unittest.TestCase):
    def test_두_출력_배치(self):
        for 분리 in (False, True):
            meta, 텐서 = Spark모형(분리)
            # GGUF에 저장되는 fp32 정밀도
            k = "spark2_5.attention.layer_norm_rms_epsilon"
            meta[k] = float(np.float32(meta[k]))
            g = SimpleNamespace(meta=meta, tensors={k: (t, d, 0) for k, (t, d) in 텐서.items()})
            self.assertEqual(S.설정(g), "X2.6" if 분리 else "X2.5")
            if 분리:
                del g.tensors["output.weight"]
            else:
                g.tensors["output.weight"] = (8, (2560, 131072), 0)
            with self.assertRaises(ValueError):
                S.설정(g)

    def test_어텐션_층과_게이트_거부(self):
        meta, 텐서 = Spark모형(True)
        meta["spark2_5.attention.layer_norm_rms_epsilon"] = float(np.float32(1e-6))
        g = SimpleNamespace(meta=meta, tensors={k: (t, d, 0) for k, (t, d) in 텐서.items()})
        pattern = meta["spark2_5.attention.sliding_window_pattern"]
        pattern[3] = True
        with self.assertRaisesRegex(ValueError, "sliding_window_pattern"):
            S.설정(g)
        pattern[3] = False
        g.tensors["blk.0.attn_gate.weight"] = (30, (2560, 4096), 0)
        with self.assertRaisesRegex(ValueError, "attn_gate"):
            S.설정(g)


class Spark어텐션(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(25)
        self.x = rng.normal(size=(5, 6144)).astype(np.float32)
        self.g = rng.normal(size=(5, 16)).astype(np.float32)

    def test_회전과창(self):
        # 한 행에 같은 게이트를 쓴 채 두 종류의 회전 범위와 눈금을 따로 확인한다.
        for 창씀, 폭, 밑, 창 in [(True, 256, 10000, 512), (False, 64, 5000000, None)]:
            cos, sin = S.C.rope표(5, 밑, hd=폭)
            with patch.object(S.C, "어텐션", return_value=np.zeros((5, 256), np.float32)) as attn:
                S.머리묶음(self.x, self.g, 창씀)
            self.assertEqual(attn.call_count, 16)
            for h, call in enumerate(attn.call_args_list):
                self.assertEqual(call.kwargs, {"눈금": np.float32(0.0625), "창": 창})
                q, k, v = call.args
                for a, i in [(q, h), (k, 16 + h // 4)]:
                    raw = self.x[:, i * 256:(i + 1) * 256]
                    회전 = S.C.rope(raw[:, :폭], cos, sin, np.arange(5))
                    np.testing.assert_array_equal(a[:, :폭], 회전)
                    np.testing.assert_array_equal(a[:, 폭:], raw[:, 폭:])
                j = 20 + h // 4
                np.testing.assert_array_equal(v, self.x[:, j * 256:(j + 1) * 256])

    def test_머리마다_게이트하나(self):
        x, g = self.x, self.g
        y = S.머리묶음(x, np.zeros_like(g), False)
        for h in range(0, 16, 4):
            np.testing.assert_array_equal(y[0, h * 256:(h + 1) * 256], y[0, (h + 3) * 256:(h + 4) * 256])
        # sigmoid(0)은 정확히 1/2이다.
        기대 = S.C.곱(y * 2, S.C.시그모이드(np.repeat(g, 256, axis=1)))
        np.testing.assert_array_equal(S.머리묶음(x, g, False), 기대)

    def test_뒤행은_앞행에_영향없음(self):
        for 창씀 in (False, True):
            a = S.머리묶음(self.x, self.g, 창씀)
            b = S.머리묶음(self.x[:3], self.g[:3], 창씀)
            np.testing.assert_array_equal(a[:3].view(np.int32), b.view(np.int32))

    def test_너비와_빈입력_거부(self):
        x, g = self.x, self.g
        for qkv, gate in [(x[:, :-1], g), (x, g[:, :-1]), (x, g[:1]), (x[:0], g[:0])]:
            with self.assertRaises(ValueError):
                S.머리묶음(qkv, gate, True)


if __name__ == "__main__":
    unittest.main()
