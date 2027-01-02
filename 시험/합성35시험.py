"""합성35의 구간 선택, 형식 덮어쓰기와 MTP 재배치를 GPU 없이 검사한다."""

from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

여기 = Path(__file__).resolve().parent
sys.path[:0] = [str(여기), str(여기.parent / "계약")]
import GGUF쓰기
import gguf읽기
import numpy as np
import 참조35
import 합성35


class 낱말표시험(unittest.TestCase):
    def test_필요한행(self):
        r = np.random.default_rng(350)
        이름, 깊이, 어휘 = "token_embd.weight", 512, 17
        경우 = [np.array([16, 2, 0, 16]), np.array([9, 2])]
        for 형식 in (8, 2, 10, 12, 13, 14, 16, 17, 18, 20, 21, 22, 23, 39, gguf읽기.IQ1_S, gguf읽기.IQ1_M):
            with self.subTest(형식=형식), tempfile.TemporaryDirectory() as tmp:
                경로 = Path(tmp) / "낱말표.gguf"
                원본 = 합성35.무작위(r, 형식, 깊이 * 어휘, 이름)
                경로.write_bytes(GGUF쓰기.짓기([], [("앞", [16], 0, bytes(64)), (이름, [깊이, 어휘], 형식, 원본)], 32))
                g = gguf읽기.GGUF(str(경로))
                try:
                    w = 참조35.R7.가중(g, 이름)
                    if w[0] in ("Q8_0", "Q4_0"):
                        표 = w[1].astype(np.float32) * np.repeat(w[2], 32, axis=1)
                        기대 = 표[np.concatenate(경우)]
                    else:
                        기대 = 참조35.C.임베딩K(w, np.concatenate(경우))
                    실제 = 참조35.임베딩(g, 경우)
                    np.testing.assert_array_equal(실제.view(np.uint32), 기대.view(np.uint32))
                    self.assertTrue(np.isfinite(실제).all())
                    for i in (-1, 어휘):
                        with self.assertRaises(ValueError):
                            참조35.임베딩(g, [np.array([i])])
                finally:
                    g.b.close()
                    g._f.close()

    def test_IQ1M척도(self):
        # Saluki 27B 낱말표의 한 행은 IQ1_M 블록 20개다.
        형식, 깊이 = gguf읽기.IQ1_M, 5120
        rng = np.random.default_rng(270)
        raw = 합성35.무작위(rng, 형식, 깊이, "token_embd.weight")
        비교 = np.random.default_rng(270)
        원래 = 비교.bytes(20 * 56)
        기대 = 합성35.반실수(비교, 20, 5e-5, 1e-4)
        self.assertEqual(len(raw), len(원래))
        for b in range(20):
            시작 = 56 * b
            self.assertEqual(raw[시작:시작 + 48], 원래[시작:시작 + 48])
            d = 0
            for i in range(4):
                p = 시작 + 48 + 2 * i
                h = int.from_bytes(raw[p:p + 2], "little")
                self.assertEqual(h & 4095, int.from_bytes(원래[p:p + 2], "little") & 4095)
                d |= (h >> 12) << (4 * i)
            self.assertEqual(d, int(기대[b]))


class 출력시험(unittest.TestCase):
    def test_어휘분할(self):
        r = np.random.default_rng(35)
        깊이, 어휘 = 256, 17
        h = r.normal(size=(3, 깊이)).astype(np.float32)
        for 형식 in (0, 1, 30, 8, 12, 13, 14, 18, 21, 23):
            with self.subTest(형식=형식), tempfile.TemporaryDirectory() as tmp:
                경로 = Path(tmp) / "출력.gguf"
                이름 = "token_embd.weight" if 형식 in (8, 12) else "output.weight"
                텐서 = [("앞.weight", [16], 0, bytes(64)),
                      (이름, [깊이, 어휘], 형식, 합성35.무작위(r, 형식, 깊이 * 어휘, 이름))]
                경로.write_bytes(GGUF쓰기.짓기([], 텐서, 32))
                g = gguf읽기.GGUF(str(경로))
                try:
                    원본 = dict(g.tensors)
                    기대 = 참조35.R7.곱(h, 참조35.R7.가중(g, 이름), np.zeros(어휘, np.float32))
                    실제 = 참조35.출력곱(g, h, 칸한도=깊이 * 6)
                    np.testing.assert_array_equal(실제.view(np.uint32), 기대.view(np.uint32))
                    self.assertEqual(g.tensors, 원본)
                finally:
                    g.b.close()
                    g._f.close()


class 층구간시험(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.원본 = Path(tmp.name) / "원본.gguf"
        self.출력 = self.원본.with_name("구간.gguf")
        키 = [("general.architecture", 8, "qwen35moe"),
             ("qwen35moe.block_count", 4, 9), ("qwen35moe.nextn_predict_layers", 4, 1),
             ("qwen35moe.full_attention_interval", 4, 4),
             ("qwen35moe.attention.recurrent_layers", 9, (7, [1, 1, 1, 0, 0, 1, 1, 0, 0]))]
        텐서 = []
        for l, t in enumerate([39, 13, 39, 39, 13, 14, 8, 12, 1]):
            # 머리만 읽으므로 텐서의 형식과 차원으로 원래 층을 구분한다.
            텐서.append((f"blk.{l}.ffn_gate_exps.weight", [256, 1, 2], t, b""))
            텐서.append((f"blk.{l}.ffn_gate_shexp.weight", [256, 1], 8, b""))
        self.원본.write_bytes(GGUF쓰기.짓기(키, 텐서, 32))

    def 합성(self, *인자, 성공=True):
        r = subprocess.run([sys.executable, "-I", "-X", "utf8", str(여기 / "합성35.py"),
                            str(self.원본), str(self.출력), "--층", "4", *인자],
                           capture_output=True, timeout=30)
        self.assertEqual(r.returncode, 0 if 성공 else 1, r.stderr.decode("utf8", "replace"))
        if not 성공:
            self.assertFalse(self.출력.exists())

    def test_중간층과_MTP(self):
        self.합성("--시작층", "4", "--MTP", "--gate", "Q4_K,Q5_K,Q6_K,Q8_0")
        g = gguf읽기.GGUF(str(self.출력))
        self.addCleanup(g._f.close)
        self.addCleanup(g.b.close)
        self.assertEqual(g.meta["qwen35moe.block_count"], 5)
        self.assertEqual(g.meta["qwen35moe.nextn_predict_layers"], 1)
        self.assertEqual(list(g.meta["qwen35moe.attention.recurrent_layers"]), [0, 1, 1, 0, 0])
        for 이름, 형식 in [("exps", [13, 14, 8, 12, 1]), ("shexp", [12, 13, 14, 8, 8])]:
            for l, t in enumerate(형식):
                실제, 차원, 자료 = g.원(f"blk.{l}.ffn_gate_{이름}.weight")
                self.assertEqual(실제, t)
                원소, 크기 = gguf읽기.블록[t]
                self.assertEqual(len(자료), 256 // 원소 * 크기 * (2 if 이름 == "exps" else 1))
        self.assertEqual(len(g.tensors), 10)

    def test_MXFP4_전문가(self):
        self.합성()
        g = gguf읽기.GGUF(str(self.출력))
        self.addCleanup(g._f.close)
        self.addCleanup(g.b.close)
        for l, t in enumerate([39, 13, 39, 39]):
            이름 = f"blk.{l}.ffn_gate_exps.weight"
            self.assertEqual(g.tensors[이름][0], t)
            if t == gguf읽기.MXFP4:
                for e in range(2):
                    _, q, d, _ = 참조35.가중전문가(g, 이름, e)
                    self.assertEqual(q.shape, (1, 256))
                    self.assertTrue(np.all((d >= 2**-10) & (d <= 2**-7)))
                    self.assertLessEqual(np.abs(q).max(), 12)

    def test_IQ_전문가(self):
        # 서로 다른 두 전문가와 세 행을 둬서 한 줄과 한 전문가의 바이트 간격을 모두 확인한다.
        키 = [("general.architecture", 8, "qwen35moe"), ("qwen35moe.block_count", 4, 4)]
        형식들 = (gguf읽기.IQ2_XXS, gguf읽기.IQ2_XS, gguf읽기.IQ2_S, gguf읽기.IQ3_XXS, gguf읽기.IQ3_S, gguf읽기.IQ4_NL)
        텐서 = [(f"blk.{i % 4}.ffn_{'down' if i < 4 else 'gate'}_exps.weight", [512, 3, 2], t, b"")
              for i, t in enumerate(형식들)]
        self.원본.write_bytes(GGUF쓰기.짓기(키, 텐서, 32))
        self.합성()
        g = gguf읽기.GGUF(str(self.출력))
        self.addCleanup(g._f.close)
        self.addCleanup(g.b.close)
        for 이름, 차원, t, _ in 텐서:
            with self.subTest(형식=t):
                실제, 모양, 자료 = g.원(이름)
                self.assertEqual((실제, list(모양)), (t, 차원))
                폭, 길이 = gguf읽기.블록[t]
                self.assertEqual(len(자료), 512 * 3 * 2 // 폭 * 길이)
                척 = 자료.reshape(-1, 길이)[:, :2].copy().view("<f2")
                self.assertTrue(np.all((척 > 0) & (척 < 2e-4)))
                앞 = 참조35.가중전문가(g, 이름, 0)
                뒤 = 참조35.가중전문가(g, 이름, 1)
                for _, q, d, _ in (앞, 뒤):
                    self.assertEqual(q.shape, (3, 512))
                    self.assertTrue(np.isfinite(d).all())
                self.assertFalse(np.array_equal(앞[1], 뒤[1]))

    def test_기본값과_범위(self):
        self.합성()
        기본 = self.출력.read_bytes()
        self.합성("--시작층", "0")
        self.assertEqual(self.출력.read_bytes(), 기본)
        self.출력.unlink()
        for 시작 in ("-4", "1", "8"):
            with self.subTest(시작=시작):
                self.합성("--시작층", 시작, 성공=False)


if __name__ == "__main__":
    unittest.main()
