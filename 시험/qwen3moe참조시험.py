#!/usr/bin/env python3
"""공유 전문가가 없는 qwen3moe의 정밀 CPU 참조와 행별 계산을 대조한다.
인자로 GGUF 파일이나 머리를 주면 각 층의 라우터와 전문가 행렬 모양도 검사한다.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import 참조7B as R  # noqa: E402
from 합성35 import 무작위  # noqa: E402

C, GR = R.C, R.GR
D, F, E = 256, 512, 4


class 자료:
    """두 행이 같은 전문가를 다른 순위로 고르고 한 행은 동점이 되도록 한다."""
    def __init__(self):
        self.meta = {"qwen3moe.expert_count": E, "qwen3moe.expert_used_count": 2,
                     "qwen3moe.expert_feed_forward_length": F, "qwen3moe.feed_forward_length": 1536}
        self.라우터 = np.zeros((E, D), np.float32)
        self.라우터[:, :3] = [[0, 0, 2], [1, 2, 2], [2, 1, 2], [-1, -1, 2]]
        self.tensors = {"ffn_gate_inp.weight": (GR.F32, (D, E), self.라우터)}
        self.따로 = {}
        r = np.random.default_rng(310)
        for n, t, K, N in (("gate", GR.Q4_K, D, F), ("up", GR.Q4_K, D, F), ("down", GR.Q6_K, F, D)):
            name = f"ffn_{n}_exps.weight"
            parts = [np.frombuffer(무작위(r, t, K * N, name), np.uint8) for _ in range(E)]
            self.tensors[name] = (t, (K, N, E), np.concatenate(parts))
            self.따로[n] = [C.풀기K(t, part, N, K) for part in parts]

    def 원(self, name):
        return self.tensors[name]

    def 풀기(self, name):
        return self.tensors[name][2]


def main():
    g = 자료()
    h = np.eye(3, D, dtype=np.float32)
    실제 = R.qwen3전문가(g, "", h)
    선택 = np.array([[2, 1], [1, 2], [0, 1]])
    w = C.전문가무게(C.소프트맥스전문가(h @ g.라우터.T), 선택)
    ys = np.zeros((2, 3, D), np.float32)
    for i, experts in enumerate(선택):
        for rank, e in enumerate(experts):
            gate, up = (C.행렬곱K(h[i:i+1], g.따로[n][e], np.zeros(F, np.float32)) for n in ("gate", "up"))
            ys[rank, i] = C.행렬곱K(C.swiglu(gate, up), g.따로["down"][e], np.zeros(D, np.float32))[0]
    기대 = C.전문가합(w, ys)
    assert np.isfinite(기대).all() and np.all(np.any(기대 != 0, axis=1))
    assert R.다른칸(실제, 기대) == 0
    for key, value in (("expert_count", 3), ("expert_used_count", 0), ("expert_used_count", 5),
                       ("expert_feed_forward_length", D), ("expert_shared_feed_forward_length", F)):
        old = g.meta.copy()
        g.meta["qwen3moe." + key] = value
        try:
            R.qwen3전문가(g, "", h)
        except ValueError:
            pass
        else:
            raise AssertionError(key)
        finally:
            g.meta = old
    print(f"통과  qwen3moe CPU 참조 {실제.size}칸 일치 · 잘못된 설정 5가지 거부")
    for path in sys.argv[1:]:
        file = GR.GGUF(path)
        s = R.설정(file)
        assert s["구조"] == "qwen3moe" and s["층"] > 0
        width = file.meta["qwen3moe.embedding_length"]
        for i in range(s["층"]):
            experts, top = R.qwen3전문가모양(file, f"blk.{i}.", width)
        print(f"통과  {path} · {s['층']}층 · 전문가 {experts}개 중 {top}개")


if __name__ == "__main__":
    main()
