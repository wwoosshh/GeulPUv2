#!/usr/bin/env python3
"""0.26.0 26-1 — Qwen4(GGUF 구조 qwen4exp)의 수학 참조: 파일의 가중치를 풀어(양자화 값 그대로) 활성값을 fp64 로 계산한 순전파.
qwen35수학.py · inkling2수학.py 와 같은 쓰임 — GGUF 의 뜻을 llama.cpp 와 맞춰 보고, 계약의 CPU 참조(시험/참조qwen4.py)의 손실을 잰다
(문서/0.26.0.md).

  python -I -X utf8 시험/qwen4수학.py <gguf> <llama.cpp 폴더> <작업 폴더> --random 48 [--seed 1]
  python -I -X utf8 시험/qwen4수학.py <gguf> <llama.cpp 폴더> <작업 폴더> [--text <경로[@바이트]> …] [--length 2600] [--no-llama]
  python -I -X utf8 시험/qwen4수학.py <gguf> <llama.cpp 폴더> <작업 폴더> --chat [--n 100] [--workers 3] [--llama-only | --saved-llama]

--chat: 채팅 확인(inkling2수학.py 와 같은 판정) — 채팅 프롬프트 셋(GGUF 의 채팅 템플릿의 꼴, 생각의 정도 high)에 llama.cpp 가 그리디로
이어 쓴 답 N 토큰을 붙여, 답을 예측하는 행에서 수학 참조의 1위가 그 그리디와 같은지 · KL. 끝 줄 '채팅 확인: 맞음' 은 1위 일치 ≥ 95 % ·
평균 KL < 0.01.
--random N: 무작위 토큰 N 개(합성 파일 — 시험/합성qwen4.py)로 llama.cpp(플래시 어텐션 끔 · KV f32)의 모든 행 로짓과 비교한다.
--text: 글의 앞 --length 토큰(2,051 보다 길면 QSA 가 키를 고른다). 끝 줄 '수학 참조: 맞음' 은 평균 KL < 0.01 · 1위 일치 ≥ 95 %.
남기는 것: 토큰.json · 수학{i}.npy(로그확률 fp32) · 라마{i}.npy · 라우팅{i}.npy([MoE 층][행][k]) · 블록{i}.npy(QSA 가 고른 블록
[어텐션 층][행][512] — 고르기가 없는 행은 −1) · 블록점수차{i}.npy([어텐션 층][행] — 512 번째와 513 번째 점수의 차, 고르기가 없으면 nan).

식 — transformers main 4d70fa3(2026-12-10)의 models/qwen4_exp(modular · modeling)와 llama.cpp b13146 의 src/models/qwen4exp.cpp 를 읽은 것
(둘은 같은 식이다):
  잔차: 흐름 4 개 x_s(처음은 모두 임베딩). 섞기(접두) — n_s = RMSNorm(x_s; 접두_norm 의 s 번째 D 칸), lo = SiLU(접두_down · n / 4)(랭크 256),
    g = σ(접두_up · lo), 입력 = Σ_s g_s ⊙ n_s / 4, 주입 w_s = 2σ(접두_inject · n / 4) — down 과 inject 는 한 행렬(접두_down_inject)일 수 있다.
    블록 출력 y 를 x_s ← x_s + w_s · y. 따로 된 RMSNorm(입력 · 층 뒤 · 출력)이 없다.
  층 l: (PLE 층이면 x ← x + PLE(x)) → y = 토큰 믹서(섞기(hc_attn)) → 주입 → y = MoE(섞기(hc_ffn)) → 주입
  토큰 믹서: GDN(qwen35 와 같고 출력 게이트만 σ(z) — attn_qkv_gate = [qkv | z], ssm_beta_alpha = [β | α]) 또는 전체 어텐션(qwen35 와 같은
    q | 게이트 · q · k 정규화 · RoPE 앞 64 차원 · 출력 × σ(게이트)) — QSA: 인덱서 q = RoPE(RMSNorm(indexer.q_proj · h))(헤드 4 × 128 — RoPE 는
    앞 64 차원), 원래 키 k = indexer.k_proj · h 를 토큰 4 개 블록마다 평균 → RMSNorm(indexer.k_norm) → 블록 첫 위치의 RoPE, 점수 =
    Σ_헤드 ReLU(q · k_블록) / √128, 질의마다 다 찬 블록(b < ⌊(p + 1)/4⌋)의 점수 상위 512 개(같으면 작은 번호)와 덜 찬 블록의 토큰만 본다
  PLE(n-gram 임베딩 — ple.layers 의 층): 행 = 64 비트 해시(계약/정수계약.엔그램행 — transformers 의 식과 같은 정수, 계약 자체 시험이 대조),
    e = per_layer_token_embd 의 행 16 개(128 씩), 키 = RMSNorm_흐름(ple_key · e), 값 = ple_value · e, 질의 = RMSNorm_흐름(x),
    z_s = 키_s · 질의_s / √D, 게이트 = σ(부호(z) √max(|z|, 10⁻⁶)), v_s = 게이트_s · 값, x_s ← x_s + v_s + SiLU(합성곱(RMSNorm_흐름(v)))
    (채널마다 탭 4, 간격 3 — t · t−3 · t−6 · t−9, 처음 상태 0)
  MoE: qwen35moe 그대로(softmax 의 상위 8 · 다시 정규화 · 공유 전문가 × σ).  끝: 섞기(output_hc — 주입 없이) → output
"""
import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(ROOT, "계약"))
sys.path.insert(0, HERE)
import gguf읽기 as GR       # noqa: E402
import 정수계약 as C        # noqa: E402 — 엔그램행(정수 식)
import qwen35수학 as Q      # noqa: E402 — 풀어 · 풀어전문가 · 선형 · rms · silu · sigmoid · softplus · 로그소프트맥스 · 모델.MoE

f64 = np.float64


def 표행(g, name, 행):
    """n-gram 표(per_layer_token_embd [행][128])에서 행들만 — fp32(양자화 값 그대로 — Q5_0 · Q8_0 · Q4_0 · F16 · BF16 · F32)."""
    t, dims, raw = g.원(name)
    K = dims[0]
    if t in (GR.F32, GR.F16, GR.BF16):
        크기 = {GR.F32: 4, GR.F16: 2, GR.BF16: 2}[t]
        b = np.stack([np.asarray(raw[int(r) * K * 크기:(int(r) + 1) * K * 크기]) for r in 행])
        if t == GR.F32:
            return b.view(np.float32).reshape(len(행), K).copy()
        if t == GR.F16:
            return b.view(np.float16).astype(np.float32).reshape(len(행), K)
        return (b.view(np.uint16).astype(np.uint32) << 16).view(np.float32).reshape(len(행), K)
    vb, bb = GR.블록[t]
    줄 = K // vb * bb
    b = np.concatenate([np.asarray(raw[int(r) * 줄:(int(r) + 1) * 줄]) for r in 행])
    return Q.풀기바이트(t, b, len(행), K)


def rms흐름(x, w, eps, 흐름):
    """흐름마다 RMSNorm — x [T][흐름 · D], w [흐름 · D]."""
    T = x.shape[0]
    D = x.shape[1] // 흐름
    xs = x.reshape(T, 흐름, D)
    return (xs / np.sqrt(np.mean(xs * xs, -1, keepdims=True) + eps) * w.astype(f64).reshape(흐름, D)).reshape(T, 흐름 * D)


class 모델(Q.모델):
    def __init__(self, path):
        self.g = g = GR.GGUF(path)
        m = g.meta
        assert m["general.architecture"] == "qwen4exp", m["general.architecture"]
        k = lambda x: m["qwen4exp." + x]                          # noqa: E731
        있 = lambda x: "qwen4exp." + x in m                      # noqa: E731
        self.moe = True
        self.전문가수, self.고름수 = k("expert_count"), k("expert_used_count")
        self.라우팅, self.블록, self.점수차 = [], [], []
        self.L = k("block_count") - (k("nextn_predict_layers") if 있("nextn_predict_layers") else 0)     # MTP 층은 본 계산에 없다
        self.D = k("embedding_length")
        self.H, self.Hkv, self.hd = k("attention.head_count"), k("attention.head_count_kv"), k("attention.key_length")
        assert k("attention.value_length") == self.hd
        self.eps = float(k("attention.layer_norm_rms_epsilon"))
        self.rot, self.theta = k("rope.dimension_count"), float(k("rope.freq_base"))
        rl = k("attention.recurrent_layers") if 있("attention.recurrent_layers") else None
        간격 = k("full_attention_interval") if 있("full_attention_interval") else 4
        self.재귀 = [bool(rl[l]) if rl is not None else (l + 1) % 간격 != 0 for l in range(self.L)]
        self.d, self.Hk, self.Hv = k("ssm.state_size"), k("ssm.group_count"), k("ssm.time_step_rank")
        self.합성곱 = k("ssm.conv_kernel")
        assert k("ssm.inner_size") == self.Hv * self.d and self.Hv % self.Hk == 0
        self.흐름, self.랭크 = k("hyper_connection.count"), k("hyper_connection.low_rank")
        압축 = k("attention.compress_ratios")
        self.압축 = [int(압축[l]) if isinstance(압축, list) else int(압축) for l in range(self.L)]
        self.블록크기 = max(self.압축)
        self.예산 = k("attention.indexer.top_k")
        self.인덱서헤드, self.인덱서hd = k("attention.indexer.head_count"), k("attention.indexer.key_length")
        self.ple층 = [int(x) for x in k("ple.layers")] if 있("ple.layers") else []
        if self.ple층:
            self.곱수 = [int(x) for x in k("ple.layer_multipliers")]
            self.시작 = [int(x) for x in k("ple.head_offsets")]
            self.크기 = [int(x) for x in k("ple.head_vocab_sizes")]
            self.헤드당 = k("ple.heads_per_ngram")
            self.eos = int(k("ple.eos_token_id"))
            self.ple탭 = k("ple.conv_kernel")
            self.ple간격 = k("ple.ngram_size")
            assert len(self.곱수) == self.ple간격
        self.묶인출력 = "output.weight" not in g.tensors

    def 선형층인가(self, l):
        return self.재귀[l]

    def 섞기(self, x, 접두, 주입=True):
        """하이퍼커넥션 — (블록 입력 [T][D], 주입 무게 [T][흐름] 또는 None)."""
        g, 흐름, T = self.g, self.흐름, x.shape[0]
        n = rms흐름(x, g.풀기(접두 + "_norm.weight"), self.eps, 흐름)
        if 접두 + "_down_inject.weight" in g.tensors:
            z = Q.선형(n, g, 접두 + "_down_inject.weight")
            lo, zi = z[:, :self.랭크], z[:, self.랭크:self.랭크 + 흐름]
        else:
            lo = Q.선형(n, g, 접두 + "_down.weight")
            zi = Q.선형(n, g, 접두 + "_inject.weight") if 주입 else None
        gg = Q.sigmoid(Q.선형(Q.silu(lo / 흐름), g, 접두 + "_up.weight"))
        입력 = (gg * n).reshape(T, 흐름, self.D).mean(1)
        return 입력, (2.0 * Q.sigmoid(zi / 흐름) if 주입 else None)

    def 주입(self, x, y, w):
        T = x.shape[0]
        return (x.reshape(T, self.흐름, self.D) + w[:, :, None] * y[:, None, :]).reshape(T, -1)

    def PLE(self, l, x, ids):
        g, 흐름, D, T = self.g, self.흐름, self.D, x.shape[0]
        행, _ = C.엔그램행(ids, [self.eos] * (self.ple간격 - 1), self.곱수, self.시작, self.크기, self.eos, self.헤드당)
        e = 표행(g, "per_layer_token_embd.weight", 행.reshape(-1)).astype(f64).reshape(T, -1)
        p = f"blk.{l}."
        키 = rms흐름(Q.선형(e, g, p + "ple_key.weight"), g.풀기(p + "ple_norm_key.weight"), self.eps, 흐름)
        값 = Q.선형(e, g, p + "ple_value.weight")
        질의 = rms흐름(x, g.풀기(p + "ple_norm_query.weight"), self.eps, 흐름)
        z = (키.reshape(T, 흐름, D) * 질의.reshape(T, 흐름, D)).sum(-1) / math.sqrt(D)
        게 = Q.sigmoid(np.sign(z) * np.sqrt(np.maximum(np.abs(z), 1e-6)))
        v = (게[:, :, None] * 값[:, None, :]).reshape(T, 흐름 * D)
        r = rms흐름(v, g.풀기(p + "ple_norm_conv.weight"), self.eps, 흐름)
        w = g.풀기(p + "ple_conv1d.weight").astype(f64)                   # [채널][탭] — 칸 0 이 가장 오래된 토큰
        K, 간 = w.shape[1], self.ple간격
        rp = np.concatenate([np.zeros(((K - 1) * 간, r.shape[1])), r], 0)
        y = sum(rp[j * 간:j * 간 + T] * w[:, j][None, :] for j in range(K))
        return x + v + Q.silu(y)

    def 어텐션(self, l, h, T):
        g, H, Hkv, hd = self.g, self.H, self.Hkv, self.hd
        qg = Q.선형(h, g, f"blk.{l}.attn_q.weight").reshape(T, H, 2, hd)
        q, 게이트 = qg[:, :, 0], qg[:, :, 1]
        k = Q.선형(h, g, f"blk.{l}.attn_k.weight").reshape(T, Hkv, hd)
        v = Q.선형(h, g, f"blk.{l}.attn_v.weight").reshape(T, Hkv, hd)
        q = Q.rms(q, g.풀기(f"blk.{l}.attn_q_norm.weight"), self.eps)
        k = Q.rms(k, g.풀기(f"blk.{l}.attn_k_norm.weight"), self.eps)
        n = self.rot // 2
        각 = np.arange(T, dtype=f64)[:, None] * (self.theta ** (-2.0 * np.arange(n, dtype=f64) / self.rot))[None, :]

        def 돌리기(x, c, s):
            y = x.copy()
            a, b = x[..., :n], x[..., n:2 * n]
            y[..., :n] = a * c - b * s
            y[..., n:2 * n] = b * c + a * s
            return y
        cos, sin = np.cos(각)[:, None, :], np.sin(각)[:, None, :]
        q, k = 돌리기(q, cos, sin), 돌리기(k, cos, sin)
        가림 = np.triu(np.full((T, T), -np.inf), 1)
        B = T // self.블록크기
        고른블록 = np.full((T, self.예산 // self.블록크기), -1, np.int16)
        차 = np.full(T, np.nan)
        if self.압축[l] > 0 and T > self.예산 + self.블록크기 - 1:       # QSA — 이 길이에서만 고르기가 있다
            bs = self.블록크기
            iq = Q.선형(h, g, f"blk.{l}.indexer.q_proj.weight").reshape(T, self.인덱서헤드, self.인덱서hd)
            iq = Q.rms(iq, g.풀기(f"blk.{l}.indexer.q_norm.weight"), self.eps)
            iq = 돌리기(iq, cos, sin)
            ik = Q.선형(h, g, f"blk.{l}.indexer.k_proj.weight")                     # (T, 128) — 원래 키
            kb = ik[:B * bs].reshape(B, bs, -1).mean(1)
            kb = Q.rms(kb, g.풀기(f"blk.{l}.indexer.k_norm.weight"), self.eps)
            bp = (np.arange(B) * bs).astype(f64)[:, None] * (self.theta ** (-2.0 * np.arange(n, dtype=f64) / self.rot))[None, :]
            kb = 돌리기(kb, np.cos(bp), np.sin(bp))
            점수 = np.maximum(np.einsum("thd,bd->tbh", iq, kb), 0).sum(-1) / math.sqrt(self.인덱서hd)
            한도 = self.예산 // bs
            for t in range(T):
                c = (t + 1) // bs
                if c <= 한도:
                    continue
                순 = np.argsort(-점수[t, :c], kind="stable")
                고른 = 순[:한도]
                고른블록[t] = 고른
                차[t] = 점수[t, 순[한도 - 1]] - 점수[t, 순[한도]]
                보임 = np.zeros(T, bool)
                보임[(고른[:, None] * bs + np.arange(bs)[None, :]).reshape(-1)] = True
                보임[c * bs:t + 1] = True
                가림[t] = np.where(보임, 0.0, -np.inf)
            self.블록.append(고른블록)
            self.점수차.append(차)
        elif self.압축[l] > 0:
            self.블록.append(고른블록)
            self.점수차.append(차)
        묶 = H // Hkv
        kk, vv = np.repeat(k, 묶, 1), np.repeat(v, 묶, 1)
        s = np.einsum("thd,shd->hts", q, kk) / math.sqrt(hd) + 가림[None]
        s = np.exp(s - s.max(-1, keepdims=True))
        s /= s.sum(-1, keepdims=True)
        o = np.einsum("hts,shd->thd", s, vv) * Q.sigmoid(게이트)
        return Q.선형(o.reshape(T, H * hd), g, f"blk.{l}.attn_output.weight")

    def 선형어텐션(self, l, h, T):
        g, d, Hk, Hv = self.g, self.d, self.Hk, self.Hv
        p = f"blk.{l}."
        if p + "attn_qkv_gate.weight" in g.tensors:
            qkvz = Q.선형(h, g, p + "attn_qkv_gate.weight")
            qkv, z = qkvz[:, :-Hv * d], qkvz[:, -Hv * d:]
        else:
            qkv, z = Q.선형(h, g, p + "attn_qkv.weight"), Q.선형(h, g, p + "attn_gate.weight")
        if p + "ssm_beta_alpha.weight" in g.tensors:
            ba = Q.선형(h, g, p + "ssm_beta_alpha.weight")
            b, a = ba[:, :Hv], ba[:, Hv:2 * Hv]
        else:
            b, a = Q.선형(h, g, p + "ssm_beta.weight"), Q.선형(h, g, p + "ssm_alpha.weight")
        w = g.풀기(p + "ssm_conv1d.weight").astype(f64)
        K = self.합성곱
        xp = np.concatenate([np.zeros((K - 1, qkv.shape[1])), qkv], 0)
        y = Q.silu(sum(xp[j:j + T] * w[:, j][None, :] for j in range(K)))
        kd = Hk * d
        q = y[:, :kd].reshape(T, Hk, d)
        k = y[:, kd:2 * kd].reshape(T, Hk, d)
        v = y[:, 2 * kd:].reshape(T, Hv, d)
        q = q / np.maximum(np.linalg.norm(q, axis=-1, keepdims=True), self.eps)
        k = k / np.maximum(np.linalg.norm(k, axis=-1, keepdims=True), self.eps)
        q = q / math.sqrt(d)
        짝 = np.arange(Hv) % Hk
        q, k = q[:, 짝], k[:, 짝]
        β = Q.sigmoid(b)
        gg = Q.softplus(a + g.풀기(p + "ssm_dt.bias").astype(f64)) * g.풀기(p + "ssm_a").astype(f64)
        S = np.zeros((Hv, d, d))
        o = np.empty((T, Hv, d))
        for t in range(T):
            S *= np.exp(gg[t])[:, None, None]
            kv = np.einsum("hij,hi->hj", S, k[t])
            δ = (v[t] - kv) * β[t][:, None]
            S += k[t][:, :, None] * δ[:, None, :]
            o[t] = np.einsum("hij,hi->hj", S, q[t])
        o = Q.rms(o, g.풀기(p + "ssm_norm.weight"), self.eps) * Q.sigmoid(z.reshape(T, Hv, d))      # 출력 게이트 σ(Qwen3.5 는 SiLU)
        return Q.선형(o.reshape(T, Hv * d), g, p + "ssm_out.weight")

    def 앞으로(self, ids):
        g, T = self.g, len(ids)
        x = np.tile(Q.풀어(g, "token_embd.weight", ids).astype(f64), (1, self.흐름))
        for l in range(self.L):
            if l in self.ple층:
                x = self.PLE(l, x, ids)
            h, w = self.섞기(x, f"blk.{l}.hc_attn")
            x = self.주입(x, self.선형어텐션(l, h, T) if self.선형층인가(l) else self.어텐션(l, h, T), w)
            h, w = self.섞기(x, f"blk.{l}.hc_ffn")
            x = self.주입(x, self.MoE(l, h), w)
        x, _ = self.섞기(x, "output_hc", 주입=False)
        이름 = "token_embd.weight" if self.묶인출력 else "output.weight"
        V = g.tensors[이름][1][1]
        로짓 = np.empty((T, V))
        for s in range(0, V, 16384):
            로짓[:, s:s + 16384] = x @ Q.풀어(g, 이름, np.arange(s, min(V, s + 16384))).astype(f64).T
        return 로짓


def 라마부르기(판):
    os.environ["GEULPU_LLAMA"] = 판
    sys.path.insert(0, os.path.join(ROOT, "재기"))
    import 라마 as LM                                               # noqa: E402
    return LM


def 라마로짓(lm, ids):
    lm.지우기()
    n = len(ids)
    for a in range(0, n, lm.n_batch):                               # 한 번에 n_batch 행까지
        b = min(n, a + lm.n_batch)
        lm.넣기(ids[a:b], list(range(a, b)), [0] * (b - a), [1] * (b - a))
        if a == 0:
            z = np.empty((n, lm.V), np.float32)
        z[a:b] = lm.모든로짓(b - a)
    return z


def 로그확률32(로짓):
    """로짓 [T][V] fp64 → 로그확률 fp32 — 행 묶음마다(어휘 24.8 만 · 행 수천의 fp64 사본을 여럿 두지 않게)."""
    out = np.empty(로짓.shape, np.float32)
    for a in range(0, 로짓.shape[0], 256):
        out[a:a + 256] = Q.로그소프트맥스(로짓[a:a + 256])
    return out


def 비교(p, z):
    """(KL(p ‖ z) 행마다, 1위 일치 수) — p 는 로그확률, z 는 로짓(행 묶음마다)."""
    kl = np.empty(p.shape[0])
    같 = 0
    for a in range(0, p.shape[0], 256):
        pp = np.asarray(p[a:a + 256], f64)
        r = Q.로그소프트맥스(np.asarray(z[a:a + 256], f64))
        kl[a:a + 256] = (np.exp(pp) * (pp - r)).sum(-1)
        같 += int((pp.argmax(1) == r.argmax(1)).sum())
    return kl, 같


채팅질문 = ["What is the capital of France? Answer in one sentence, then list three famous landmarks there.",
         "대한민국의 수도는 어디야? 한 문장으로 답하고, 그 도시의 유명한 곳 세 군데를 적어 줘.",
         "Write a Python function that returns the n-th Fibonacci number iteratively."]


def 채팅글(질문):
    """GGUF 의 채팅 템플릿이 사용자 메시지 하나 · 도구 없음 · 생각의 정도 기본(high)에 내는 글 + 생성 프롬프트(<think> 까지). BOS 는 없다."""
    return ("<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n"
            f"<|im_start|>user\n{질문}<|im_end|>\n<|im_start|>assistant\n<think>")


def 채팅라마(gguf, 판, N):
    """llama.cpp(플래시 어텐션 끔 · KV f32)가 채팅 프롬프트 셋을 그리디로 N 토큰 이어 쓴 것 — [(토큰열, 프롬프트 길이, 모든 행의 로짓)]."""
    import ctypes
    LM = 라마부르기(판)
    lm = LM.라마(gguf, n_ctx=512, n_batch=512, n_ubatch=512, n_seq_max=1, flash=0, kv형식=0)
    L = lm.L
    L.llama_model_get_vocab.restype = ctypes.c_void_p
    L.llama_model_get_vocab.argtypes = [ctypes.c_void_p]
    L.llama_tokenize.restype = ctypes.c_int32
    L.llama_tokenize.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int32, ctypes.POINTER(ctypes.c_int32), ctypes.c_int32,
                                 ctypes.c_bool, ctypes.c_bool]
    어휘 = L.llama_model_get_vocab(lm.model)
    경우 = []
    for 질문 in 채팅질문:
        글 = 채팅글(질문).encode("utf-8")
        buf = (ctypes.c_int32 * 1024)()
        ids = [int(x) for x in buf[:L.llama_tokenize(어휘, 글, len(글), buf, 1024, False, True)]]      # 특수 토큰을 푼다 · BOS 없음
        P = len(ids)
        lm.지우기()
        lm.넣기(ids, list(range(P)), [0] * P, [0] * (P - 1) + [1])
        for _ in range(N):
            t = int(np.argmax(lm.로짓(-1)))                              # 그리디
            ids.append(t)
            lm.넣기([t], [len(ids) - 1], [0], [1])
        경우.append((ids, P, 라마로짓(lm, ids)))
        print(f"프롬프트 {P} + 답 {N} 토큰 — 앞 {ids[:6]} … 답의 처음 {ids[P:P + 8]}", flush=True)
    lm.닫기()
    return 경우


def _수학일(인자들):
    """일꾼 프로세스 하나 — (gguf, 토큰열) → (로그확률 fp32, 라우팅, 고른 블록, 점수차)."""
    gguf, ids = 인자들
    m = 모델(gguf)
    p = 로그확률32(m.앞으로(ids))
    return (p, np.stack(m.라우팅), np.stack(m.블록) if m.블록 else None,
            np.stack(m.점수차) if m.점수차 else None)


def 남기기(작업, 앞, i, 라우팅, 블록, 차):
    np.save(os.path.join(작업, f"{앞}라우팅{i}.npy"), 라우팅)                   # [MoE 층][행][k]
    if 블록 is not None:
        np.save(os.path.join(작업, f"{앞}블록{i}.npy"), 블록)                  # [어텐션 층][행][512]
        np.save(os.path.join(작업, f"{앞}블록점수차{i}.npy"), 차)              # [어텐션 층][행]


def 채팅(gguf, 판, 작업, N, 일꾼):
    토큰파일 = os.path.join(작업, "채팅토큰.json")
    if "--saved-llama" in sys.argv:                                     # 앞의 --llama-only 가 남긴 토큰 · 로짓으로
        경우 = [(ids, P, np.load(os.path.join(작업, f"채팅라마{i}.npy")))
              for i, (ids, P) in enumerate(json.load(open(토큰파일, encoding="utf-8"))["경우"])]
    else:
        경우 = 채팅라마(gguf, 판, N)
        json.dump({"경우": [[ids, P] for ids, P, _ in 경우]}, open(토큰파일, "w", encoding="utf-8"))
        for i, (_, _, z) in enumerate(경우):
            np.save(os.path.join(작업, f"채팅라마{i}.npy"), z)
        if "--llama-only" in sys.argv:
            return
    t0 = time.time()
    일들 = [(gguf, ids) for ids, _, _ in 경우]
    if 일꾼 > 1:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(일꾼) as ex:
            결과 = list(ex.map(_수학일, 일들))
    else:
        결과 = [_수학일(a) for a in 일들]
    kls, 맞음, 행수 = [], 0, 0
    for i, ((ids, P, z), (p, 라우팅, 블록, 차)) in enumerate(zip(경우, 결과)):
        np.save(os.path.join(작업, f"채팅수학{i}.npy"), p)
        남기기(작업, "채팅", i, 라우팅, 블록, 차)
        kl, _ = 비교(p, z)
        답 = slice(P - 1, len(ids) - 1)                                  # 행 P − 1 … 끝 − 2 가 답 토큰을 예측
        같 = int((p[답].argmax(1) == np.array(ids[P:])).sum())
        kls.append(kl[답])
        맞음 += 같
        행수 += len(ids) - P
        print(f"경우 {i}: 답 구간 {len(ids) - P} 행: 수학 참조의 1위 = llama.cpp 의 그리디 {같}/{len(ids) - P} · KL 평균 {kl[답].mean():.3e} · "
              f"최대 {kl[답].max():.3e} | 프롬프트 구간 KL 평균 {kl[:P - 1].mean():.3e}", flush=True)
    평균 = float(np.concatenate(kls).mean())
    print(f"모두({time.time() - t0:.0f} 초): 답 {행수} 행 — 1위 = 그리디 {100 * 맞음 / 행수:.2f} % · KL 평균 {평균:.3e}")
    좋음 = 맞음 / 행수 >= 0.95 and 평균 < 0.01
    print("채팅 확인: 맞음" if 좋음 else "채팅 확인: 다름")
    sys.exit(0 if 좋음 else 1)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    gguf, 판, 작업 = sys.argv[1:4]
    os.makedirs(작업, exist_ok=True)
    인자 = lambda 이름, d: sys.argv[sys.argv.index(이름) + 1] if 이름 in sys.argv else d    # noqa: E731
    if "--chat" in sys.argv:
        return 채팅(gguf, 판, 작업, int(인자("--n", 100)), int(인자("--workers", 1)))
    if "--random" in sys.argv:
        n, 씨앗 = int(인자("--random", 48)), int(인자("--seed", 1))
        V = GR.GGUF(gguf).tensors["token_embd.weight"][1][1]
        토큰들 = [np.random.default_rng(씨앗 + i).integers(0, V, n).tolist() for i in range(2)]
    else:
        길이 = int(인자("--length", 2600))
        글들 = [sys.argv[i + 1] for i, a in enumerate(sys.argv) if a == "--text"] or [os.path.join(ROOT, "연구자안내.md")]
        import 품질 as QQ                                            # noqa: E402 — 텍스트 고르기 · llama.cpp 의 llama_tokenize
        어휘 = QQ.라마어휘(판, gguf)
        토큰들 = [어휘.토큰(QQ._글바이트(지정)[1], 길이) for 지정 in 글들]
    json.dump({"gguf": os.path.basename(gguf), "토큰": 토큰들}, open(os.path.join(작업, "토큰.json"), "w", encoding="utf-8"))
    if "--no-llama" not in sys.argv:
        LM = 라마부르기(판)
        n = max(len(t) for t in 토큰들)
        nb = min(max(64, n), 4096)
        lm = LM.라마(gguf, n_ctx=max(64, n), n_batch=nb, n_ubatch=min(nb, 512), n_seq_max=1, flash=0, kv형식=0)
        for i, ids in enumerate(토큰들):
            np.save(os.path.join(작업, f"라마{i}.npy"), 라마로짓(lm, ids))
        lm.닫기()
    m = 모델(gguf)
    print(f"{os.path.basename(gguf)}: 층 {m.L}(전체 어텐션 {sum(not m.선형층인가(l) for l in range(m.L))}) · 너비 {m.D} · 흐름 {m.흐름} · "
          f"헤드 {m.H}/{m.Hkv} × {m.hd} · 인덱서 {m.인덱서헤드} × {m.인덱서hd} · 예산 {m.예산} · PLE 층 {m.ple층}", flush=True)
    kls, 같음, 행수 = [], 0, 0
    for i, ids in enumerate(토큰들):
        t0 = time.time()
        m.라우팅, m.블록, m.점수차 = [], [], []
        p = 로그확률32(m.앞으로(ids))
        np.save(os.path.join(작업, f"수학{i}.npy"), p)
        남기기(작업, "", i, np.stack(m.라우팅), np.stack(m.블록) if m.블록 else None, np.stack(m.점수차) if m.점수차 else None)
        if "--no-llama" in sys.argv:
            print(f"경우 {i}: {len(ids)} 토큰 · {time.time() - t0:.0f} 초 — 1위(앞 8 행) {p[:8].argmax(1).tolist()}", flush=True)
            continue
        kl, 같 = 비교(p, np.load(os.path.join(작업, f"라마{i}.npy"), mmap_mode="r"))
        kls.append(kl)
        같음 += 같
        행수 += len(ids)
        print(f"경우 {i}: {len(ids)} 토큰 · {time.time() - t0:.0f} 초 — KL 평균 {kl.mean():.3e} · 최대 {kl.max():.3e} · 1위 일치 {같}/{len(ids)}",
              flush=True)
    if kls:
        평균 = float(np.concatenate(kls).mean())
        일치 = 같음 / 행수
        print(f"모두: KL 평균 {평균:.3e} · 1위 일치 {100 * 일치:.2f} %")
        print("수학 참조: 맞음" if 평균 < 0.01 and 일치 >= 0.95 else "수학 참조: 다름")
        sys.exit(0 if 평균 < 0.01 and 일치 >= 0.95 else 1)


if __name__ == "__main__":
    main()
