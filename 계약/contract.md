# The contract — what is lost, and only where

<!-- geulpu-doc v1.0.9+dev 2027-01-02 v0.5.0 2026-10-18 e6e6ce9dd8d29451 -->
<p><sub>Doc version <b>v1.0.9+dev</b> · 2027-01-02 · <a href="../docs/versions.md">Version index</a> · First seen v0.5.0 (2026-10-18)</sub></p>

*English version of [`문서/계약.md`](계약.md). Terms follow the [glossary](../docs/glossary.md).*

Every computation in GeulPU writes its precision into the source. The GPU is left no discretion — not the rounding mode, not the
order of additions, not approximate instructions — so under the same contract the GPU result is **bit-identical** to the CPU
reference implementation ([`계약/정수계약.py`](정수계약.py)), and identical whichever way it is computed (all at once, in
pieces, one token at a time, as a conversation, batched, or in the megakernel). Loss happens only at the places written below.

## 0. The PTX contract — what the compiler promises

- float32 additions, subtractions and multiplications are emitted with an explicit rounding mode (`.rn`), so the driver cannot fuse a
  multiply and an add into an FMA. A fused multiply-add exists only where the source writes `곱해더하기` (fma).
- No approximate instructions (`ex2.approx` …). exp is a written polynomial ("written exp", below).
- **float32 rule R — subnormal flush** (stage 31 — [`문서/31단계.md`](https://github.com/wwoosshh/GeulPU/blob/main/문서/31단계.md)). Every float32 operation below follows this
  rule: multiplication, addition, subtraction, fma, division and square root — everywhere this document says "IEEE rounding".
  - A subnormal input (magnitude above 0 and below 2⁻¹²⁶) is read as a zero of the same sign.
  - The result is rounded to a 24-bit significand with an unbounded exponent (round to nearest, ties to even). If its magnitude is
    below 2⁻¹²⁶, it becomes a zero of the same sign.
  - fma does not round the product.

  A module's source declares the rule with `(* 비정규수버림 *)` ("flush subnormals"), and the PTX backend then adds `.ftz` to every
  float32 operation. It adds `.ftz` only when the source declares it, which keeps PTX contract P2. Three paths were checked to follow
  exactly this rule down to the boundary values:
  - NVIDIA's Vulkan driver, which cannot preserve subnormals;
  - Intel's Vulkan driver, in its default and flush modes;
  - PTX `.ftz`.

  That is what lets CUDA and Vulkan produce the same bits. Real model outputs are unchanged by the switch (checked in stage 31).
- A float → int conversion that overflows sets the module's error cell — there are no silent values. Tests require the error cell
  to stay 0.

## 1. The integer block contract — linear layers (two digits)

Weights are the model file's integers and block scales exactly as stored (Q8_0 · Q4_0 here; k-quants in 1.1). An activation row x
is split into blocks of 32 values, and for each block:

1. E = ⌊log₂ max_k |x_k|⌋, clamped to [−98, 100] (an all-zero block uses −98).
2. n_k = round-to-nearest-even(x_k · 2^(13 − E)), |n| ≤ 2¹⁴, written as two balanced base-256 digits: n = 256·D₁ + D₀ with
   D₀ ∈ [−128, 127], D₁ ∈ [−64, 64].
3. S_j = Σ_k D_j,k · q_k,n — an **exact** integer sum on integer tensor cores (prefill) or with dp4a (decode); exact sums do not depend on
   the order of addition. For Q4_0, q is the nibble − 8.
4. v_j = S_j · 2^(8j + E − 13) (exact), u = v₁ + v₀ (one rounding), and y ← fma(u, d_b,n, y) over blocks b in ascending order; the
   output is y + bias.

The activation grid is 2⁻¹⁴ of the block maximum — 128 times finer than llama.cpp's re-quantization of activations to 8 bits (2⁻⁷).
(A four-digit variant with a 2⁻²⁹ grid is also part of the contract and was used for GPT-2 in the early stages.)

**Q5_0** (0.24.0 24-2 — Kanana-2's `attn_k_b`): a block of 32 = fp16 scale d · 32 high bits (4 bytes) · 16 bytes of nibbles,
q_j = (nibble | high bit · 16) − 16 ∈ [−16, 15] (unpacked like llama.cpp's dequantize_row_q5_0) — the Q8_0 formula of steps 1 – 4 as it is.
The engine converts the blocks to Q8_0 when it loads them (q fits in int8, so the values are the same).

**Q4_1** (v1.0.1, selected FFN down projections in Gemma 4 Q4_0 files) stores fp16 scale d and minimum m
followed by 16 bytes of nibbles per 32 weights. The low nibbles give the first 16 integers and the high nibbles give
the next 16. Each weight is d · q + m with q in [0, 15]. Accumulate the d and m terms in the same order as Q5_1 below.

**Q5_1** (v1.0.1, mixed Gemma 3 files) stores fp16 scale d and minimum m, four bytes of high bits and
16 bytes of nibbles per 32 weights. Combine the bits in Q5_0 order to obtain q in [0, 31]. Each weight is d · q + m.
Use the u and w of Q5_K in section 1.1. Accumulate y ← fma(u, d, y), then y ← fma(w, m, y) for each block in order.

### 1.1 k-quants (stage 26)

Weights are the file's integers and scales as stored. Activations are the same 32-value blocks with two digits as above.

- **Q4_K · Q5_K** (super-block of 256 = eight sub-blocks of 32; half-precision d and m; per sub-block 6-bit s_j and t_j unpacked as
  llama.cpp's `get_scale_min_k4`; q ∈ [0, 15] and [0, 31]): a_j = d · s_j and b_j = m · t_j (both exact in float32). For activation
  block j (= sub-block j): S_j = Σ_k n_k · q_k and T_j = Σ_k n_k (exact integers, |S| < 2²⁴), u_j = S_j · 2^(E − 13) and
  w_j = T_j · 2^(E − 13) (exact). One chain in ascending j: **y ← fma(u_j, a_j, y), y ← fma(−w_j, b_j, y)**; output = y + bias.
- **Q6_K** (super-block of 256 = sixteen sub-blocks of 16; half-precision d; signed 8-bit s_k; q ∈ [0, 63]): a_k = d · s_k (exact). For
  each sub-block k, S_k = Σ n · (q − 32) over its 16 values (exact, |S| ≤ 2²³), u = S_k · 2^(E − 13), and **y ← fma(u, a_k, y)** in
  ascending k.
- **IQ4_XS** (GeulPUv2 0.11.0, step 1-6c — super-block of 256 = eight sub-blocks of 32; half-precision d; a 6-bit ls_j per sub-block (a nibble
  of scales_l plus two bits of scales_h); a 4-bit index per value into the codebook c ∈ {−127, −104, −83, −65, −49, −35, −22, −10, 1, 13,
  25, 38, 53, 69, 89, 113} — unpacked as llama.cpp's dequantize_row_iq4_xs): a_j = d · (ls_j − 32) (exact). Because |c| ≤ 127 the
  formula is section 1's Q8_0 one with q = c and block scale a_j (S_j per digit, one rounding in u = v₁ + v₀ — a single-digit sum of
  n · c can exceed 2²⁴).
- **Embedding** from a k-quant token table: Q4_K · Q5_K give a_j · q − b_j (the product is exact; one rounding at the subtraction),
  Q6_K gives a_k · (q − 32) (exact), IQ4_XS gives a_j · c (exact).
- Each matrix may use its own format (Q4_K_M mixes Q4_K and Q6_K, for example); Q8_0 · Q4_0 models keep the formula of section 1.

How the kernels reach these values is free as long as the bits are the same. Since stage 27:

- Q4_0 and Q4_K tiles get u with a **magic-number accumulator**. Let M = 1.5 · 2²³ · 2^(E−13) (its bit pattern is already in the
  block info). The digit-1 integer MMA's sum s₁ gives C = 256·s₁ + bits(M) (Q4_K: bits(M) − 8T), which is the start value of the
  digit-0 integer MMA's accumulator. Read as a float, the result is M + S·2^(E−13) (Q4_K: M + (S − 8T)·2^(E−13)) — exact, because
  |S| ≤ 2²² (Q4_0) and |S − 8T| ≤ 2²² (Q4_K) keep it inside M's binade — and subtracting M (Q4_K: M − 8T·2^(E−13)) gives u
  exactly. The per-element int → float conversion and scale multiplication disappear. Q8_0 · Q5_K · Q6_K sums can exceed 2²², so
  they keep the plain path.
- Q6_K tiles use one m16n8k16 integer MMA per 16-value sub-block with B = 4(q − 32) and the scale a/4: S′ = 4S and
  fma(4u, a/4, y) = fma(u, a, y) exactly.
- (GeulPUv2 0.11.0, step 1-1 — CUDA modules) Two-digit Q4_K · Q5_K tiles no longer add the row sum T with integer MMAs: the kernel
  that produced the linear layer's input also writes T per block after the info words (the row-sum plane), and the tile
  reads it. T is an exact integer, so the value is the same. Two-digit Q8_0 tiles compute the epilogue as
  fma(float(T) · P, d, y): u = float(T) · P is exact (|u| ≥ 2⁻¹¹¹ when T ≠ 0), and the product inside the fma is the same
  real number as in the stage-31 form fma(float(T) · 2⁻²⁴, (P · 2²⁴) · d, y), so the bits are the same.

Neither changes a single output bit — the stage-27 tests compare against the same CPU reference.

### 1.2 Fast contract F1 — one-digit activations in linear layers (GeulPUv2 stage 2, [`문서/2단계.md`](../문서/2단계.md))

Fast-mode modules (`커널생성 … --빠른`) keep the activations of the linear layers — the tile, row and row-tile kernels, the logit kernel,
and the conversions that feed them (convert, RMS spread, SwiGLU and the merge's epilogue) — as **one digit**. Attention (RoPE's q, the
KV cache and the e inside attention) keeps the two digits of section 2.

1. E = ⌊log₂ max_k |x_k|⌋, and **if max · 2^(6 − E) < 127.5 then E ← E − 1** (on the float's bits: 23-bit mantissa < 0x7F0000). Then
   clamp E to [−98, 100].
2. n_k = round-to-nearest-even(x_k · 2^(5 − E)), |n| ≤ 127 — one digit (D₀ = n). The block maximum lands in 64 … 127.
3. S = Σ_k n_k · q_k,n (exact integer sum — |S| < 2²² in every format), u = S · 2^(E − 5) (exact); after that the formulas and order of
   sections 1 and 1.1 (for Q4_K · Q5_K, w = T · 2^(E − 5)).

- Domain: block maximum |x| < 2¹⁰¹ (above it |n| would exceed 127 — two digits have the same property above 2¹⁰¹, and real
  activations never get there).
- The step is (0.996, 1.992] times llama.cpp's block maximum / 127 (its 8-bit activations) — about 2.15 times the error variance. The
  exact mode's step is 1/128 – 1/256 of that.
- Determinism, bit equality with the CPU reference and path invariance stay (exact integer sums in a fixed order). The CPU reference
  is `정수계약.자리로 · 행렬곱블라스 · 행렬곱K · 행렬곱K블라스` with `자리수=1`.
- How the kernels get there: with one digit every format keeps |S| < 2²², so the magic-number accumulator above also serves Q8_0,
  Q5_K (centred by 8 like Q4_K — |S − 8T| ≤ 32·127·23) and Q6_K (per half — |4S| ≤ 16·127·128). The output bits are the same (the
  kernel tests compare them with the CPU reference).

### 1.3 16-bit block weights — F16 · BF16 · F32 (0.12.0 12-3b, [`문서/블록조합.md`](../문서/블록조합.md))

Unquantized weights (F16, BF16, F32) are converted at load time into the 16-bit format of the activations in section 1 (two 8-bit
digits). **This conversion is the only loss.**

1. Each weight row (one output) is split along the depth into 32-value blocks: E_w = ⌊log₂ max|w|⌋ (clamped to [−98, 100]; −98 when the
   maximum is 0), n_w = round-to-nearest-even(w · 2^(13 − E_w)), |n_w| ≤ 2¹⁴. A depth that is not a multiple of 32 is padded with zeros
   (zeros change neither the block maximum nor the sums). F16 values of at least 1/8 of the block maximum and BF16 values of at least
   1/64 of it are unchanged; only smaller values are rounded to the step 2^(E_w − 13).
2. Exact mode: for each block b, T = Σ_k n_x,k · n_w,k (activations n_x = 256·D₁ + D₀ — an exact integer sum, |T| ≤ 2³³),
   u = float32(T) (one rounding), part = u · 2^(E_x,b − 13) (a power-of-two product — exact, rule R), y ← fma(part, 2^(E_w,b − 13), y) in
   ascending b, output = y + bias.
3. Fast mode (section 1.2 — one-digit activations n_x = D₀): |T| < 2²⁶, part = u · 2^(E_x,b − 5); everything else is the same.
4. Embeddings (token → activation) use the file's values as they are (F16 and BF16 → float32 is exact). When the output weights are
   tied to the embeddings, the logit matmul uses the format of item 1.
5. Integer sums do not depend on order, so tensor-core matmuls (four digit pairs — the exact sum 2¹⁶ S₁₁ + 2⁸(S₁₀ + S₀₁) + S₀₀) and dp4a
   give the same bits. The CPU reference is `정수계약.가중치16 · 행렬곱16`.

### 1.4 BF16 tensor cores — fast mode for 16-bit weights (GeulPUv2 BF16 matmul, [`문서/BF16행렬곱.md`](../문서/BF16행렬곱.md))

*B1 (2026-12-08) — the contract and its CPU reference. The kernels that compute it come in B2.*

This contract computes fast mode for 16-bit weight files (BF16) on CUDA sm_80 and newer. Unlike 1.2 and 1.3 it uses the tensor cores'
floating-point matmul as it is, so the bits differ between GPU families — they are the same within a family, and there is a CPU
reference for each family.

1. The input x of a linear layer (float32) is converted to bf16 (round to nearest, ties to even — `cvt.rn.bf16x2.f32`, subnormals kept).
   Weights are the file's BF16 values as they are.
2. For each output cell (row r, column n): starting from c = +0, the depth is taken in groups of 16, j = 0, 1, … in order,
   c ← MMA(group j of x_r, group j of w_n, c); output = c + bias (a rule-R addition). The depth is never split into separately summed
   parts. A depth that is not a multiple of 16 is padded with zeros.
3. **MMA(a, b, c)**: write each value as x = s · 2^e (s ∈ [1, 2) for normal numbers; e = −126 when |x| < 2⁻¹²⁶); a product term is
   (s_a · s_b, e_a + e_b) (the product is exact), the c term is (s_c, e_c), and a zero term gets exponent z. Each term is aligned to the
   largest exponent E and truncated toward zero to an integer s · 2^(e − E + F); the sum × 2^(E − F) is rounded toward zero to float32
   (subnormals in steps of 2⁻¹⁴⁹). −0 becomes +0.
   - Family H (Hopper · Blackwell — sm_90 and newer; `mma.sync` and `wgmma` agree): 16 products at once, F = 25, z = −133.
   - Family A (Ampere · Ada — sm_80 · 86 · 89): 8 products twice (the first output is the second c), F = 24, z = −132.

   This is the same formula as the public bit model MMA-Sim (MIT — `t_fdpa`). It matches the hardware bit for bit on an H100 NVL MIG
   slice (family H — `mma.sync` 524,288, `wgmma` 4,194,304 and 4,096-deep chains 8,192 outputs) and an RTX 4070 Ti (family A — 286,976
   outputs). On the same inputs the two families differ in 12–22 % of the outputs.
4. **Path invariance**: an output cell depends only on its own row and column, so prompts, decode steps, speculative verification and
   rows batched from several requests give the same bits (within one family — mixing `mma.sync` and `wgmma` included).
5. Inputs are assumed to contain no NaN or infinity (activations and weights never do), and the sums are assumed not to overflow float32.

- On sm_70 (V100 — no bf16 tensor cores) and on Vulkan devices, fast mode for 16-bit files keeps the integer contract of 1.2 and 1.3.
  Module names and reproduction files (module hashes) tell which contract computed a run.
- Determinism holds within a GPU family — the fast-mode promise (the same values on the same machine). Exact mode (1 and 1.3) still
  gives the same bits on every machine.
- The CPU reference is `정수계약.BF16로 · 텐서곱합 · 행렬곱BF16` (families `"H"` and `"A"`).

## 2. The integer KV contract — attention

The q · k · v of the attention projection are converted with the same rule as section 1 (32-value blocks along the head dimension,
two digits and an exponent byte), and keys and values are cached in that form. For one query at position p, attention proceeds over
chunks of 64 keys:

1. Score s_t = 0.125 × Σ_b (u_b,t × 2^(E_q,b − 13)) × 2^(E_k,t,b − 13) (head size 64; head 128 below), where u_b,t is the exact integer sum over the four digit pairs
   (2¹⁶S₁₁ + 2⁸(S₁₀ + S₀₁) + S₀₀) rounded once to float32. Masked keys (t > p) get −3 × 10³⁸.
2. m = max s_t and e_t = written_exp(s_t − m). **Written exp**(x): n = round(x · log₂e), r = x − n·C₁ − n·C₂ (two fmas),
   p = 1 + r + r²·(c₀ + r·(c₁ + … + r·c₅)) (Cephes expf coefficients as an fma chain), result = p · 2ⁿ, and 0 for x < −87.3. Every
   operation is an IEEE float32 operation, so the CPU produces the same bits.
3. l = float32(Σ_t round(e_t · 2²³)) × 2⁻²³ — summed exactly as integers, then rounded once.
4. Output o_d: per 32-key block j, e′_t = e_t × 2^(E_v − 13) is written as two digits, u_j,d = float32(Σ_t n_e,t · n_v,t,d) (exact sum,
   one rounding), and o_d = u₀,d × 2^(E_e,0 − 13) + u₁,d × 2^(E_e,1 − 13) (one rounding).
5. Key tiles are merged as in section 3. The output O / L goes straight into two digits for the output projection.

Because integer sums do not depend on their order, prefill (tensor-core MMA) and decode (dp4a) produce the same bits — this follows
directly from the contract.

### 2.1 Fast KV contract F1A′ — 8-bit KV (GeulPUv2 ③b-2, [`문서/긴문맥.md`](../문서/긴문맥.md))

With the fast mode's 8-bit KV cache setting on, keys and values are cached as 8-bit integers with a float32 scale, and attention
multiplies those integers directly. The 16-bit format (two 8-bit digits) of q and e′, the max m, e_t, the sum l and the two-level merge
(section 3) are as in section 2.

1. Storage: per block of 32 values along the head dimension, s = max|x| / 127 (float32 division, one rounding). If s > 0, n is the
   integer nearest to the float32 quotient x / s (one rounding; ties to even) and |n| ≤ 127; if s = 0, n = 0. The cache holds n (int8)
   and s (float32).
2. Score: per block b, u_b,t = float32(Σ n_q · n_k) — the exact integer sum of the 32 products of q's 16-bit-format integer
   n_q = 256·D₁ + D₀ and the key's n (|sum| < 2²⁶), converted to float32 (one rounding). With a_b,t = u_b,t × 2^(E_q,b − 13) (a power-of-two
   product), z ← a_0,t × s_k,t,0, then z ← fma(a_b,t, s_k,t,b, z) for b = 1, 2, … in order, and s_t = z × c (c = 0.125 for head size 64,
   the c of section 4 for head size 128). Masked keys (t > p) get −3 × 10³⁸.
3. Output o_d (d in value block b): e′_t = e_t × s_v,t,b (one rounding) is converted per 32-key block j to the 16-bit format (integer
   n_e,t, exponent E_e,j) as in section 2 step 4; u_j,d = float32(Σ_t n_e,t · n_v,t,d) (exact integer sum, |sum| < 2²⁶, one rounding),
   and o_d = u₀,d × 2^(E_e,0 − 13) + u₁,d × 2^(E_e,1 − 13) (one rounding).

All float32 operations follow rule R. The only difference from section 2 is that the float32 scale s takes the place of the power-of-two
factor 2^(E − 13) of keys and values; the order of operations is the same. Because keys and values have one digit, the tensor-core MMAs
drop from four digit pairs to two. With power-of-two scales and values of ordinary size, the result is bit-identical to the ③b-1
emulation (the dequantized value n · s written in the 16-bit format). The two differ only in tiny values: an all-zero block has s = 0, so
its contribution is exactly 0, while the 16-bit format keeps it as a value with exponent −98, and the 16-bit format's exponent does not go
below −98. [`시험/계약자체.py`](../시험/계약자체.py) checks the storage, the match with the emulation, and a computation that follows this
section's text row by row.

### 2.2 Fast attention contract F2 (GeulPUv2, [`문서/빠른어텐션.md`](../문서/빠른어텐션.md))

The fast mode's KV cache setting "8-bit · fast attention" (kernel generator `--빠른 --F2` — head size 128). Keys are as in 2.1 (int8 and a
float32 scale per 32 values); what differs is the scale of q and of the values, the unit of the scores and of the exponential, and the
probabilities of the weighted sum.

1. **q**: the 16-bit format (two 8-bit digits) with one exponent E_q per head (128 values) — E_q = ⌊log₂ max_d |q_d|⌋ (clamped to
   [−98, 100]; −98 if the maximum is 0), n_q,d = nearest integer of q_d · 2^(13 − E_q).
2. **Values**: int8 with one float32 scale per head (128 values) — s_v = max_d |v_d| / 127 (float32 division, one rounding); if s_v > 0,
   n is the integer nearest to the float32 quotient v / s_v (ties to even), else 0. The cache's scale slots [position][4] hold the same
   value four times (the layout of 2.1).
3. **Score** (log₂ units): per block b, u_b,t = float32(Σ n_q · n_k) (the exact integer sum of 2.1, one rounding); z ← u_0,t × s_k,t,0,
   then z ← fma(u_b,t, s_k,t,b, z) for b = 1, 2, 3 in order, and s_t = z × q_c with q_c = 2^(E_q − 13) × c′ (exact),
   c′ = float32(float32(1/√128) × float32(log₂e)) = 0x3E0293EE. Masked keys (t > p) get −3 × 10³⁸.
4. **exp2** (x ≤ 0): x_c = max(x, −126), t = x_c + 1.5 · 2²³ (rounded to the nearest integer), r = x_c − (t − 1.5 · 2²³) (exact — |r| ≤ ½),
   p = the fma chain (((((c₅ · r + c₄) · r + c₃) · r + c₂) · r + c₁) · r + 1) with c_k = float32((ln 2)^k / k!) (c₁ … c₅ = 0x3F317218 ·
   0x3E75FDF0 · 0x3D635847 · 0x3C1D955B · 0x3AAEC3FF), and the result's bits = p's bits + (t's bits ≪ 23) (mod 2³² — adds n to the
   exponent).
5. **Tile** (64 keys): m = max_t s_t, e_t = exp2(s_t − m) (0 for masked keys), l as in section 2 step 3 (integer sum).
   e′_t = e_t × s_v,t (one rounding). Per row, from the tile's largest e′: E = ⌊log₂ max_t e′_t⌋ (the two-digit rule — [−98, 100], −98 if
   0), n_t = nearest integer of e′_t · 2^(13 − E) ∈ [0, 2¹⁴], U_d = float32(Σ_t n_t · n_v,t,d) (the exact integer sum over the tile's 64
   keys, one rounding), P = 2^(E − 13).
6. **Merge** (the two levels of section 3 — the exponential is exp2): the group's first tile gives (M, L, O) = (m, l, fma(U, P, +0)); for
   each following tile M′ = max(M, m), α = exp2(M − M′), β = exp2(m − M′), L ← fma(l, β, L · α), O ← fma(U, float32(P · β), O · α), M ← M′.
   Groups merge with section 3's formulas using exp2. The output is O / L.

All float32 operations follow rule R; determinism, bit identity with the CPU reference and path invariance hold as before. The operations
differ from 2.1, so the output bits differ. The four value blocks share one set of e′ digits (2.1 makes one per block), the weighted sum
converts integers to float32 once per 64 keys (2.1: per 32) and the exponential is shorter — prompt attention runs about a third fewer
instructions. The CPU reference is `어텐션F2` in [`계약/정수계약.py`](정수계약.py) (`F2 = True`).

**F2B** (0.11.0, step 1-4 — fast attention for the qwen3 architecture, kernel generator `--빠른 --F2B`): only q in steps 1 and 3 differs
from F2 — q keeps one exponent per block of 32 values (E_q,b) as in 2.1 (the two digits of 1.2), and the score uses, per block b,
w_b,t = u_b,t × 2^(E_q,b − 13) (exact), z ← w_0,t × s_k,t,0, then z ← fma(w_b,t, s_k,t,b, z), and s_t = z × c′ (c′ = 0x3E0293EE as above).
Values, exp2, the tile and the merge are those of F2. After Qwen3's per-head normalization (4.6) the blocks of q differ in size, and with
one exponent per head (Q1E) the top-1 agreement of quality bar B″ fell short ([`문서/빠른어텐션.md`](../문서/빠른어텐션.md), step 1-4).
The CPU reference sets `F2 = True` and `F2B = True`.

### 2.3 Tensor-core attention — fast mode for 16-bit files (GeulPUv2, [`문서/텐서코어어텐션.md`](../문서/텐서코어어텐션.md))

*A1 (2026-12-10) — the contract and its CPU reference. The kernels that compute it come in A3.*

In fast mode for 16-bit files (BF16) whose linear layers use contract 1.4 (CUDA sm_80 and newer, 16-bit KV), this contract computes
attention (head size 128) with the tensor cores' F16 products and float32 accumulation. As in 1.4, the bits differ between GPU families
(they are the same within a family, and there is a CPU reference for each family).

1. **F16**: queries, keys (after RoPE) and values are converted from float32 to F16 (round to nearest, ties to even — `cvt.rn.f16.f32`,
   F16 subnormals kept). Keys and values are cached as those F16 values. If a finite value overflows to infinity (|x| ≥ 65,520), the
   module's error cell is flagged (bit 4 — as in section 0, there are no silent values). The output of that computation is outside the
   contract.
2. **MMA**: as in 1.4 step 3 (the group size, F and z of families H and A). An F16 operand with |x| < 2⁻¹⁴ is written with e = −14 (F16
   subnormals — bf16 and float32 use −126).
3. **Score** (log₂ units): for each cell (query p, key t), starting from c = +0, the depth of 128 is taken in groups of 16, j = 0 … 7 in
   order, c ← MMA(group j of q, group j of k_t, c), and s_t = c × c′ (c′ = 0x3E0293EE of 2.2). Masked keys (t > p) get −3 × 10³⁸.
4. **Tile** (64 keys): m = max_t s_t, e_t = exp2(s_t − m) (2.2 step 4 — 0 for masked keys), l as in section 2 step 3 (integer sum).
   P_t = F16(e_t) (the rounding of step 1 — e_t ≤ 1, so it never overflows).
5. **Weighted sum**: for each cell (query, d), starting from U = +0, the tile's 64 keys are taken in groups of 16, i = 0 … 3 in order,
   U ← MMA(group i of P, group i of v_d, U). Masked keys and keys past the end of the text contribute zero terms (P = 0).
6. **Merge**: 2.2 step 6 with P = 1 — the group's first tile gives (M, L, O) = (m, l, U); for each following tile M′ = max(M, m),
   α = exp2(M − M′), β = exp2(m − M′), L ← fma(l, β, L · α), O ← fma(U, β, O · α), M ← M′. Groups merge with section 3's formulas using
   exp2. The output is O / L.
7. **Path invariance**: an output cell depends only on its query and the keys and values, and the order of the groups is fixed, so
   prompts, decode steps, speculative verification and rows batched from several requests give the same bits (within one family).

- Float32 operations (c × c′, exp2, the merges and the division) follow rule R. Inputs are assumed to contain no NaN or infinity (1.4
  step 5).
- Unchanged: exact mode (section 2), 8-bit KV (2.1 and 2.2), quantized files, and sm_70 (V100) and Vulkan, which keep section 2.
- Family A's f16 → float32 mma matched MMA-Sim's Ada model (ported to SPIR-V as an emulation) bit for bit in 134,217,728 outputs on an
  RTX 4070 Ti (llama.cpp reproduction step 3-2 — [`문서/라마재현.md`](../문서/라마재현.md)). Family H's F16 MMA matched this reference bit for bit on the
  H100: 524,288 `mma.sync` outputs, 4,194,304 `wgmma` outputs, the depth-128 score chain and the attention tile kernel over 1,024 tiles
  (m, l and U) showed 0 differing bits, and `wgmma` = `mma.sync` on the same inputs (4,194,304 outputs — [`문서/텐서코어어텐션.md`](../문서/텐서코어어텐션.md)
  'A2 — 결과', 2026-12-10).
- The CPU reference is `정수계약.F16로 · F16넘침 · 텐서곱합` (`형식="f16"`) and `어텐션F16` (`F16어텐션 = "H"` or `"A"`).

## 3. Two-level merge (stage 13)

Key tiles (64 positions each) are grouped (16 tiles = 1024 positions; group g covers positions [1024g, 1024g + 1024)):

1. Within a group, tiles are merged in order into a group state (M_g, L_g, O_g) (the group's first tile is the initial value).
2. Groups are merged in order g = 0, 1, … with the same formula (the first group is the initial value).

The merge (both levels): M′ = max(M, m), α = written_exp(M − M′), β = written_exp(m − M′), L ← fma(l, β, L·α), O ← fma(o, β, O·α).
Group boundaries depend only on positions, so every way of computing gives the same bits. Up to position 1024 there is one group and
this equals the one-level merge of stages 9–12. Keeping only group states in global memory lets one (row, head) be split across blocks —
the reason short prompt chunks at long contexts became fast. Accuracy is unchanged (median error against fp64, new / old: 1.0003× and 0.9994×).

## 4. Llama-family blocks (stage 14 — Qwen2)

1. **RMSNorm** (one row of width D): lane t (0 … 255) sums p_t = Σ_{c ≡ t (mod 256)} x_c · x_c (ascending c, rounding at every product
   and sum); the 256 partial sums are reduced in halves from 128 down to S; r = 1 / sqrt(S / D + eps) (IEEE round-to-nearest);
   y_c = (x_c · r) · w_c. When the next operation is a linear layer, y goes straight into two digits.
   eps is a module constant and must equal the GGUF's `layer_norm_rms_epsilon` — for Qwen2 either float32(10⁻⁶) = 0x358637BD (modules
   qwen2… — Qwen2.5, R1-Distill-Qwen-7B) or float32(10⁻⁵) = 0x3727C5AC (modules qwen2e5… — R1-Distill-Qwen-14B, `커널생성 qwen2e5큰`);
   other values are refused (#16).
2. **RoPE** (NeoX, rotate-half): the cos · sin table [position][32] holds correctly rounded float32 values (θ_i = θ^(−2i/64) correctly
   rounded in fp64, angle = position · θ_i as an fp64 product, cos and sin correctly rounded to float32 — independent of the platform's
   math library; computed with Python's standard `decimal`). x′_i = fma(x_i, cos, −(x_{i+32} · sin)), x′_{i+32} = fma(x_{i+32}, cos,
   x_i · sin), applied to q and k after the bias. Then q goes to two digits and k · v to the integer KV cache.
3. **SwiGLU**: e = written_exp(0 − |g|); s = g / (1 + e) if g ≥ 0, else (g · e) / (1 + e); h = s · u (IEEE rounding at each operation).
   h goes into two digits for the down projection.
4. **GQA**: query head h reads the cache of KV head ⌊h / (query heads / KV heads)⌋ — the attention contract (sections 2 · 3) is unchanged.
5. Linear layers without a bias (o · gate · up · down · logits) add a bias of 0. The embedding is the token table's q · d (exact); there
   is no position embedding.
6. **Per-head Q · K normalization** (stage 37 — Qwen3): after the q · k · v linear layers (models without biases add 0, as in 5) and
   before RoPE, every q head and every k head (one head of one row = 128 values x_0 … x_127) gets the RMSNorm of 1 with D = 128. Each
   lane t < 128 holds one value and the stride-128 add is +0, so it reads: p_t = x_t · x_t, reduced in halves with strides h = 64, 32, …, 1 down to S
   (p_t ← p_t + p_{t+h}); r = 1 / sqrt(S / 128 + eps); y_t = (x_t · r) · w_t. The weights w are the layer's `attn_q_norm` ·
   `attn_k_norm` (128 float32 values shared by all heads); eps is the model's (it must equal the generator's constant). v is not
   normalized. RoPE (head size 128, item 2 below) and the integer KV cache follow unchanged. The kernel gives lane l the values
   d = l + 32·i (i = 0 … 3), so the stride-64 step is two adds (p_l + p_{l+64}, p_{l+32} + p_{l+96}), the stride-32 step adds those two, and xor
   shuffles 16 · 8 · 4 · 2 · 1 finish the reduction — bit-identical to the order above (checked over 4,096 heads in the contract self-test).
7. **The llama architecture** (stage 39 — Llama 3.1 · 3.2 · Mistral v0.3): the block is items 1 – 5 unchanged (no biases — 0 is
   added), head size 128 (below). Three things differ:
   1. **q · k row restore**: the GGUF converter (the permute in llama.cpp's `convert_hf_to_gguf.py`) stores the original row
      h · 64 + j of each head (128 rows; h ∈ {0, 1}, j < 64) at file row 2j + h. When the weights are loaded, new row j (< 64) of each
      head takes file row 2j and new row 64 + j takes file row 2j + 1 (q per query head, k per KV head — the quantized rows are moved
      as they are; every row is quantized on its own, so the values are unchanged; biases, if any, move with them). RoPE then uses
      item 2 of head size 128 below (pairs (i, i + 64)) unchanged, and the KV cache holds the channels in the original (HF) order.
   2. **RoPE scaling factors**: if the GGUF has `rope_freqs.weight` (64 positive float32 values f_i), θ′_i = θ_i / f_i (one fp64
      division, correctly rounded), angle = position · θ′_i (fp64 product), cos and sin correctly rounded to float32 (decimal).
      Without it, θ′_i = θ_i. A `rope.scaling.type` other than none is refused.
   3. **eps**: RMSNorm eps = 10⁻⁵ (the module constant float32(10⁻⁵) = 0x3727C5AC — it must equal the GGUF's value). The formula
      is item 1 unchanged. GeulPUv2 0.12.0, step 12-1b — a llama model with eps 10⁻⁶ (MiniCPM5) uses float32(10⁻⁶) = 0x358637BD (modules
      llamae6… — `커널생성 llamae6큰`; the marker kernel eps6표시 at the end of the module lets the engine check it against the file).

8. **YaRN position scaling** (GeulPUv2 ③a — Qwen2.5 7B and larger · Qwen3, [문서/긴문맥.md](../문서/긴문맥.md), Korean): on only
   when the context (max length) exceeds the GGUF's position count (`context_length` — Qwen2.5 32,768 · Qwen3 40,960); the factor s
   is the smallest of 2 · 4 that covers the context (original length L = 32,768, context limit 131,072). Only for architecture qwen2
   (width 3,584 or more) · qwen3 (a GGUF whose `rope.scaling.type` is present and not none is refused for every architecture — #17). When on, only the RoPE table changes
   (kernels unchanged):
   1. **Bounds**: c(β) = hd · ln(L / (β · 2π)) / (2 · ln θ), computed in double-double and correctly rounded to fp64 — low = ⌊c(32)⌋,
      high = ⌈c(1)⌉, clamped to [0, hd − 1] (if equal, high += 0.001). Within 10⁻⁶ of an integer it stops. (θ = 10⁶ · hd = 128 ·
      L = 32,768 give low 23 · high 40 — pairs 24 … 39 are mixed.)
   2. **Frequencies**: r_i = (i − low) / (high − low) (one fp64 division) clamped to [0, 1], g_i = r_i / s + (1 − r_i) (fp64 division,
      subtraction and addition — in this order), θ′_i = θ_i · g_i (one fp64 product — θ_i as in item 2 of head size 128). Pairs with
      r_i of 0 or 1 get g_i = 1 or 1/s exactly.
   3. **Magnitude**: m = 0.1 · ln s + 1 (ln s correctly rounded to fp64, one fp64 product and one fp64 sum — 1.0693147180559945 and
      1.138629436111989 for s = 2 and 4). The cos and sin tables hold float32(m · cos(position · θ′_i)) and float32(m · sin(...)) — the
      angle is one fp64 product, and the exact product m · cos is correctly rounded once (q and k are both scaled by m — the attention
      temperature). This is the formula of transformers' `_compute_yarn_parameters` (Qwen's config `rope_scaling: {type: yarn, factor,
      original_max_position_embeddings}`) and llama.cpp's rope_yarn, pinned down in fp64.
   4. A server with YaRN on puts `YaRN s×L` into the prompt cache's chunk names (the KV bytes differ). Within the position count the
      table and the KV are byte-for-byte unchanged.
9. **Output gate** (0.12.0 12-3e — the full-attention layers of Qwen3.5, [문서/블록조합.md](../문서/블록조합.md), Korean): in the output
   of the q linear (section 1), the first h entries of each head are q and the next h are the gate. q and k get the per-head norm of
   item 6 (D = h — one element per strand, so halving starts at a stride of h/2), RoPE is item 2 of "Head size and RoPE dimensions"
   below (Qwen3.5: the first 64 dimensions, θ = 10⁷), and the score scale is c = fp32(1/√h) (1/16 for h = 256 — exact). The attention
   output o_d = O_d / L (one division) is multiplied by σ(gate_d) (one product) — σ(x) = 1 / (1 + e) if x ≥ 0, else e / (1 + e), with
   e = written-exp(0 − |x|) (IEEE rounding per operation). Then the o linear's input (two digits — one digit in the fast contract F1,
   1.2). The 8-bit KV (2.1) and fast attention F2 (2.2) are not used in these layers.
10. **Linear attention GDN** (0.12.0 12-3e — the other layers of Qwen3.5 — gated delta net):
   1. **Projections**: `attn_qkv` → [q (H_k · 128) | k (H_k · 128) | v (H_v · 128)], `attn_gate` → z (H_v · 128), `ssm_beta` → b (H_v),
      `ssm_alpha` → a (H_v) — the integer block contract of section 1 (each matrix in its own format).
   2. **Convolution** (per channel, kernel 4 — weight entry 0 is the oldest token): y = w₀ · x_(t−3) (product),
      y ← fma(w₁, x_(t−2), y), y ← fma(w₂, x_(t−1), y), y ← fma(w₃, x_t, y). Rows before t are the sequence's convolution state (its last
      three rows — zero at the start). Then SiLU — the s of item 3 (e = written-exp(0 − |y|), y / (1 + e) if y ≥ 0, else (y · e) / (1 + e)).
   3. **L2 normalisation** (per 128-wide head of q and k): S by the strands and halving of item 1 (p_t = x_t · x_t, from a stride of 64),
      r = 1 / max(sqrt(S), eps), y = x · r (one rounding each — eps is the model's RMSNorm eps). q is then multiplied by
      c_k = fp32(1/√128) = 0x3DB504F3 (one product).
   4. **Gate values** (per v head): β = σ(b) (the σ of item 9), u = a + dt (`ssm_dt.bias` — one addition), sp = u + L if u > 0, else L
      (L = log1p(written-exp(0 − |u|)) — softplus), g = sp · A (`ssm_a` — one product), γ = written-exp(g). log1p(x) for 0 ≤ x ≤ 1 is fdlibm's
      `s_log1pf.c` reduced to that range: u = 1 + x, c = x − (u − 1), k = 1 and m = u · 0.5 if u ≥ fp32(√2), else k = 0 and m = u,
      f = m − 1, s = f / (2 + f), z = s · s, hfsq = (0.5 · f) · f, t = fma(Lp₇, z, Lp₆) → … → fma(t, z, Lp₁), R = z · t,
      corr = (k ? ln2_lo : 0) + c / u, log1p = (k ? ln2_hi : 0) − ((hfsq − (s · (hfsq + R) + corr)) − f) — IEEE rounding per operation.
      Constants (fp32): Lp₁ … Lp₇ = 0x3F2AAAAB · 0x3ECCCCCD · 0x3E924925 · 0x3E638E29 · 0x3E3A3325 · 0x3E1CD04F · 0x3E178897,
      ln2_hi = 0x3F317180, ln2_lo = 0x3717F7D1, fp32(√2) = 0x3FB504F3 (largest error 0.85 ulp over 2.5 million points of [0, 1]).
   5. **Recurrence** (v head j uses the q and k of k head j mod H_k — the whole head list repeated; tokens in order; state S[i][j] in
      fp32, 128 × 128, zero at the start): S_ij ← γ · S_ij (product); kv_j = for each of four row blocks (i ∈ [32b, 32b + 32))
      P_b = S_(32b)j · k_(32b) (product), then P_b ← fma(S_ij, k_i, P_b) for ascending i, kv_j = (P₀ + P₁) + (P₂ + P₃);
      δ_j = (v_j − kv_j) · β (one subtraction, one product); S_ij ← fma(k_i, δ_j, S_ij); o_j = Σ_i S_ij · q_i in the same order as kv_j.
      Every execution path (prompt, generation, table step) uses this order for every token.
   6. **Output**: o gets the RMSNorm of item 6 per head (D = 128, `ssm_norm` — the same weights for every head), times SiLU(z) (one
      product — SiLU as in step 2), then the input of `ssm_out` (two digits — one in F1).
   A layer is x ← x + mix(RMSNorm(x; `attn_norm`)), x ← x + SwiGLU(RMSNorm(x; `post_attention_norm`)) — mix is item 9 in the layers with
   (l + 1) % `full_attention_interval` = 0 and item 10 in the others.
11. **MoE FFN** (0.12.0 12-3g — Qwen3.5 / 3.6 MoE, architecture `qwen35moe`, [`문서/블록조합.md`](../문서/블록조합.md)): in the FFN slot of a
   layer, with h = RMSNorm(x; `post_attention_norm`) (item 1 — two digits when it feeds a linear layer):
   1. **Router**: l_e = `ffn_gate_inp`_e · h (experts e = 0 … E − 1), l_s = `ffn_gate_inp_shexp` · h — the integer block contract of
      section 1 (the file's F32 weights converted to the 16-bit blocks of 1.3 — the router and the shared gate can be one matrix with E + 1
      columns: each column is computed on its own, so the values are the same). 12-3g-1 compared it with an fp32 fma chain over the F32
      weights as they are: the block contract is closer to the math reference (exact integer sums per block — 64 roundings instead of
      2,048; the 12-3g-1 results in `문서/0.12.0.md`).
   2. **Softmax**: m = max_e l_e, e_i = written-exp(l_i − m), strand t (0 … 31) sums p_t = Σ_{i ≡ t (mod 32), ascending i} e_i (starting from
      0), then halving from 16 (p_t ← p_t + p_{t+16}, …) gives S — the same shape as the fold of item 1; p_i = e_i / S (one division).
   3. **Top k** (k = `expert_used_count`): descending l, equal values (−0 = +0) by the smaller index first — rank r = 0 … k − 1 picks
      expert e_r.
   4. **Weights**: s = p_(e_0) + … + p_(e_(k−1)) (additions in rank order), w_r = p_(e_r) / max(s, 2⁻¹⁴) (one division — 2⁻¹⁴ is llama.cpp's
      floor 6.103515625e-5).
   5. **Experts**: y_r = down_(e_r)(SwiGLU(gate_(e_r) · h, up_(e_r) · h)) — the integer block contract of section 1 (each expert matrix in its
      own format) and the SwiGLU of item 3 (two digits into down). A row's y_r depends only on that row and that expert's weights — the
      same bits however rows are grouped per expert.
   6. **Sum**: o = w_0 · y_0 (one product), then o ← fma(w_r, y_r, o) for r = 1 … k − 1 in order.
   7. **Shared expert**: y_s = down_s(SwiGLU(gate_s · h, up_s · h)) (items 1 and 3), g = σ(l_s) (the σ of item 9), o ← fma(g, y_s, o).
   8. **Residual**: x ← x + o (one addition).
   This is llama.cpp's `build_moe_ffn` (softmax → top k → weights divided by their sum → sum of expert outputs × weights, shared expert ×
   sigmoid gate) with its order fixed. The layers are items 9 and 10 as before; only the FFN is this one.
12. **Gemma 4** (0.12.0 12-3h — architecture `gemma4`, dense: 12B · 31B; 0.24.0 — E2B · E4B: items 7 – 9, 26B-A4B: item 10, [`문서/블록조합.md`](../문서/블록조합.md)): sliding-window layers
   (`attention.sliding_window_pattern` true) and full-attention layers have different shapes — head size `key_length_swa` · `key_length`
   (256 · 512 in the 12B), KV heads `attention.head_count_kv`[l] (8 · 1), RoPE θ `rope.freq_base_swa` · `rope.freq_base`. The other blocks are
   items 1 – 5 as they are (no biases — 0 is added).
   1. **Input**: x = embedding (the vocabulary's values as they are — a · q − b for k-quants, stage 26) · c_e (one product),
      c_e = sqrt(fp32(width)) (IEEE correctly rounded — 0x4277DEF6 for width 3,840).
   2. **Attention**: h = RMSNorm(x; `attn_norm`) (item 1), q = `attn_q` · h, k₀ = `attn_k` · h, v₀ = `attn_v` · h — layers without `attn_v` (the
      12B's full layers) use v₀ = k₀. q and k₀ get item 6's per-head normalization (D = head size — with item 1's 256 strands a 512 head
      gives each strand two elements), weights `attn_q_norm` · `attn_k_norm`. v₀ gets the same per-head normalization with **weight 1**
      (y = x · r — multiplying by 1 changes nothing). RoPE covers the whole head (n_rot = head size — item 2 of "Head size and RoPE
      dimensions", pairs (i, i + h/2)); full layers divide by `rope_freqs.weight` (h/2 entries): θ′_i = θ_i / f_i (the rule of 7.2 — in the
      Gemma 4 12B only the first 64 pairs have 1, the rest 10³⁰: the angle is tiny, cos is 1 and sin a tiny fp32 number). The score scale
      is **c = 1** (the one product of sections 2 and 3 is exact — no 1/√h). GQA is item 4. Sliding-window layers also mask keys with
      (row position − key position) ≥ W (`attention.sliding_window` — 1,024 in the 12B) on top of the causal mask: per row, tiles (64 keys)
      and groups (16 tiles) with no key the row sees are skipped, and the first tile and first group with a key the row sees are its
      initial values (the merge of section 3 — without a window these are always the first tile and group, so the earlier contract is
      unchanged). The output goes into `attn_output` (two digits).
   3. **After attention**: x ← x + RMSNorm(o; `post_attention_norm`) (item 1 — one addition).
   4. **GeGLU**: h₂ = RMSNorm(x; `ffn_norm`), g = `ffn_gate` · h₂, u = `ffn_up` · h₂, s = g · g, t = s · g, y = fma(c_b, t, c_a · g),
      h = (g · σ(y)) · u — σ as in item 9, c_a = fp32(2 √(2/π)) = 0x3FCC422A, c_b = fp32(2 √(2/π) · 0.044715) = 0x3D922279 (IEEE rounding at each
      operation). This writes the tanh approximation of GELU, ½ g (1 + tanh(√(2/π)(g + 0.044715 g³))), as g · σ(2 √(2/π)(g + 0.044715 g³))
      (the same function). h goes into `ffn_down` (two digits), x ← x + RMSNorm(`ffn_down` · h; `post_ffw_norm`).
   5. **Layer scale**: if `layer_output_scale.weight` (one fp32 s_l per layer) exists, x ← x · s_l (one product per element).
   6. **End**: RMSNorm(x; `output_norm`), logits z = output (`output.weight` — `token_embd.weight` without it) · x (section 1), softcap
      (when `final_logit_softcapping` = c is present): y = z · fp32(2/c), result = fma(2c, σ(y), −c) — c · tanh(z/c) = 2c · σ(2z/c) − c (2c and −c
      must be exact in fp32 — c = 30 in the 12B, fp32(2/30) = 0x3D888889).
   7. **FFN width per layer** (0.24.0, stage 24-5 — E2B): when `feed_forward_length` is an array, layer l's FFN width is its l-th value
      (in the E2B 6,144 for layers 0 – 14 and 12,288 for layers 15 – 34). Item 4 as it is; only the matrix sizes differ.
   8. **KV sharing** (0.24.0, stage 24-5 — E2B · E4B: `attention.shared_kv_layers` = N > 0, L₀ = layer count − N): a layer l ≥ L₀ builds no
      keys and values of its own (its `attn_k`, `attn_v` and `attn_k_norm` are not used even when the file has them). Its q is item 2
      as it is (its own `attn_q`, `attn_q_norm` and RoPE), and its keys and values are those of the last layer of the same kind that has
      its own — layer L₀ − 2 for sliding-window layers, layer L₀ − 1 for full-attention layers — taken in the format of section 2 as that
      layer built them (not quantized again — the same bits). Layer L₀ − 2 must be a sliding-window layer and L₀ − 1 a full-attention
      layer (L₀ = 15 in the E2B, 24 in the E4B). Scores, masks and merging are as in item 2.
   9. **Per-layer input (PLE)** (0.24.0, stage 24-5 — E2B · E4B: `embedding_length_per_layer_input` = n > 0 — 256 in both): each token has
      an input p_l (n entries) for layer l. It depends only on the token id (not on position or context).
      - e = the token's row of `per_layer_token_embd` (n · layer count entries — the file's values as they are, like the embedding of
        item 1), u = `per_layer_model_proj` · e₀ (section 1 — e₀ is item 1's embedding before the product with c_e, in two digits; weights
        per 1.3). In e and u, layer l's part is entries [l n, (l + 1) n).
      - y = item 6's normalization of u in runs of n (D = n — as if there were as many heads as layers), with weights
        w′_c = `per_layer_proj_norm`_c · c_h (one product), c_h = fp32(√½) = 0x3F3504F3.
      - p = y + e · c_p (one product, one addition), c_p = sqrt(fp32(n / 2)) (IEEE correctly rounded — 0x413504F3 for n = 256).

      Layer l then does, after item 4's residual and before item 5's layer scale: g = `inp_gate` · x (section 1 — x in two digits,
      weights per 1.3), h = (g · σ(y)) · p_l (item 4's GeGLU with p_l in place of u — the same order and constants), o = `proj` · h
      (section 1 — h in two digits, weights per 1.3), x ← x + RMSNorm(o; `post_norm`) (item 1 — one addition). llama.cpp applies the
      projection to the scaled embedding x₀ = e₀ · c_e and multiplies the normalization's eps by the width (an RMSNorm without weights
      of M x₀ with eps · width) — in real numbers the same value as that of M e₀ with eps, so the contract uses the latter, which has
      one product less.
   10. **MoE** (0.24.0, stage 24-5 — 26B-A4B: layers with `ffn_gate_inp` — every layer in the 26B-A4B): item 4's FFN slot holds a dense branch
      and an expert branch side by side. a is x after item 3 (after the attention residual).
      1. **Dense branch**: y₁ = RMSNorm(`ffn_down` · h; `post_ffw_norm_1`) — h is item 4's GeGLU (h₂ = RMSNorm(a; `ffn_norm`)). Only the
         weights of the last normalization differ from item 4.
      2. **Router**: h_r = RMSNorm(a; w′) (item 1 — two digits), w′_c = `ffn_gate_inp.scale`_c · c_r (one product), c_r = 1 ÷ sqrt(fp32(width))
         (IEEE correct rounding at each operation — 0x3C9A5FB2 for width 2,816: the same as the correctly rounded 1/√width).
         l_e = `ffn_gate_inp`_e · h_r — item 11's step 1 (F32 weights per 1.3, no shared-gate column). llama.cpp multiplies the RMSNorm
         without weights by 1/√width and then by `ffn_gate_inp.scale` — the contract folds both into the normalization's weights (one product
         less).
      3. **Softmax, top k, weights**: item 11's steps 2 – 4 (k = `expert_used_count` — 8 of 128 in the 26B-A4B), then w_r ← w_r · s_(e_r) (one
         product — s = `ffn_down_exps.scale`, one fp32 per expert). llama.cpp multiplies the expert's down output by s element by element — the
         same value in real numbers; the contract multiplies the weight (k products per row — the place of Hugging Face's per_expert_scale).
      4. **Experts**: h₃ = RMSNorm(a; `pre_ffw_norm_2`), [g | u] = `ffn_gate_up_exps`_(e_r) · h₃ — output rows [0, F) are gate and [F, 2F) up
         (F = `expert_feed_forward_length` — 704 in the 26B-A4B), y_r = `ffn_down_exps`_(e_r) · GeGLU(g, u) (item 4's GeGLU — two digits into
         down). As in item 11's step 5, a row's y_r depends only on that row and that expert's weights.
      5. **Sum**: o = w_0 · y_0 (one product), then o ← fma(w_r, y_r, o) for r = 1 … k − 1 in order (item 11's step 6),
         y₂ = RMSNorm(o; `post_ffw_norm_2`).
      6. **Residual**: f = y₁ + y₂ (one addition), x ← a + RMSNorm(f; `post_ffw_norm`) (one addition). Then item 5's layer scale.

      Matrices whose depth is not a multiple of 256 (`ffn_down` 2,112 and `ffn_down_exps` 704 in the 26B-A4B) are stored by the file as
      Q8_0 or Q5_0 — section 1 (Q5_0 in the Q8_0 form).

   The layers are x ← x + RMSNorm(attention(RMSNorm(x; `attn_norm`)); `post_attention_norm`), x ← x + RMSNorm(GeGLU(RMSNorm(x; `ffn_norm`));
   `post_ffw_norm`) (item 10's step 6 in layers with item 10), (with item 9: x ← x + RMSNorm(`proj` · …; `post_norm`),) x ← x · s_l. This is
   llama.cpp's `src/models/gemma4.cpp` (master 7894e8b — items 7 – 10 from b12224, item 10 with `build_moe_ffn`) with its order fixed.
13. **deepseek2 — MLA attention and sigmoid-routed MoE** (0.24.0 24-2 — architecture `deepseek2`: GLM-4.7-Flash · Kanana-2-30B-A3B,
   [`구조/deepseek2/기록.md`](../구조/deepseek2/기록.md)): H heads, kv compression C = `attention.kv_lora_rank`, RoPE dimension
   R = `rope.dimension_count`, per-head nope N = `attention.key_length_mla` − R, value V = `attention.value_length_mla` (GLM: 20 · 512 · 64 ·
   192 · 256, Kanana-2: 32 · 512 · 64 · 128 · 128). The other blocks are items 1 – 5 as they are (no biases — 0 is added).
   1. **q**: h = RMSNorm(x; `attn_norm`) (item 1). With `attn_q_a`, a = `attn_q_a` · h, a′ = RMSNorm(a; `attn_q_a_norm`) (item 1 — width
      `q_lora_rank`), q = `attn_q_b` · a′; without it q = `attn_q` · h. Head i of q is [nope N | rope R].
   2. **kv**: kv = `attn_kv_a_mqa` · h, c = kv[0, C), k_pe = kv[C, C + R), c′ = RMSNorm(c; `attn_kv_a_norm`) (item 1 — width C).
   3. **RoPE (NORM — adjacent pairs)**: with the table of item 2 of "Head size and RoPE dimensions" (θ_i = θ^(−2i/R), [position][R/2]) the
      pairs (2i, 2i + 1) are rotated — x′_(2i) = fma(x_(2i), cos, −(x_(2i+1) · sin)), x′_(2i+1) = fma(x_(2i+1), cos, x_(2i) · sin) (the formula of
      item 2 of head size 128 with different pairs). Applied to the rope part of q (per head) and to k_pe.
   4. **Weight absorption**: per head i, q_abs,i = `attn_k_b`[i] · q_nope,i — the contract of section 1 (the input is q_nope,i's N elements in the
      16-bit format, the weight is head i's C × N matrix). Q_i = [q_abs,i | q′_pe,i] (C + R elements).
   5. **KV**: key K = [c′ | k′_pe] (C + R — one KV head), value = c′. Both in the 16-bit format of section 2 — the value's C/32 blocks are the
      same integers and exponents as key blocks 0 … C/32 − 1.
   6. **Attention**: every query head reads the one KV head (item 4's GQA). Sections 2 and 3 as they are — the score chain runs over the key's
      (C + R)/32 blocks, the weighted sum over the value's C/32 blocks, score scale c = fp32(1/√(N + R)) (the place of item 1 of "Head size
      and RoPE dimensions" — exact 1/16 for GLM, fp32(1/√192) = 0x3D93CD3A for Kanana-2). Output o_i = O_i / L_i (C elements).
   7. **Value expansion**: o′_i = `attn_v_b`[i] · o_i — section 1 (input o_i in the 16-bit format, weight head i's V × C matrix). Output =
      `attn_output` · [o′_0 | … | o′_(H−1)], x ← x + output (one addition). When the per-head matrices of items 4 and 7 are k-quantized
      (Kanana-2's `attn_v_b` — Q4_K), section 1.1's formulas apply as they are.
   8. **FFN**: h₂ = RMSNorm(x; `ffn_norm`). Layers l < `leading_dense_block_count` use item 3's SwiGLU. The later layers are MoE — only the
      differences from item 11:
      1. Router l_e = `ffn_gate_inp`_e · h₂ (item 11.1 — no shared-gate column). p_e = σ(l_e) (the σ of item 9).
      2. Selection score s_e = p_e + b_e (one fp32 addition — b = `exp_probs_b.bias`, s = p without it). Top k by descending s (item 11.3 on s).
      3. The weights are the chosen experts' p: when `expert_weights_norm` is true, item 11.4 (sum in rank order · max(sum, 2⁻¹⁴) · one
         division), then w_r ← w_r · β (one product — β = fp32 of `expert_weights_scale`: GLM 0x3FE66666 · Kanana-2 0x401CAC08, no product
         when it is 1).
      4. Experts and sum as in items 11.5 and 11.6. Shared expert y_s = down_s(SwiGLU(gate_s · h₂, up_s · h₂)) (`ffn_*_shexp` — several shared
         experts are one matrix in the file), o ← o + y_s (one addition — item 11.7's σ gate is absent), x ← x + o.
   9. **End**: RMSNorm(x; `output_norm`), logits = `output` · x (section 1).
   The layers are x ← x + attention (1 – 7), x ← x + FFN (8). This is llama.cpp's `src/models/deepseek2.cpp` and `build_moe_ffn` (b12224) with
   its order fixed. CPU reference: [`시험/참조deepseek2.py`](../시험/참조deepseek2.py) (`rope이웃`, `시그모이드전문가` and `어텐션` with a value
   width different from the key in `계약/정수계약.py`), math reference: [`시험/deepseek2수학.py`](../시험/deepseek2수학.py).
14. **Gemma 3** (0.24.0 — architecture `gemma3`: Gemma 3 270M · 1B · 4B · 12B · 27B, [`구조/gemma3/기록.md`](../구조/gemma3/기록.md)): only what differs from
   the Gemma 4 of item 12. The input (embedding × sqrt(fp32(width)) — 0x424A62C2 for width 2,560), RMSNorm, GeGLU, the normalizations after
   attention and after the FFN, the sliding-window mask and merge, and the end (the softcap only when `final_logit_softcapping` is
   present — Gemma 3 files do not have it) are item 12 as it is.
   1. **Layer shapes**: the head size `attention.key_length` (256 — 128 in the 27B) and the KV head count `attention.head_count_kv` are the same in every
      layer. Layer l is a sliding-window layer (window W = `attention.sliding_window` — 1,024 in the 4B, 12B and 27B, 512 in the 270M and 1B) when l mod P < P − 1 and a
      full-attention layer otherwise — P = `attention.sliding_window_pattern` (6 when absent: layers 5, 11, 17, … are full-attention
      layers). Without `attention.sliding_window` every layer is a full-attention layer.
   2. **RoPE**: the whole head (n_rot = head size, pairs (i, i + h/2)). Sliding-window layers use θ = `rope.freq_base_swa` (10⁴ when
      absent) as it is. Full-attention layers use θ = `rope.freq_base` (10⁶) with linear RoPE scaling s = `rope.scaling.factor`:
      θ′_i = θ_i / s (the rule of 7.2 with f_i = s — one fp64 division; exact for the s = 8 of the 4B, 12B and 27B; the 270M and 1B have none). s applies only when
      `rope.scaling.type` is linear or absent and `rope.scaling.factor` (or, without it, the old name `rope.scale_linear`) is not 0
      (with none, or without a factor, θ′_i = θ_i). Other
      values of `rope.scaling.type` and a `rope_freqs.weight` tensor are not accepted.
   3. **v**: q and k get item 6's per-head normalization (D = head size — `attn_q_norm` · `attn_k_norm`); v = `attn_v` · h is not
      normalized (there is no "normalization with weight 1" of item 12.2 — every layer has `attn_v`).
   4. **Score scale**: c = fp32(1/√h), h = head size — 1/16 (exact) for 256. A file with 62 layers (the 27B) follows llama.cpp and
      uses width ÷ head count in place of h (integer division — 5,376 ÷ 32 = 168, not the head size 128): c = fp32(1/√168) =
      0x3D9E01B3. It is the one product of sections 2 and 3 (llama.cpp multiplies q by the same value).
   5. **Absent**: the layer scale (item 12.5), PLE and KV sharing.
   The layers are x ← x + RMSNorm(attention(RMSNorm(x; `attn_norm`)); `post_attention_norm`), x ← x + RMSNorm(GeGLU(RMSNorm(x; `ffn_norm`));
   `post_ffw_norm`). This follows llama.cpp's `src/models/gemma3.cpp` (b12224) with a fixed order. Mixed 270M and 1B files use
   Q5_0, Q5_1 or Q8_0 from section 1 for q, k, v, gate and up, and Q4_K, Q5_K or Q6_K from section 1.1 for o and down. CPU reference
   [`시험/참조gemma4.py`](../시험/참조gemma4.py), math reference: [`시험/gemma4수학.py`](../시험/gemma4수학.py) — both also read the
   `gemma3` architecture.
15. **Inkling 2** (0.25.0 25-1 — architectures `inkling2_loop` · `inkling2`: Inkling-2-Mini, [`문서/0.25.0.md`](../문서/0.25.0.md)): each layer is a
   sliding-window layer (`attention.sliding_window_pattern` true — window W = `attention.sliding_window`) or a full-attention layer; there is no
   RoPE. Head size h = `attention.key_length` (128), H query heads and H_kv KV heads (GQA as in 4). Matrix products follow section 1 (the F32
   matrices — the queries of 2, the controls of 10 and the router — as 16-bit blocks of 1.3), RMSNorm follows 1 (RMSNorm0 has weight 1 — the
   multiplication changes nothing), σ follows 9, the softcap follows 12.6, and eps is `attention.layer_norm_rms_epsilon`.
   1. **Input**: x = RMSNorm(embedding; `token_embd_norm`) (the embedding is the file's value).
   2. **Block attention residual** mix(B, x; Q): for the states S = [block states (in creation order) …, x], Ŝ_s = RMSNorm0(S_s), score
      z_(s,j) = Ŝ_s · Q_j (section 1) × c_D (one multiplication — c_D = 1 ÷ sqrt(fp32(width)), fp32(1/48) for width 2,304), softmax over the
      states: m = max_s z, e_s = written-exp(z_s − m), sum = e₀ + e₁ + … (state order), p_s = e_s / sum. Output o_j = p₀ · Ŝ₀ (one
      multiplication), then in state order o_j ← fma(p_s, Ŝ_s, o_j).
   3. **Attention inputs**: layer 0 takes x, every other layer the mix (`attn_res_query` — one query in sliding-window layers, three for q · k · v
      in full-attention layers). From the second pass of the loop on, each input goes through the control of 10. Normalization: `attn_norm` in
      sliding-window layers (all three when the inputs differ), `attn_q_inp_norm` · `attn_k_inp_norm` · `attn_v_inp_norm` in full-attention
      layers → h_q · h_k · h_v.
   4. **Short convolution** (taps n = `shortconv.l_cache`, 4): k = conv(`attn_k` · h_k), v = conv(`attn_v` · h_v). Static taps w (`attn_k_conv` ·
      `attn_v_conv` — n per channel, tap 0 is the oldest token, F32 values as stored); in full-attention layers the dynamic taps a =
      `attn_k_conv_proj` · h_k · `attn_v_conv_proj` · h_v (section 1 — n per KV head, lag 0 is the current token) are added per tap:
      w′_j = w_j + a_(n−1−j) (one addition — a channel uses its KV head's taps). The chain is that of 10.2 (s = w′₀ · y_(t−n+1) (one
      multiplication), s ← fma(w′_j, y_(t−n+1+j), s)), result = (y_t + s) · c (one addition, one multiplication — c = 1 ÷ sqrt(fp32(n · (2 if
      dynamic) + 1)): √5 · √9). The rows before t are the convolution state of that sequence and that layer application (the previous n − 1
      rows — zero at the start). The attention output (`attn_post_conv`) and the FFN output (`ffn_post_conv`) use the same formula with static
      taps.
   5. **q · k · v · r · t**: q = `attn_q` · h_q, r = `attn_rel` · h_q (R = `attention.relative_length` per head), t = `attn_sink_proj` · h_q (one per
      head). L2-norm clipping clip(x; c) (per head: S = Σ x² by the strands and halving of item 1, d = sqrt(S) + fp32(10⁻⁶), f = min(fp32(c) / d, 1),
      y = x · f — one multiplication, unchanged when f = 1): q ← clip(q ⊙ `attn_q_clip`; `attention.qk_clip`), k ← clip(k; `attention.qk_clip`),
      r ← clip(r ⊙ `attn_rel_clip`; `attention.relative_clip`) (⊙ is one multiplication per element), v ← RMSNorm0 per head (the normalization
      of 6, weight 1).
   6. **Log scaling** (full-attention layers): q ← q · τ, r ← r · τ (one multiplication), τ = 1 + α · ln(max(1, (position + 1) / F)) (α =
      `attention.log_scale_alpha`, F = `attention.log_scale_floor`): u = fp32(position + 1) / fp32(F) (one division — exact for F = 8,192),
      τ = 1 if u ≤ 1, else τ = fma(fp32(α), ln u, 1) with ln u = fma(k, ln2_hi, fma(k, ln2_lo, log1p(m − 1))) (u = m · 2^k, m ∈ [1, 2) — exact;
      log1p, ln2_hi and ln2_lo as in 10.4). It depends on the position only, so the engine builds it on the host per position (like the
      RoPE table).
   7. **Relative position bias**: per row and head β_d = Σ_k r_k · W[d][k] (W = `attn_rel_bias` [extent][R] — F32 values as stored; k ascending:
      β = r₀ · W[d][0] (one multiplication), β ← fma(r_k, W[d][k], β)); extent = W in sliding-window layers, `attention.relative_extent` in
      full-attention layers. In the score of sections 2 · 3, instead of multiplying the block-chain sum s by the scale c = fp32(1/√h),
      s ← fma(s, c, β_(i−j)) (β = +0 when the distance i − j is outside [0, extent)).
   8. **Attention sink**: in the merge of section 3, the state into which the groups are merged starts at (M, L, O) = (t, 1, 0), and every group
      (the first one too) is merged into it in order — one key whose value is 0 (e^t in the softmax denominator). Masking and skipping in
      sliding-window layers follow 12.2. Output o = O / L.
   9. **After attention**: o ← o · σ(`attn_gate` · h_q) (the gate of 9), y = conv(`attn_output` · o; `attn_post_conv`) (4). Residual: if the layer
      number p (the same physical layer in every pass of the loop) is a multiple of `attn_res.block_size`, the layer's input x is appended to the
      block states and x ← y (the residual stream restarts); otherwise x ← x + y (one addition).
   10. **Loop control** (from the second pass on — input c, message m): a = `loop_*_ctrl_down` · [RMSNorm0(c) | RMSNorm0(m)] (section 1),
      g = tanh(`loop_*_ctrl_gain` · a), f = tanh(`loop_*_ctrl_forget` · a), result = fma(g, m, fma(−f, c, c)), with tanh(y) = fma(2, σ(2y), −1)
      (the softcap of 12.6 with c = 1). The four messages (q · k · v · FFN) are mix(the previous pass's block states after the first one it
      appended, the previous pass's output; the j-th query of `loop_msg_query`) (2).
   11. **FFN**: h = RMSNorm(mix(`ffn_res_query`) (then the control of 10 in a loop pass); `ffn_norm`). MoE routing is that of 13.8 (top k by
      σ(`ffn_gate_inp` · h) plus `exp_probs_b`, weights as in 11.4 — lower bound 2⁻¹⁴; llama.cpp adds 10⁻²⁰ to the sum, the same value when the
      sum is at least 2⁻¹⁴ — then × `expert_weights_scale` (8 for Inkling-2-Mini — exact)). Expert [g | u] = `ffn_gate_up_exps`_e · h (the first F
      rows are the gate — F = `expert_feed_forward_length`), activation SITU = (softcap(g; β) · σ(g)) · softcap(u; λ) (one multiplication each —
      β = `activation.situ_beta`, λ = `activation.situ_linear_beta`, softcap of 12.6), y_e = `ffn_down_exps`_e · SITU (section 1), sum as in 11.6.
      x ← x + conv(sum; `ffn_post_conv`).
   12. **Loop** (`inkling2_loop` — order of layer applications): layers [0, s) → layers [s, e) `loop.count` times (from the second pass on,
      restarting from the input of layer s and the block states at that point, with the control of 10 — each pass keeps its own KV cache and
      convolution state) → layers [e, layer count). s = `loop.start`, e = `loop.end`. Files with `loop.varying` true are refused.
   13. **End**: mix(`output_res_query`) → RMSNorm(·; `output_norm`) → logits = `output` · x (section 1) → softcap(`final_logit_softcapping`) → the first
      `vocab_size_unpadded` entries (the padded vocabulary of the matrices is dropped).
   This is transformers' `models/inkling2` · `models/inkling2_loop` and llama.cpp's `src/models/inkling2.cpp` · `inkling2-loop.cpp` (b12662 — KL
   10⁻¹¹ against the math reference on a synthetic file) with their order fixed. CPU reference: [`시험/참조inkling2.py`](../시험/참조inkling2.py)
   (`블록섞기` · `반복제어` · `짧은합성곱` · `L2클립` · `로그스케일` · `상대편향표` · `SITU` in `계약/정수계약.py`, and the bias and sink of
   `어텐션`), math reference: [`시험/inkling2수학.py`](../시험/inkling2수학.py), synthetic file: [`시험/합성inkling2.py`](../시험/합성inkling2.py).
16. **Qwen4** (0.26.0 26-1 — architecture `qwen4exp`: Qwen4-35B-A3B, [`문서/0.26.0.md`](../문서/0.26.0.md)): the Qwen3.5 · 3.6 MoE of 9 · 10 · 11
   with hyper-connections, QSA (sparse attention) and n-gram embeddings added. Width D, n_h = `hyper_connection.count` (4) residual streams, rank
   r = `hyper_connection.low_rank`. Matrix products follow section 1 (BF16 · F16 · F32 matrices — the indexer projections among them — as 16-bit
   blocks of 1.3), RMSNorm follows 1, σ follows 9, SiLU is the s of 3, and eps is `attention.layer_norm_rms_epsilon`.
   1. **Streams**: the residual is n_h streams x_s (n_h · D values per row — stream s holds [s · D, (s + 1) · D)). All start as the embedding
      (the file's value).
   2. **Mix** (prefix = `blk.l.hc_attn` · `blk.l.hc_ffn` · `output_hc`): n_s = RMSNorm(x_s; the s-th D values of `prefix_norm`) (1 per stream — the
      weight is the GGUF value, which the converter folded to 1 + w), z = `prefix_down_inject` · n (section 1 — the first r rows are down, the
      last n_h rows inject; separate `prefix_down` · `prefix_inject` matrices give the same two), lo = SiLU(z_down · (1/n_h)) (one multiplication —
      exact for n_h = 4), g = σ(`prefix_up` · lo), p = g₀ ⊙ n₀ (one multiplication) then in stream order p ← fma(g_s, n_s, p), block input =
      p · (1/n_h) (one multiplication).
   3. **Inject**: w_s = 2 · σ(z_inject,s · (1/n_h)) (multiplication · σ · multiplication — 2 and 1/4 are exact); the block output y is added per
      stream as x_s ← fma(w_s, y, x_s).
   4. **Layer**: (the addition of 8 · 9 in the n-gram layer) → mix(`hc_attn`) → token mixer (10 in GDN layers; 9 with the QSA of 5 · 6 · 7 below in
      full-attention layers) → inject → mix(`hc_ffn`) → MoE (11) → inject. There is no separate RMSNorm (`attn_norm` · `post_attention_norm`).
      GDN splits the merged matrices `attn_qkv_gate` = [qkv | z] and `ssm_beta_alpha` = [β | α] (section 1 works per output column, so a merged
      matrix gives the same columns as separate ones), and the output gate of 10.6 is σ(z) (σ of 9) instead of SiLU(z). MTP layers (the last
      `nextn_predict_layers` layers) are not computed.
   5. **QSA — block keys** (full-attention layers — block size b = the layer's `attention.compress_ratios` value, 4): raw key k = `indexer.k_proj`
      · h (section 1 — one head of size h_i = `attention.indexer.key_length`). For each complete block c (tokens b · c … b · c + b − 1): a = k₀ + k₁
      (one addition), then in token order a ← a + k_j, k̄ = a · (1/b) (one multiplication — exact for b = 4), k̂_c = RoPE(RMSNorm(k̄;
      `indexer.k_norm`)) (the head norm of 6, the RoPE of 2 at position b · c — the first `rope.dimension_count` dimensions only). The last,
      incomplete block gets no key.
   6. **QSA — scores and selection**: indexer queries q = RoPE(RMSNorm(`indexer.q_proj` · h; `indexer.q_norm`)) (6 · 2 per head, H_i =
      `attention.indexer.head_count` heads). Score of row (position p) and block c: for each head j, q_j and k̂_c are converted to the two digits of
      section 2 (16-bit blocks — one exponent per 32 values) and scored with formula 1 of the stage 9 contract (exact integer sum per 32-block →
      one rounding, × 2^(E_q − 13) · 2^(E_k − 13) — multiplication · fma in ascending block order) giving s_j; r_j = s_j if s_j > 0 else +0,
      r = r₀ + r₁ + … (additions in head order), score = r · fp32(1/√h_i) (one multiplication). Selection: of the n_c = ⌊(p + 1)/b⌋ complete
      blocks, the first K/b by descending score (K = `attention.indexer.top_k`, 2,048 — equal scores take the smaller index first, the rule of
      11.3; all of them when n_c ≤ K/b), plus the tokens of the incomplete block [b · n_c, p]. With at most K + b − 1 (2,051) tokens up to
      position p, every key is selected (the same as plain attention).
   7. **QSA — attention**: in the attention of sections 2 · 3, an unselected key of a row is treated like a key outside the window of 12.2 — it
      is left out of the score, maximum, sum and weighted sum; tiles and groups in which the row selected no key are skipped, and the first tile ·
      first group with a selected key gives the row's initial value. Tiles and groups stay split by key position (a decode kernel that reads only
      the selected blocks gives the same bits when it merges in this order).
   8. **n-gram embedding — rows** (the layers of `ple.layers`): the context of row p is c₀ = token_p, c_j = token_(p−j) (j = 1 … n − 1,
      n = `ple.ngram_size`) — going back, an EOS (`ple.eos_token_id`) and everything before it read as EOS (the row's own EOS does not cut its
      context), and positions before the sequence start read as EOS too. For each order m = 2 … n, h_m = (c₀ · u₀) XOR … XOR (c_(m−1) · u_(m−1))
      (unsigned 64-bit products — u = `ple.layer_multipliers`; the file's values keep the products below 2⁶³), and head i = (m − 2) ·
      `ple.heads_per_ngram` + g takes row h_m mod `ple.head_vocab_sizes`_i + `ple.head_offsets`_i. e = those rows of `per_layer_token_embd` in
      head order (the file's values — q · d for Q5_0 · Q8_0, exact).
   9. **n-gram embedding — gate and convolution**: key = per-stream RMSNorm(`ple_key` · e; `ple_norm_key`), value = `ple_value` · e (section 1),
      query = per-stream RMSNorm(x; `ple_norm_query`). The score of stream s is z_s = key_s · query_s (the thread partial sums of the RMSNorm of 1 —
      one rounding per multiplication and addition, halving merges) · fp32(1/√D) (1 ÷ sqrt(fp32(D)) — one multiplication), a = sqrt(max(|z|,
      fp32(10⁻⁶))), u = a if z > 0, −a if z < 0, +0 if z = ±0, gate = σ(u), v_s = gate_s · value (one multiplication). r = per-stream RMSNorm(v;
      `ple_norm_conv`), then a convolution per channel (K = `ple.conv_kernel` taps, n positions apart — `ple_conv1d` [channel][tap], tap 0 the
      oldest token): y = w₀ · r_(t−(K−1)·n) (one multiplication), then for j = 1 … K − 1 in order y ← fma(w_j, r_(t−(K−1−j)·n), y) (rows before t
      come from the sequence's state — zero at the start), and x_s ← x_s + (v_s + SiLU(y_s)) (two additions — the parenthesis first).
   10. **End**: mix(`output_hc` — no inject) → logits = `output` · x (section 1). There is no separate `output_norm`.
   This is transformers' `models/qwen4_exp` · `models/qwen4_moe` (main 4d70fa3) and llama.cpp's `src/models/qwen4exp.cpp` (b13146 — KL 10⁻⁹
   against the math reference on a synthetic file) with their order fixed. CPU reference: [`시험/참조qwen4.py`](../시험/참조qwen4.py) (`흐름정규화` ·
   `흐름섞기` · `흐름주입무게` · `흐름더하기` · `블록평균` · `QSA점수` · `QSA고르기` · `엔그램행` · `PLE게이트` · `팽창합성곱` in
   `계약/정수계약.py`, and the selection of `어텐션`), math reference: [`시험/qwen4수학.py`](../시험/qwen4수학.py), synthetic file:
   [`시험/합성qwen4.py`](../시험/합성qwen4.py).

17. **Phi-3.5 Mini LongRoPE** (v1.0.1). A 96-value head pairs (i, i + 48). Use the configured
    context length capped at the model limit. Select short factors through 4,096 and long factors above it.
    Promote the GGUF F32 factors fᵢ and multiplier m = 1.190238118171692 exactly to fp64.
    Round θᵢ = 10000^(−i/48), then θᵢ / fᵢ and a = position × (θᵢ / fᵢ) in order to fp64.
    Round m × cos(a) and m × sin(a) once each to fp32. Do not apply YaRN. [CPU reference](../시험/참조phi3.py)

18. **EXAONE 4.0 1.2B** (v1.0.1). Project Q, K and V directly from the input x.
    Apply RMSNorm to each 64-value Q and K head before rotating pairs (i, i + 32). Leave V unchanged.
    Divide 1000000^(−i/32) by entry i of `rope_freqs.weight` for the RoPE frequency. Scale attention scores by 1/8.
    With attention output projection o, compute y = x + RMSNorm(o, `post_attention_norm`).
    Project gate and up directly from y, apply SwiGLU and the down projection to obtain d, then return
    y + RMSNorm(d, `post_ffw_norm`). Each residual addition rounds once to fp32. All RMSNorm operations use ε = 10⁻⁵.
    The final RMSNorm uses `output_norm` and the output projection shares the token embeddings. [CPU reference](../시험/참조exaone4.py)

19. **Gemma 2** (v1.0.4, `gemma2`). See Google's [model configurations](https://github.com/google/gemma_pytorch/blob/main/gemma/config.py)
    and [attention implementation](https://github.com/google/gemma_pytorch/blob/main/gemma/model.py). Embedding scaling, the four
    normalizations, GeGLU and residual connections follow item 12. RMSNorm uses ε = 10⁻⁶. Q, K and V have no separate normalization.

    - Even layers, starting at zero, use a window of 4,096 tokens. Odd layers use full attention. RoPE rotates the entire head with base 10,000.
    - The 2B and 9B models use 256 values per head and a score scale of 1/16. The 27B model uses 128 values and fp32(1/√144).
      Multiply the accumulated dot product by this scale once.
    - Apply the softcap from item 12 with c = 50 to each scaled score z. Compute y = z × fp32(2/50), then FMA(100, σ(y), −50).
      Masked keys contribute to neither the maximum nor the sum. Prefill and decoding follow the same order.
    - The output projection shares the embedding weights. Use c = 30 for the final logits. [CPU reference](../시험/참조gemma4.py)

20. **LFM2 and LFM2.5** (v1.0.5, dense text `lfm2`). See the [model definition](https://github.com/huggingface/transformers/blob/main/src/transformers/models/lfm2/modeling_lfm2.py)
    and [GGUF implementation](https://github.com/ggml-org/llama.cpp/blob/master/src/models/lfm2.cpp). The
    [CPU reference](../시험/참조lfm2.py) and [convolution kernel](../커널/생성LFM2.gl) fix the following evaluation order.

    - The embedding and output projections share weights. RMS normalization uses ε = 10⁻⁵. Apply `attn_norm` before
      each layer's mixer. In `lfm2.attention.head_count_kv`, zero selects convolution and a positive value gives the KV head count.
    - **Convolution.** Split the input projection into equal parts B, C and x, in that order. Round uₜ = Bₜ × xₜ to fp32 per channel.
      Start with the oldest tap, computing s = w₀ × uₜ₋₂, then s ← fma(w₁, uₜ₋₁, s), then s ← fma(w₂, uₜ, s).
      The output projection takes Cₜ × s. Missing history is zero. Carry the last two rows of u separately for each layer and slot.
      Chunk boundaries preserve this order. Clearing a slot resets its history to zero.
    - **Attention.** Apply weighted RMS normalization to each 64-dimensional Q and K head before applying RoPE across all
      64 dimensions. Leave V unchanged. The causal grouped-query attention score scale is 1/8.
    - Both paths add the output projection to the residual stream. Apply `ffn_norm`, gate and up projections, SwiGLU and
      the down projection, then add that result to the residual stream. After the last layer, apply `token_embd_norm`
      and project with the shared embedding weights to obtain logits.

21. **Granite 3.3 Instruct** (v1.0.6, 2B and 8B). The [CPU reference](../시험/참조granite.py)
    and [scaling kernels](../커널/생성Granite.gl) apply the four scales in the
    [model definition](https://github.com/huggingface/transformers/blob/main/src/transformers/models/granite/modeling_granite.py) in this order.

    - Multiply only the **input** from the shared embedding table by 12. Apply RMSNorm (ε = 10⁻⁵)
      before attention and before the FFN in each block.
    - Head width h is 64 for 2B and 128 for 8B. GGUF stores Q and K in [adjacent pairs as in Llama](https://github.com/ggml-org/llama.cpp/blob/master/src/llama-model.cpp).
      Within each head, place even rows before odd rows and apply RoPE (θ = 10⁷) over all h dimensions. Keep V in file order.
      Four query heads share one KV head. Multiply the accumulated causal attention dot product by **1/h**.
    - Round each scaled projection before adding it to the residual stream. Compute
      `fp32(x + fp32(0.22f × y))` for both the attention output projection and the FFN down projection,
      where y is the respective projection output.
    - After the final RMSNorm, project with the shared table to obtain 49,159 logits. Multiply them by 1/8 for 2B or 1/16 for 8B.

22. **LiquidAI LFM3 1.7B** (v1.0.7, dense text architecture `lfm3`). The [independent CPU reference](../시험/참조lfm3.py)
    and the [convolution and gate kernels](../커널/생성LFM3.gl) fix this order.

    - RMSNorm uses ε = 10⁻⁵. Normalize before and after the attention or convolution branch and before and after the SwiGLU FFN.
      Add each branch to its residual after the second normalization. Input and output share the embedding table.
    - In the 13 convolution layers split the projection into B, C and x. Retain six rows of B × x per slot, initially zero.
      Multiply the oldest row by tap zero, then use six fused multiply-adds through the current row. Multiply the result by C.
    - Attention uses 16 heads of 128 channels and four KV heads. Normalize Q and K per head and rotate half-split pairs.
      Zero-based layers 4, 8, 12, 16 and 20 use base 10⁴ and a 256-token window including the current token.
      Layers 2, 6, 10, 14, 18 and 22 use full causal attention, base 10⁶ and the divisors in `rope_freqs.weight`.
    - Merge the integer attention result into floats. Multiply all 128 channels of a head by its single sigmoid gate.
      Convert the result to integer form for the output projection.

23. **GPT-OSS 20B** (v1.0.8, `gpt-oss`). The [independent CPU reference](../시험/참조gptoss.py)
    and [CUDA kernels](../커널/생성GPT.gl) use this order.

    - Set RMSNorm ε to 10⁻⁵. Add each projection bias to Q, K and V. Rotate Q and K in pairs across the two halves
      of each 64-dimensional head. Use a RoPE base of 150,000 and YaRN with original length 4,096 and factor 32
      even for short contexts.
    - The 64 query heads share eight KV heads. Even layers, numbered from zero, attend to the last 128 tokens
      including the current token. Odd layers attend to the entire prefix. Initialize each head's running maximum
      to its sink score, its denominator to one and its weighted sum to zero. Merge groups of 1,024 tokens in order.
      Add the output projection bias before the residual.
    - Add the router biases to all 32 scores. Select the four largest scores, breaking ties by lower expert index.
      Subtract their maximum, exponentiate and divide by `(e0 + e2) + (e1 + e3)`.
    - Each expert has separate MXFP4 gate, up and down projections. Add the bias indexed by the original expert ID
      to each projection. Set `g = min(gate, 7)` and `u = clamp(up, −7, 7)`. Feed `(g × sigmoid(1.702 × g)) × (u + 1)`
      into the down projection. Weight the four outputs by the router probabilities, sum them and add the residual.

24. **LFM2.5-8B-A1B** (v1.0.9, `lfm2moe`). The [independent CPU reference](../시험/참조lfm2moe.py)
    and [CUDA router](../커널/생성MLA.gl) use this order.

    - Apply the mixing rules in item 20. Layers 2, 6, 10, 14, 18 and 21 use attention, counting from zero.
      The other layers use three-tap convolutions. Layers 0 and 1 use a dense FFN of width 7,168.
      Layers 2 through 23 select four of 32 experts of width 1,792.
    - Rank experts by the sigmoid of each router score plus `exp_probs_b.bias`, breaking ties by lower index.
      Let `s0` through `s3` be the selected sigmoid values **before** adding the bias, in rank order.
      Divide each by `(((s0 + s1) + s2) + s3) + fp32(10⁻⁶)`, rounding each addition to fp32.
    - Apply SwiGLU and the down projection in each expert. Combine the four weighted outputs in the order
      specified in item 11, step 6 and add the residual. There is no shared expert.

25. **Spark-X2.5 and X2.6 4B** (development, `spark2_5`). The [CPU reference](../시험/참조spark.py) and
    [head gate kernel](../커널/생성Spark.gl) use the following order.

    - All 36 layers use RMSNorm with ε = 10⁻⁶. Project the same normalized input to QKV and to 16 gates.
      Split consecutive spans of 4,096, 1,024 and 1,024 values into Q, K and V. Skip per-head normalization.
    - At zero-based layers where the index modulo four is three, use full attention. Rotate only the first
      64 components of Q and K, pairing (i, i + 32) with base 5,000,000. Other layers attend to the latest
      512 positions including the current one. Rotate all 256 components in pairs (i, i + 128) with base
      10,000. Leave V unchanged.
    - Query head h reads KV head ⌊h/4⌋. Scale scores by 1/16. After reducing attention, multiply each of
      the 256 output values by the same gate for head h using the sigmoid in item 9. Apply the output
      projection and add the residual.
    - Apply the second RMSNorm, GeGLU with the tanh approximation, the down projection and the residual
      addition. After the final RMSNorm, X2.5 reuses its Q6_K input table. X2.6 uses a separate Q8_0
      output matrix and BF16 input embeddings.

### Head size 128 (stage 22 — Qwen2.5-7B and larger)

The head-64 contract is unchanged. Three things differ at head size 128:

1. **Score scale**: the score sum chains the four 32-value blocks in ascending b with fmas (block 0 is the initial value — the same
   form as the two blocks of head 64), then multiplies once: s ← s × c with c = float32(1/√128) = 0x3DB504F3 =
   0.088388346135616302490234375 (round-to-nearest). Head 64's 0.125 is a power of two and can be applied anywhere; c is not, so its
   place is fixed.
2. **RoPE**: the table is [position][64], θ_i = θ^(−2i/128) (i = 0 … 63, correctly rounded in fp64), rotation pairs (i, i + 64). The
   fma forms are those of head 64.
3. **Output o_d** uses the formula of section 2.4 for each of the four 32-value blocks of values (d = 0 … 127). Written exp, the sum l
   and the two-level merge are unchanged. A group or tile state is (M, L, two spare, O[128]) = 132 values.

### Head size and RoPE dimensions (0.12.0 12-3b — the general path, [`문서/블록조합.md`](../문서/블록조합.md))

1. **Head size h** (32 ≤ h ≤ 256): sections 2 and 3 run on the head padded with zeros to h′ = ⌈h/32⌉ · 32, and the padded outputs are
   dropped — zeros change neither the block maxima nor the integer sums, so the bits are the same. The score scale is c = float32(1/√h)
   of the real head size (the same place as item 1 of head size 128; exact when h is a power of 4). The engine (0.12.0 12-3c-2) pads
   heads of h ≤ 128 with zeros all the way to 128 and runs the head-128 kernels — the blocks beyond h′ add zero to the score chain and the
   weighted sum (a zero of either sign is the same input to the exponential), so the bits are the same.
2. **RoPE dimensions** n_rot (GGUF `rope.dimension_count` — h when absent): only the first n_rot dimensions rotate — table cos · sin
   [position][n_rot/2], θ_i = θ^(−2i/n_rot) (correctly rounded), pairs (i, i + n_rot/2), the fma forms of item 2 of head size 128. The
   other dimensions pass through.
3. **Width, query width and FFN** that are not multiples of 32 pad the activation blocks with zeros (the same values). RMSNorm divides
   by the real width (section 4.1).

## 5. Sampling (stage 28 — the server)

Non-greedy generation picks the next token from one row of logits z (the V float32 values the engine produced) by this contract. All
arithmetic is float64, rounded once per operation in the written order, with no fused multiply-add. The chosen token depends only on
(that row of logits, the parameters, the seed, the step). The logits do not depend on the batch, the slot or how the prompt was fed
(sections 1–4), so sampling does not either. The geul-language version is [`호스트/뽑기.gl`](../엔진/뽑기.gl); the Python version is
[`시험/뽑기.py`](../시험/뽑기.py).

Inputs: temperature T (≥ 0), top_k K (integer ≥ 0, 0 = off), top_p P (0 < P ≤ 1), min_p Q (0 ≤ Q < 1), seed s (u64), step i (0 for the
first generated token of a request).

1. If T = 0 or K = 1, pick the smallest index whose z is the maximum (the same as the device argmax).
2. Order the indices by (z descending, then index ascending — −0 and +0 are equal): j₁, j₂, ….
3. a_k = (f64(z_{j_k}) − f64(z_{j₁})) / T. The candidates are the prefix with a_k ≥ −40 (length n_F). This is a declared loss:
   probabilities below e⁻⁴⁰ ≈ 4 × 10⁻¹⁸ of the largest are set to 0.
4. n_K = min(K, n_F) if K > 0, else n_F.
5. w_k = exp_w(a_k) for k ≤ n_K (w₁ = 1), and c_k = c_{k−1} + w_k (c₀ = 0, in order).
6. top-p: if P < 1, n_P is the smallest k with c_k ≥ P × c_{n_K}; else n_P = n_K.
7. min-p: n_Q is the number of k ≤ n_K with w_k ≥ Q (n_K if Q = 0).
8. n = min(n_P, n_Q) (≥ 1).
9. u = (splitmix64(s, i) ≫ 11) × 2⁻⁵³ and t = u × c_n. Pick j_k for the smallest k ≤ n with c_k > t, or j_n if none (rounding).

- **splitmix64(s, i)**: start from x = s + (i + 1) · 0x9E3779B97F4A7C15 (mod 2⁶⁴), then x ← (x ⊕ (x ≫ 30)) · 0xBF58476D1CE4E5B9,
  x ← (x ⊕ (x ≫ 27)) · 0x94D049BB133111EB, x ← x ⊕ (x ≫ 31), with logical shifts. This is the (i + 1)-th output of SplitMix64 seeded with s.
- **exp_w(a)**, a ∈ [−40, 0]:
  - k = ⌊a × 0x3FF71547652B82FE + 0.5⌋
  - r = (a − k × 0x3FE62E42FEE00000) − k × 0x3DEA39EF35793C76 (float64 bit patterns: 1/ln 2, and fdlibm's high and low parts of ln 2)
  - p ← 1/13!, then p ← p × r + 1/n! for n = 12 … 0, where 1/n! = f64(1) / f64(n!)
  - the value is p × 2^k (2^k built from its bits, so the multiply is exact)

Defaults when a request omits a field are those of llama-server: T 0.8, K 40, P 0.95, Q 0.05. Without a seed, the server draws one and
returns it in `geulpu.seed`, so the response can be reproduced. The order differs from llama.cpp, which applies top-k, top-p and min-p
to the temperature-1 distribution and the temperature last. This contract applies the temperature first (the Hugging Face order).

**Inside a tool call (0.15.0).** When the request has tools and the reply has opened a Qwen-style tool call (`<tool_call>` …
`</tool_call>`, JSON or XML — and since 0.24.0 the two forms whose markers are plain text rather than special tokens: `<tool_call>` …
`</tool_call>` written as text, and functionary's `<function=` … `</function>`), special tokens (GGUF types 3 and 4 — control and
user-defined) are removed from the candidates, except the closing `</tool_call>` (when it is a special token) and the tokens that end
generation. Greedy decoding picks the largest z among the remaining indices (the smaller
index on ties); otherwise steps 1–9 above run on the row with the removed tokens' z set to −∞ (same seed and step). Outside a call, and
at steps inside a call where the chosen token is not a removed one, nothing changes. Why: when the model picks a special token such as
`<|im_start|>` in the middle of a call (at a rare token), the call is cut and cannot be parsed (real-use evaluation — Qwen3-32B gave it
28 % at the '켬' of a path). llama.cpp prevents the same with its tool-call grammar. The engine writes one server log line whenever it
removes a token.

### 5.2 Log-probabilities (stage 38 — the server, [`문서/38단계.md`](https://github.com/wwoosshh/GeulPU/blob/main/문서/38단계.md))

Log-probabilities (`logprobs`, `top_logprobs` and the scores of `echo`) are computed from one row of logits z (the V float32 values the
engine produced) by this contract. All arithmetic is float64, rounded once per operation in the written order, with no fused
multiply-add. The distribution is **the model's** (temperature 1, no filtering) — not the sampling distribution of section 5. The
geul-language version is [`호스트/로그확률.gl`](../엔진/로그확률.gl); the Python version is [`계약/로그확률.py`](로그확률.py).
Because the logits do not depend on the batch, the slot or the path (generation step or prompt path), neither do the log-probabilities:
the values received while generating are bit-identical to the values from scoring the same text with `echo`.

1. j₁ = the smallest index whose z is the maximum, m = f64(z_{j₁}). a_j = f64(z_j) − m.
2. w_j = exp_w(a_j) (section 5's exp) for a_j ≥ −40, else 0. This is a declared loss (terms below e⁻⁴⁰ of the largest leave the sum).
3. Split the vocabulary into 16 ranges: B = ⌈V / 16⌉, range r = [rB, min(V, (r + 1)B)). In each range, starting from 0.0 and in index
   order, S_r ← S_r + w_j and T_r ← T_r + w_j · a_j (the product is rounded once). S = (…((S₀ + S₁) + S₂) + …) + S₁₅, and T likewise.
   The ranges exist so the work can be split across worker threads — the order inside and across ranges is fixed, so the result does
   not depend on the number of threads.
4. L = log_w(S), **logprob_j = a_j − L**, entropy **H = L − T / S**.
5. Top k (≤ 20 in the OpenAI-compatible fields, ≤ 128 through `geulpu.top_logprobs`): the first k indices in (z descending, then index
   ascending — −0 and +0 are equal) order, with their logprobs. The first k′ entries of a larger k equal what k′ returns.

- **log_w(x)** follows fdlibm's `e_log.c` step by step (S is a normal number between 1 and V): the exponent k and the mantissa are taken
  from the bits, the mantissa is brought into [√2/2, √2) and f = xn − 1; |f| < 2⁻²⁰ has its own short path; otherwise s = f / (2 + f),
  z = s·s, w = z·z, t1 = w·(Lg2 + w·(Lg4 + w·Lg6)), t2 = z·(Lg1 + w·(Lg3 + w·(Lg5 + w·Lg7))), R = t2 + t1, and the two fdlibm forms
  combine f, s, R and k·ln2 (high and low parts). Constants as float64 bits: Lg1 0x3FE5555555555593, Lg2 0x3FD999999997FA04,
  Lg3 0x3FD2492494229359, Lg4 0x3FCC71C51D8E78AF, Lg5 0x3FC7466496CB03DE, Lg6 0x3FC39A09D078C69F, Lg7 0x3FC2F112DF3E5244,
  1/3 = 0x3FD5555555555555, ln 2 high and low as in section 5. The contract self-test (quick check) keeps it within 1 ulp of the
  correctly rounded ln (6,021 values — at most 1 ulp).

Responses: chat uses the OpenAI form `logprobs.content` (token, logprob, bytes, top_logprobs); completions use `logprobs` (tokens,
token_logprobs, top_logprobs, text_offset — with echo the prompt tokens come first, null before `geulpu.echo_from`). The `geulpu`
object carries the ids and values of the top k (`top_ids`, `top_logprobs` — the completions dictionary form merges tokens with the
same text), the entropy (`entropy`, `prompt_entropy`), the prompt tokens (`prompt_tokens`) and the logit hashes of the echo rows
(`prompt_logit_hashes`). Numbers are written with 17 significant digits, so the float64 values come back unchanged. Model evaluation 1-1
([`문서/모델평가.md`](../문서/모델평가.md)): a request with `geulpu.top_logprobs` (0–128) gets that many entries in the `geulpu` top-k fields
(`top_ids`, `top_logprobs`, `prompt_top_ids`, `prompt_top_logprobs`; the OpenAI-compatible fields keep the k of `logprobs` — the first k of the
same order), and a `/v1/completions` echo with `geulpu.token_ids_logprob` (a list of token ids for each scored position — as many lists as
prompt length − `echo_from`, at most 256 ids each) gets, under the same name, the logprob_j of those tokens at each position (the formula
of step 4 — bit-identical to the top-k and score values).

- **Logit hash** (`logit_hashes`, `prompt_logit_hashes`): for each 32-bit value w of a logit row (V float32 values),
  h ← (h ^ w) × 1099511628211 (mod 2⁶⁴), starting from h = 0xcbf29ce484222325 (FNV-1a 64). Written as 16 hex digits.
- **Logit rows** (`logits`, `prompt_logits` — requested with `geulpu.logits: true`): the very rows the logit hashes cover, returned in the
  response's `geulpu` object. `logits` has one entry per step (same order and count as `logit_hashes`); `prompt_logits` has one entry per
  row scored by echo (same order and count as `prompt_logit_hashes` — present only for an echo requested with `logprobs`). An entry is
  one string: the row's V float32 values as little-endian bytes (4V bytes), base64-encoded (RFC 4648 standard alphabet, `=` padding). At
  most 64 rows per request — a request whose `max_tokens` plus the number of rows scored by echo (prompt length − `echo_from`) exceeds 64
  gets a 400, and so does one without `max_tokens`. With streaming the rows come in the final chunk's `geulpu` object. This is an output
  format, not part of the arithmetic contract: tokens, log-probabilities and logit hashes equal those of the same request without the
  field.
- **Fingerprints and reproduction files** (run screen and Reproduce › Checks — a record format, not part of the arithmetic contract): token fingerprint
  = SHA-256(`geulpu-fp/1\nmodel <model file SHA-256>\nprompt <ids,…>\ntokens <ids,…>\n`), logit fingerprint = SHA-256(`<token
  fingerprint>\n<per-step logit hashes,…>\n`) — the device and backend are not included. A capsule (`geulpu-capsule/1`) holds the request
  (prompt tokens, temperature, top-k, top-p, min-p, seed as the raw integer, `step_offset`, `max_tokens`), the result (tokens,
  log-probabilities, entropy, top k, logit hashes), the model (name, file, size, SHA-256) and where it was made (`made_on` — the device and
  backend are a record written by the maker; the computation mode `precision` · `kv8` · `fast_attention` and the YaRN factor `yarn` (#23 —
  section 4.8, 0 = none) choose the contract the check uses). [`도구/repro_check.py`](../도구/repro_check.py) checks it without a GPU, with this
  contract's CPU reference (sections 1–5): the same tokens, logit hashes, log-probabilities and fingerprints.

### 5.3 Layer lens — the logit lens (GeulPUv2 #96, [`문서/층렌즈.md`](../문서/층렌즈.md))

The layer lens reads the residual stream of one prompt row at every layer with the final logit computation (the logit lens — the
next-token distribution the model would give if it stopped at that layer). It is defined for the blocks of section 4 (qwen2, qwen3,
llama) and, from 0.13.0, for the gemma4 block of 4.12; architectures with other blocks do not accept it until their own section defines it.

1. x_l(r): the output of block l (0 … L − 1) for row r — the D float32 values after both residual additions (attention and FFN), that
   is, the input of block l + 1. It is the engine's residual row as is. For gemma4 it is the x after the layer of 4.12 (both residual
   additions and the layer scale of item 5).
2. z⁽ˡ⁾(r) = the logit linear layer (section 1 — in the output weight's format, bias 0) of RMSNorm(x_l(r); `output_norm`) (section 4,
   item 1) — the same formula and the same module contract (exact or fast) as the final logits. For gemma4 the softcap of 4.12 item 6
   follows (the same formula as the final logits — the softcap is monotonic, so the top 1 and the ranks are those before it, while the
   probabilities and the entropy are those of the model's actual output). So z⁽ᴸ⁻¹⁾(r) is bit-identical to row r's final logits.
3. For each layer, section 5.2 as is: the logprob of the target (the token r + 1 that row r scores), the entropy, the top k and the
   logit hash, and the target's rank (its position, from 1, in the order of 5.2 item 5 — z descending, then index ascending).

Responses: on a completions (`/v1/completions`) echo (`max_tokens` may be 0; `logprobs` is required), asking for `geulpu.layer_lens`
(`true` or `{"top_k": k}` — k from 0 to 20, by default the `logprobs` k) reads row r = `echo_from` − 1 (the row that scores token
`echo_from`; `echo_from` must be at least 1 and at most the prompt length − 1) at all L layers, and `geulpu.layer_lens` carries `row`,
`token`, `layers` and, per layer, `token_logprobs`, `entropy`, `top_ids`, `top_logprobs`, `logit_hashes` and `ranks` (layers 0 … L − 1
in order; numbers with 17 significant digits as in 5.2). A model that does not accept it (other blocks, or split across GPUs) gets 400.
[`도구/repro_check.py`](../도구/repro_check.py) `--layer-lens` computes the layer lens for steps of a capsule without a GPU, with this
section's CPU reference.

### 5.4 Jacobian lens (GeulPUv2 #96 phase 2, [`문서/층렌즈.md`](../문서/층렌즈.md))

The Jacobian lens moves the x_l of 5.3 into the final layer's basis with a D × D matrix J_l fitted outside, then reads it with the
formula of 5.3 (Anthropic 2026 — J_l is the mean, over the positions p of the prompts, of Σ_{p′ ≥ p} ∂x_{L−1}(p′)/∂x_l(p) in the original
model, fitted by jlens). J_l is not a value this contract computes but an input (the J file); this section fixes how to compute with
it. So the same J file, the same model file and the same module contract give the same bits on every GPU and in every run. The blocks are
qwen2, qwen3 and llama of section 4 (not gemma4 yet — no J has been fitted for that block; as in 5.3 item 2, its readout would end with
the softcap).

1. **J file** (`geulpu-jlens/1`): a safetensors file — for each source layer l (the fitted ones among 0 … L − 2) a tensor `J.<l>` (F16,
   shape [D][D], row-major — row i is element i of u). In `__metadata__`, `format` is `geulpu-jlens/1`, `d_model` is D and `n_layers`
   is L — the file is refused when either differs from the model. The fit record (`fit` — tool, commit, original model, prompts,
   parameters) and the checked GGUF files (`checked` — file SHA-256 and agreement) are JSON strings and take no part in the computation.
2. u_l(r) = J_l x_l(r): for each element i, a double s ← +0, then for j = 0, 1, …, D − 1 in order s ← s + J_l[i][j] · x_l(r)_j. The
   halves of J are taken as they are (subnormals too); x is read like an input of rule R in section 0 (a subnormal reads as a zero of the
   same sign — the engine's x_l has none). The product of a half and a float is exact in double; each addition rounds to the nearest
   double (ties to even) — no fused multiply-add. u_l(r)_i = float(s) — like a result of rule R, one round to nearest at 24 significand
   bits (with no exponent limit), and a magnitude below 2⁻¹²⁶ becomes a zero of the same sign. Elements i are independent, so splitting
   them over threads gives the same bits.
3. z_J⁽ˡ⁾(r) = item 2 of 5.3 applied to u_l(r) instead of x_l(r) — the logit linear layer of RMSNorm(u_l(r); `output_norm`), under the
   same module contract (exact or fast). The last layer L − 1 and layers missing from the J file are not multiplied by J (z⁽ˡ⁾ of 5.3 as
   is — the last layer is bit-identical to the final logits).
4. For each layer, section 5.2 as is (the same as item 3 of 5.3).

Responses: asking for `geulpu.layer_lens` as `{"jacobian": true}` (it can go with `top_k`) in the request of 5.3 reads the same row r
with this section as well when the server was started with `--jlens <J file>`, and `geulpu.jacobian_lens` carries the same shape as
`layer_lens` (`row`, `token`, `layers` and the per-layer values) plus `jlens_sha256` (the J file's SHA-256) and `source_layers` (the
number of source layers). A server started without a J file answers 400. The engine downloads row r's x_l at every layer (it splits the
plan per layer — the kernels are unchanged), computes item 2 on the host, and reads x_l and u_l in one go (2L rows) with the two kernels
of the final logits — rows are independent, so the `layer_lens` of this response is bit-identical to a response that did not ask for J.
The app passes `<name>.jlens.safetensors` next to the model file to the server.

[`도구/jlens_fit.py`](../도구/jlens_fit.py) fits a J file with jlens on the original (Hugging Face) model.
[`도구/repro_check.py`](../도구/repro_check.py) `--jlens <J file>` computes the Jacobian lens with this section's CPU reference for the
steps of `--layer-lens`.

## 6. What the tests check ([`시험/`](../시험))

| Test | What |
|---|---|
| Matmul | every linear kernel of the module (tensor-core tiles · dp4a row kernels) against the CPU reference — real layer weights, random and extreme activations |
| Attention kernels | KV cache bytes, prompt-attention output digits and info, decode O/L against the CPU reference |
| Paths | the same token sequence all at once · one at a time · prompt + one at a time · two pieces · megakernel · three sentences batched · 64 tokens at a time · repeated — logits compared bit for bit |
| Cache bytes | whether the KV cache filled by those paths equals the one filled one token at a time |
| Conversation | chunks of different lengths fed and generated in turns equal one-shot processing, down to tokens and cache |
| Long context | the new kernels against the CPU reference (two heads), against each other (all heads); megakernel vs separate kernels; split vs one-shot feeding |
| 7B — head 128 ([`시험/머리128.py`](../시험/머리128.py) · [`시험/줄128.py`](../시험/줄128.py) · [`시험/참조7B.py`](../시험/참조7B.py) · [`엔진/시험_7B.gl`](../엔진/시험_7B.gl)) | RoPEKV · group kernels · group merge · tile kernels · tile merge (2100 random rows · real values of 7B layer 0, five paths) against the CPU reference; row kernels (five weights × rows 1 … 4 × three epilogues); all rows of logits for three chat prompts + 16 generated tokens against the CPU reference's full forward pass; the five paths (decode graph · all at once · in four · one row at a time · again) — logits and KV cache |
| Qwen2 ([`시험/qwen2.py`](https://github.com/wwoosshh/GeulPU/blob/main/시험/qwen2.py)) | every linear kernel (row-major · column-major · row · batched-row) · RMSNorm · RoPE+KV · SwiGLU conversions · GQA attention (five kernels + the decode kernel) against the CPU reference; paths (all at once · one at a time · two pieces · split feeding · small chunks · conversation) — logits and cache; all rows of logits for three chat prompts, and the last row beyond position 1024, against the CPU reference's full forward pass; repeatability of the terminal runner; GPT-2 module source unchanged |
| Qwen2 decode megakernel ([`시험/메가15.py`](https://github.com/wwoosshh/GeulPU/blob/main/시험/메가15.py)) | megakernel vs the stage-14 decode graph — logits and tokens at each of 64 steps for three chat prompts and contexts 1024 · 2100 · 8192, then the KV cache bytes; three turns of the runner's conversation (stopping inside the kernel at the end token) — tokens and cache; GPT-2 module source unchanged |
| k-quants (stage 26 — [`시험/판26.py`](../시험/판26.py)) | every k-quant kernel (243 cases: 11 tile shapes × epilogues × formats, row kernels, embeddings) on real weights of three GGUF files; full forward passes of Q4_K_M · Q5_K_M · Q6_K against the CPU reference |
| Fast contract F1 (GeulPUv2 stage 2 — [`시험/판23.py`](../시험/판23.py) · [`시험/판26.py`](../시험/판26.py) · [`시험/참조7B.py`](../시험/참조7B.py) · [`시험/품질.py`](../시험/품질.py)) | every linear kernel of the `--빠른` modules (Q8_0 · Q4_0 282 cases, Q4_K_M · Q5_K_M 81 cases — real 7B layer-0 weights, random and extreme activations) against the CPU reference with one digit; the five paths and every row's logits of three chat prompts against the CPU reference's full forward pass; the hidden loss relative to the exact mode (KL · top-1 agreement) compared with llama.cpp (criterion B′) |
| 8-bit KV F1A′ (GeulPUv2 ③b-2 — [`시험/계약자체.py`](../시험/계약자체.py) · [`시험/머리128.py`](../시험/머리128.py) `--KV8`) | the CPU reference itself (storage against exact rational arithmetic, the match with the ③b-1 emulation, a row-by-row transcription of section 2.1); RoPEKV, prompt attention, decode attention (tile kernel and its four-warp form) and the merges of the `--빠른 --KV8` module — 2100 random rows, extreme values, real values of 7B layer 0, long context up to 32,768, every path — KV cache (int8 and float32 scales) and outputs against the CPU reference; the engine's five paths and every row's logits of three chat prompts against the CPU reference's full forward pass (`시험/참조7B.py --KV8`), the paths at long context up to 131,072, and the 8-bit KV prompt-cache chunks (`시험/저장소CPU.py` · `엔진/시험_저장소`) |
| Qwen3 (stage 37 — [`시험/머리정규화37.py`](https://github.com/wwoosshh/GeulPU/blob/main/시험/머리정규화37.py) · [`시험/참조7B.py`](../시험/참조7B.py) · [`시험/참조생성.py`](https://github.com/wwoosshh/GeulPU/blob/main/시험/참조생성.py)) | the head-norm kernel (rows 1 · 4 · 64 · 2048 × the weights of every layer of 8B, random and extreme values) against the CPU reference — v untouched; every row's logits of three chat prompts + 16 generated tokens for 1.7B · 8B (Q8_0 · Q4_K_M) · two synthetic 14B-shape models against the CPU reference's full forward pass; five-path, Vulkan and shared32-emulation summaries equal to CUDA; greedy generation with the CPU reference (not a criterion — compared with llama.cpp) |
| Query width ≠ hidden size (GeulPUv2 0.11.0, step 1-6a — [`시험/머리128.py`](../시험/머리128.py) · [`시험/참조7B.py`](../시험/참조7B.py) · [`엔진/시험_7B.gl`](../엔진/시험_7B.gl) · [`엔진/시험_추측.gl`](../엔진/시험_추측.gl) · [`엔진/시험_긴문맥.gl`](../엔진/시험_긴문맥.gl)) | Qwen3-0.6B (hidden 1,024, query width 2,048 — q, the attention output and the input of the output projection are wider than the hidden size), its Q8_0 file and a local Q4_K_M requantization: the RoPEKV, group, merge and generation kernel variants (2,100 random rows, 600 extreme rows, three sets of real layer-0 values, long contexts up to 32,768 — exact, 8-bit KV and F2) against the CPU reference; every row's logits of three chat prompts + 16 generated tokens for the exact, fast, 8-bit KV and F2 modules (Q8_0) and the exact and 8-bit KV modules (k-quant) against the CPU reference's full forward pass, and the five paths; table steps of 2–8 rows of one slot against one row at a time; the four long-context paths up to position 32,760 |
| IQ4_XS (GeulPUv2 0.11.0, step 1-6c — [`시험/계약자체.py`](../시험/계약자체.py) · [`시험/판26.py`](../시험/판26.py) · [`시험/참조7B.py`](../시험/참조7B.py) · [`엔진/시험_7B.gl`](../엔진/시험_7B.gl)) | the CPU reference itself (values unpacked one by one from raw blocks — the formula of llama.cpp's dequantize_row_iq4_xs — and slow against BLAS); every IQ4_XS kernel variant of the KI module (row kernel, 11 tile variants, 3 row-tile variants, three epilogues, two embeddings, logits) with the real weights of two IQ4_XS files (Qwen3-0.6B requantized — one mixing in Q5_K · Q6_K, one with an IQ4_XS token table and output) and random and extreme activations, exact and fast modules, against the CPU reference; every row's logits of a whole model (three chat prompts + 16 generated tokens) against the CPU reference and the five paths, table steps of 2–8 rows, long context |
| General path — 0.12.0 12-3b ([`시험/계약자체.py`](../시험/계약자체.py) · [`시험/참조7B.py`](../시험/참조7B.py)) | the 16-bit block weight conversion against exact rational arithmetic, `행렬곱16` against the contract's sentences transcribed in rational arithmetic (exact and fast, depth padded with zeros), bit equality of attention with a zero-padded head; the CPU reference (F16 · BF16 · F32, head 64, width 896) against llama.cpp's next-token distribution |
| 16-bit block weight kernels — 0.12.0 12-3c-1 ([`시험/판16.py`](../시험/판16.py)) | every kernel variant of the `--W16` modules (exact and fast) — 11 tile kernels × two epilogues, the one-row kernel × three epilogues, `SwiGLU정수로`, the F16 · BF16 · F32 embeddings and their decode-graph variants (subnormal values included) — with random weights (sizes varying by row and block, zero blocks, values 2⁻²⁰ of the block maximum), random and extreme activations and extreme weights (blocks whose exponent is clipped at −98), up to the edges of 100 rows, 1,000 columns and depth 1,100 (zero-padded), against the CPU reference |
| F16 tensor-core attention — GeulPUv2 tensor-core attention A1 and A2 ([`시험/계약자체.py`](../시험/계약자체.py) · [`재기/H100/f16비트.py`](../재기/H100/f16비트.py)) | the 2.3 CPU reference itself: `F16로` against the nearest exact rational (ties, subnormals, the overflow edge) and `F16넘침`; `텐서곱합` (`형식="f16"`, families H and A — F16 subnormals with exponent −14) against rational arithmetic transcribed term by term from the contract text; `어텐션F16` against a row-by-row transcription (diagonal tiles, the end of the text, two groups) and a row computed like a generation step. One hardware comparison (f16비트.py — H100, 2026-12-10): 8,976,384 outputs of single `mma.sync` and `wgmma` calls, depth-128 score chains, the attention tile kernel (1,024 tiles) and the shared-memory tile kernel (R = 1 and 2) — 0 differing bits, and `wgmma` = `mma.sync` on the same inputs (4,194,304 outputs) |
| MoE — 0.12.0 12-3g-1 ([`시험/계약자체.py`](../시험/계약자체.py) · [`시험/참조35.py`](../시험/참조35.py) · [`시험/qwen35수학.py`](../시험/qwen35수학.py)) | top-k ties (−0 and +0 too), the softmax (fold over 32 strands), weights, sum and the router's fma chain against scalar computations copied from the contract text, one row's result independent of the other rows (the same bits however rows are picked and grouped); the CPU reference (Qwen3.6-35B-A3B Q4_K_M) against the math reference (fp64) and llama.cpp — next-token distributions and chosen experts |
| MoE kernels — 0.12.0 12-3g-2 ([`시험/판MoE.py`](../시험/판MoE.py)) | the `--MoE Q8_0 · K` modules: `MoE라우팅` (ties, −0 and +0, experts spanning several tiles, empty experts), `MoE배치`, `MoE모으기`, every grouped tile kernel (11 variants × epilogues "" and SwiGLU정수 × Q8_0, Q4_K, Q5_K, Q6_K — 64 random experts; rows outside an expert's range stay untouched) and `MoE합`, then the MoE FFN chained through the GPU outputs, against the CPU reference |
| Concurrent-request row kernels — 2026-11-23 ([`시험/판여럿.py`](../시험/판여럿.py)) | every `정수줄여럿` kernel of the Qwen3.5 k-quant modules (exact and fast — k-quant Q4_K, Q5_K, Q6_K × epilogues "", 잔차 and SwiGLU정수 where they fit in 48 KB of shared memory; classic Q8_0 "" and 잔차) at rows 1 … 8, with Qwen3.5-9B Q4_K_M's real weights (β and α included) and a made-up Q8_0 matrix for the edges (1,000 columns, depth 4,192), random and extreme activations, against the CPU reference (120 cases each); the server's 8 concurrent requests equal to the same requests alone (64 prompts × 256 tokens — tokens, top-20 log-probabilities and logit hashes) |
| Gemma 4 — 0.12.0 12-3h-1 ([`시험/계약자체.py`](../시험/계약자체.py) · [`시험/참조gemma4.py`](../시험/참조gemma4.py) · [`시험/gemma4수학.py`](../시험/gemma4수학.py)) | the bits of the constants c_a, c_b and fp32(2/30); GeGLU and the softcap against scalar computations copied from the contract text, and their error bounds against the exact values; the sliding window (a window ≥ the length gives the same bits as attention without a window, keys outside the window cannot change the result, every row equals a hand fold of its tiles and groups); the CPU reference (gemma-4-12b-it Q4_K_M) against the math reference (fp64) and llama.cpp — next-token distributions on chat answers and on text |
| Gemma 3 — 0.24.0 ([`시험/계약자체.py`](../시험/계약자체.py) · [`시험/참조gemma4.py`](../시험/참조gemma4.py) · [`시험/gemma4수학.py`](../시험/gemma4수학.py)) | the bits of the constants fp32(1/√256), fp32(1/√168) and sqrt(fp32(2,560)); the sliding-window layer rule (P absent, 6, 0, an array); the RoPE table with linear scaling 8 equals the table with positions divided by 8 (same bits); attention with score scale 1/16 equals attention on q multiplied by 1/16 (same bits); the CPU reference (gemma-3-4b-it Q4_K_M) against the math reference (fp64) and llama.cpp — next-token distributions on chat answers and on text |
| Gemma 4 E2B · E4B — 0.24.0, stage 24-5 ([`시험/계약자체.py`](../시험/계약자체.py) · [`시험/참조gemma4.py`](../시험/참조gemma4.py) · [`시험/gemma4수학.py`](../시험/gemma4수학.py)) | the bits of the constants c_h, c_p (n = 256) and sqrt(fp32(1,536)) (the values of llama.cpp's fp32 expressions); the per-layer input (PLE) against a computation copied from the contract text; the contract's formula equals llama.cpp's folded one (double precision); the layer a KV-sharing layer reads (the layer patterns of the E2B and E4B); the math reference (gemma-4-E2B-it and E4B-it Q4_K_M) against llama.cpp — next-token distributions on chat answers and on text; the CPU reference (E2B) against the math reference |
| Gemma 4 26B-A4B — 0.24.0, stage 24-5 ([`시험/계약자체.py`](../시험/계약자체.py) · [`시험/참조gemma4.py`](../시험/참조gemma4.py) · [`시험/gemma4수학.py`](../시험/gemma4수학.py)) | the bits of the constant c_r (width 2,816 — the value of llama.cpp's fp32 expression and the correctly rounded 1/√width); the router input's weights and the per-expert scale of the weights against a computation copied from the contract text; the math reference (gemma-4-26B-A4B-it Q4_K_M) against llama.cpp — next-token distributions on chat answers and on text; the CPU reference against the math reference, and the experts picked in each layer |
| Inkling 2 — 0.25.0, stage 25-1 ([`시험/계약자체.py`](../시험/계약자체.py) · [`시험/참조inkling2.py`](../시험/참조inkling2.py) · [`시험/inkling2수학.py`](../시험/inkling2수학.py) · [`시험/합성inkling2.py`](../시험/합성inkling2.py)) | the constants 1 ÷ sqrt(fp32(n)) (n = 5, 9, 2,304) are the correctly rounded 1/√n; the log and τ against the contract's sentence and the exact ln (within 2 ulp, exactly 1 below the floor); L2-norm clipping, the relative-position-bias table, the short convolution (static, dynamic, continuing the state), the block attention residual, the loop control and SITU against the contract's sentence per element (bits); the attention's bias and sink (without them the earlier contract unchanged, a tiny sink bit-identical to no sink, within 2⁻⁹ of fp64). On a synthetic file (random weights) the math reference equals llama.cpp b12662 (KL 10⁻¹¹) and the contract is at KL 10⁻⁵ from the math reference |
| Qwen4 — 0.26.0, stage 26-1 ([`시험/계약자체.py`](../시험/계약자체.py) · [`시험/참조qwen4.py`](../시험/참조qwen4.py) · [`시험/qwen4수학.py`](../시험/qwen4수학.py) · [`시험/합성qwen4.py`](../시험/합성qwen4.py)) | the stream norm, mix, inject weight and addition, the block mean, the indexer score, the PLE gate and the dilated convolution against the contract's sentence per element (bits); the QSA selection (every key up to 2,051 tokens, the budget, the order of equal scores); the selected attention (a window mask equals the window, all keys equal no selection, changing unselected keys keeps the bits); the n-gram rows against transformers' formula and in chunks. On a synthetic file (random weights) the math reference equals llama.cpp b13146 (KL 10⁻⁹), the contract is at KL 5 × 10⁻⁸ from the math reference, and the chosen experts and QSA blocks all match |
| Log-probabilities (stage 38 — [`시험/로그확률38.py`](../시험/로그확률38.py) · [`시험/로그확률서버38.py`](../시험/로그확률서버38.py)) | the geul version (many rows at once and one at a time) against the Python reference — target logprob, entropy and top 20 of synthetic and real logit rows; the reference computed from the logit rows the server recorded (generation steps and echo rows) against the response values, and the rows' FNV hashes; the same tokens scored with echo (cache on and off) against the values from generation; concurrent against one at a time; CUDA against Vulkan |
| Layer lens (#96 — [`시험/렌즈.py`](../시험/렌즈.py) · [`도구/repro_check.py`](../도구/repro_check.py) `--layer-lens`) | the server's per-layer (all L layers) logit hash, target logprob, entropy, top k and rank against the CPU reference (5.3); the last layer against the echo values of the same response; the echo of the lens path (the plan path, also for four rows or fewer) against the echo of the whole answer without the lens; CUDA against Vulkan (exact); refusals (no echo, echo_from at the end, top_k 21, wrong type); inside the CPU reference, the last layer against the final logits |
| Jacobian lens (#96 phase 2 — [`시험/계약자체.py`](../시험/계약자체.py) · [`시험/렌즈.py`](../시험/렌즈.py) `--jlens` · [`도구/repro_check.py`](../도구/repro_check.py) `--jlens`) | the server's per-layer jacobian_lens (logit hash, 5.2 values, rank) against the CPU reference (5.4 — the same J file), the layer_lens of a response that asked for J against one that did not (bits), the last layer against the logit lens's last layer, CUDA against Vulkan (exact), refusal (wrong type of jacobian); J곱 (item 2 of 5.4) against the contract's sentences carried out element by element — the ordered double sum and the rule-R rounding of the exact rational (subnormal halves, −0, 65504, a cancellation whose result depends on the order, values around the 2⁻¹²⁶ threshold), one row at a time against all rows at once, u = x (bits) when J is the identity; the J file (safetensors): write and read, a file built by hand from the specification, refusal of wrong files; in repro_check, the last layer against the final logits |
| Quick check (CI) | without a GPU: the CPU reference against exact rational arithmetic and against an independent per-value dequantizer; byte-identical regeneration of every module; register spills in SASS; the RoPE table (item 8 — unscaled and YaRN factors 2 · 4 up to position 131,072, and from 0.13.0 the two wide tables of 4.12 — half widths 128 and 256 with rope_freqs — [`엔진/시험_로프표.gl`](../엔진/시험_로프표.gl) against the CPU reference in [`시험/로프표.py`](../시험/로프표.py), byte for byte) — see [reproduce.md](https://github.com/wwoosshh/GeulPU/blob/main/docs/reproduce.md) |
