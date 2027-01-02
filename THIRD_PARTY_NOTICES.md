# Third-party notices

<!-- geulpu-doc v1.0.1 2027-01-02 v0.11.0 2026-10-23 6d8da33cfd7df07e -->
<p><sub>Doc version <b>v1.0.1</b> · 2027-01-02 · <a href="docs/versions.md">Version index</a> · First seen v0.11.0 (2026-10-23)</sub></p>

## llama.cpp

The following files are generated from llama.cpp (https://github.com/ggml-org/llama.cpp) sources:

- `엔진/유니코드범주.gl` — Unicode category ranges and the whitespace set of `src/unicode-data.cpp` (generator: `도구/유니코드범주.py`)
- `엔진/사전처리표.gl` — the pre-tokenizer names, regex lists and settings of `src/llama-vocab.cpp`, and the fast-path regexes of
  `src/unicode.cpp` (generator: `도구/사전처리표.py`)
- `계약/정수계약.py` and `엔진/가중치K.gl` include encoded copies of the 512 IQ3_S, 256 IQ3_XXS, 1,024 IQ2_S, 512 IQ2_XS, 256 IQ2_XXS and 2,048 shared IQ1_S/IQ1_M grid entries from [ggml-common.h at b12662](https://github.com/ggml-org/llama.cpp/blob/b12662/ggml/src/ggml-common.h).
- `시험/어휘시험.txt` lists llama.cpp's vocabulary test files (`models/ggml-vocab-*`), which the tests download and do not ship.

```
MIT License

Copyright (c) 2023-2026 The ggml authors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## GSM8K

`앱/data/eval/gsm8k.jsonl` (model evaluation — built-in task) is converted from the GSM8K test set,
`grade_school_math/data/test.jsonl` of https://github.com/openai/grade-school-math (commit 3101c7d5): the 1,319 problems in their
original order, with an instruction sentence added to each problem and only the final answer (after `####`) kept
(converter: `도구/공개과제.py`).

```
MIT License

Copyright (c) 2021 OpenAI

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## MMLU-Pro

`앱/data/eval/mmlu-pro-500.jsonl` (model evaluation — built-in task) is a 500-question subset of the MMLU-Pro test set by TIGER-Lab
(Wang et al., 2024 — https://huggingface.co/datasets/TIGER-Lab/MMLU-Pro, revision b189ec76, `data/test-00000-of-00001.parquet`),
released under the MIT License (dataset card). The subset takes 35 or 36 questions per category, evenly spaced in question_id order;
each question is written as a zero-shot prompt with its options (converter: `도구/공개과제.py`).

```
MIT License

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## ptx-math

`백엔드/SPIRV/근사표.gl` holds the lookup tables of ptx-math (https://github.com/bcarlet/ptx-math, `src/ptxm/tables/*_table.c` —
generator: `시험/근사표만들기.py`), and `백엔드/SPIRV/근사.gl` re-implements its models of the PTX approximate instructions (ex2 · rcp ·
rsqrt · lg2 from `ptxm_*_sm5x`, sin · cos from `ptxm_*_sm70`) as integer SPIR-V, so that the SPIR-V backend gives the bits of an sm_89 GPU
(the replay of llama.cpp runs — `문서/라마재현.md`, stage 3).

```
MIT License

Copyright (c) 2020 Benjamin Carleton

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## MMA-Sim

`백엔드/SPIRV/실수텐서.gl` re-implements the Ada (sm_89) model of MMA-Sim (https://github.com/microsoft/MMA-Sim — `mmasim/arithmetic/fdpa.py`
and the Ada parameters of `nv_ptx/sim.py`) for `mma.sync.aligned.m16n8k16` with f16 · bf16 inputs, as integer SPIR-V (`문서/라마재현.md`,
stage 3).

```
Copyright (c) Microsoft Corporation.

MIT License

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## Unicode Character Database

The character data in `엔진/유니코드표.gl` (normalization) and `엔진/유니코드범주.gl` (categories, through llama.cpp) is derived from the
Unicode Character Database, Copyright © 1991-2026 Unicode, Inc., under the Unicode License v3 (https://www.unicode.org/license.txt).
