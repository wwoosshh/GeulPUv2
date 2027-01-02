#!/usr/bin/env python3
"""구조 회귀 시험 — 공유 코어(엔진 · 커널 생성기 · 구조 레지스트리)를 고친 뒤, 구조마다 작은 모델 파일로 엔진의 로짓 · KV 가 비트까지
그대로인지 본다(문서/개발.md 의 '여러 세션으로 개발하기' — 검증 ②). 고치기 전에 기준을 적고(--쓰기), 고친 뒤 같은 명령으로 견준다.

  python -I -X utf8 시험/구조회귀.py --모델 E:/geulpu-work --작업 <폴더 — SSD> --기준 <기준.json> [--쓰기] [--경우 이름,…] [--글 ../geul-lang-v2]

- 빌드: 커널생성 · ptx-backend · 시험_7B 를 이 저장소의 소스에서 <작업>/bin 에(글(geul) 컴파일러 — --글).
- 경우마다: 모듈(커널생성 → PTX — 이름은 엔진이 모드를 읽는 꼴 그대로)을 만들고, 정한 무작위 토큰열 셋(길이 40 · 73 은 잡기시작 0 — 모든
  행, 길이 1,100 은 잡기시작 1,000 — 덩이 경계 1,024)으로 시험_7B 의 다섯 길(생성 · 한 번에 · 넷으로 · 한 행씩 · 다시)을 GPU 줄
  (시험/GPU줄.py)에 서서 돌린다. 시험_7B 의 요약(경우마다 토큰 · 로짓 해시 · 생성 로짓 해시 · KV 해시 · 길끼리의 같음)과 모듈 PTX 의
  SHA-256 을 적는다.
- --쓰기 면 기준 파일에 쓰고, 아니면 기준과 견준다 — 마지막 줄 '구조 회귀: 모두 같음' 또는 '구조 회귀: 다름 N'(종료 코드 1).
--ptx-target sm_70: 모듈을 계산 능력 7.0 대상의 PTX(ptx-backend --target sm_70)로 만들어 돌린다 — 요약(로짓 · KV 해시)은 대상과 무관하게
기준과 같아야 한다(Tesla V100 같은 카드에서 CUDA 경로를 확인할 때). --compiler: 글 컴파일러의 경로(build-linux.sh 가 만든 bin/geulc).
모델 파일은 받지 않는다(--모델 아래의 경로 — 없는 경우는 건너뜀). Qwen3.5 MoE 는 시험/작은MoE.py 로 뗀 파일(층 4 · 전문가 32), Gemma 4 는
시험/작은젬마.py 로 뗀 파일(12B 의 층 0 · 5 · 6 — 윈도 · 전체 · 윈도, Q8 은 --Q8 로 다시 양자화한 것, Q8V는 humanizer-12b-Q4_K_M의 공유 Q8_0 낱말표를 그대로 쓴 것, E2B · E4B 는 다섯 층씩), deepseek2 는 시험/작은deepseek2.py 로
GLM-4.7-Flash Q4_K_M · Kanana-2-30B-A3B Q4_K_M 에서 뗀 파일(층 0 · 1 · 2 — dense · MoE · MoE).
"""
import argparse
import hashlib
import json
import os
import struct
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, ".."))
EXE = ".exe" if os.name == "nt" else ""

# (이름, --모델 아래의 GGUF, 모듈 이름(엔진이 모드를 읽는 꼴), 커널생성 인자) — 구조 · 형식 · 모드마다 하나씩, 이 PC 의 작은 파일로
경우들 = [
    ("exaone4-32B-Q8", "구조회귀/EXAONE-4.0-32B-Q8_0.gguf", "qwen2e5Q8_5120x40x8x27392x102400_EXAONE4",
     "qwen2e5큰 Q8_0 5120 40 8 27392 102400 --EXAONE4"),
    ("exaone4-32B-K", "구조회귀/EXAONE-4.0-32B-Q4_K_M.gguf", "qwen2e5K_5120x40x8x27392x102400_EXAONE4",
     "qwen2e5큰 K 5120 40 8 27392 102400 --EXAONE4"),
    ("exaone4-32B-KI", "구조회귀/EXAONE-4.0-32B-IQ4_XS.gguf", "qwen2e5KI_5120x40x8x27392x102400_EXAONE4",
     "qwen2e5큰 KI 5120 40 8 27392 102400 --EXAONE4"),
    ("exaone4-W16", "구조회귀/EXAONE-4.0-1.2B-BF16.gguf", "qwen2e5W16_2048x32x8x4096x102400_h64_EXAONE4",
     "qwen2e5큰 W16 2048 32 8 4096 102400 --헤드 64 --RoPE 64 --EXAONE4"),
    ("exaone4-Q8", "구조회귀/EXAONE-4.0-1.2B-Q8_0.gguf", "qwen2e5Q8_2048x32x8x4096x102400_h64_EXAONE4",
     "qwen2e5큰 Q8_0 2048 32 8 4096 102400 --헤드 64 --RoPE 64 --EXAONE4"),
    ("exaone4-K", "구조회귀/EXAONE-4.0-1.2B-Q4_K_M.gguf", "qwen2e5K_2048x32x8x4096x102400_h64_EXAONE4",
     "qwen2e5큰 K 2048 32 8 4096 102400 --헤드 64 --RoPE 64 --EXAONE4"),
    ("exaone4-KI", "구조회귀/EXAONE-4.0-1.2B-IQ4_XS.gguf", "qwen2e5KI_2048x32x8x4096x102400_h64_EXAONE4",
     "qwen2e5큰 KI 2048 32 8 4096 102400 --헤드 64 --RoPE 64 --EXAONE4"),
    ("phi4-mini-Q3_K_M", "구조회귀/microsoft_Phi-4-mini-instruct-Q3_K_M.gguf", "qwen2e5K_3072x24x8x8192x200064_h128r96",
     "qwen2e5큰 K 3072 24 8 8192 200064 --헤드 128 --RoPE 96"),
    ("phi4-mini-Q2_K", "구조회귀/microsoft_Phi-4-mini-instruct-Q2_K.gguf", "qwen2e5K_3072x24x8x8192x200064_h128r96_Q2K",
     "qwen2e5큰 K 3072 24 8 8192 200064 --헤드 128 --RoPE 96 --Q2K"),
    ("phi4-mini-IQ4_NL", "구조회귀/microsoft_Phi-4-mini-instruct-IQ4_NL.gguf", "qwen2e5K_3072x24x8x8192x200064_h128r96_IQ4NL",
     "qwen2e5큰 K 3072 24 8 8192 200064 --헤드 128 --RoPE 96 --IQ4NL"),
    ("phi4-mini-IQ3_M", "구조회귀/microsoft_Phi-4-mini-instruct-IQ3_M.gguf", "qwen2e5K_3072x24x8x8192x200064_h128r96_IQ3S",
     "qwen2e5큰 K 3072 24 8 8192 200064 --헤드 128 --RoPE 96 --IQ3S"),
    ("phi4-mini-IQ3_XS", "구조회귀/microsoft_Phi-4-mini-instruct-IQ3_XS.gguf", "qwen2e5K_3072x24x8x8192x200064_h128r96_IQ3S_IQ3X",
     "qwen2e5큰 K 3072 24 8 8192 200064 --헤드 128 --RoPE 96 --IQ3S --IQ3X"),
    ("phi4-mini-IQ3_XXS", "구조회귀/microsoft_Phi-4-mini-instruct-IQ3_XXS.gguf", "qwen2e5K_3072x24x8x8192x200064_h128r96_IQ3S_IQ3X",
     "qwen2e5큰 K 3072 24 8 8192 200064 --헤드 128 --RoPE 96 --IQ3S --IQ3X"),
    ("phi4-mini-IQ2_M", "구조회귀/microsoft_Phi-4-mini-instruct-IQ2_M.gguf", "qwen2e5K_3072x24x8x8192x200064_h128r96_IQ3S_IQ2",
     "qwen2e5큰 K 3072 24 8 8192 200064 --헤드 128 --RoPE 96 --IQ3S --IQ2"),
    ("phi4-mini-Q41down", "구조회귀/microsoft_Phi-4-mini-instruct-Q4_0.gguf", "qwen2e5Q4_3072x24x8x8192x200064_h128r96_K_Q41down",
     "qwen2e5큰 Q4_0 3072 24 8 8192 200064 --헤드 128 --RoPE 96 --K낱말 --Q41down"),
    ("phi4-mini-Q4_1", "구조회귀/microsoft_Phi-4-mini-instruct-Q4_1.gguf", "qwen2e5K_3072x24x8x8192x200064_h128r96_Q41",
     "qwen2e5큰 K 3072 24 8 8192 200064 --헤드 128 --RoPE 96 --Q41"),
    ("phi4-mini-Q2_K_L", "구조회귀/microsoft_Phi-4-mini-instruct-Q2_K_L.gguf", "qwen2e5K_3072x24x8x8192x200064_h128r96_Q8V_Q2K",
     "qwen2e5큰 K 3072 24 8 8192 200064 --헤드 128 --RoPE 96 --Q8낱말 --Q2K"),
    ("phi4-mini-Q4_K_L", "구조회귀/microsoft_Phi-4-mini-instruct-Q4_K_L.gguf", "qwen2e5K_3072x24x8x8192x200064_h128r96_Q8V",
     "qwen2e5큰 K 3072 24 8 8192 200064 --헤드 128 --RoPE 96 --Q8낱말"),
    ("phi4-mini-Q8", "구조회귀/Phi-4-mini-instruct.Q8_0.gguf", "qwen2e5Q8_3072x24x8x8192x200064_h128r96",
     "qwen2e5큰 Q8_0 3072 24 8 8192 200064 --헤드 128 --RoPE 96"),
    ("phi4-mini-KI", "구조회귀/microsoft_Phi-4-mini-instruct-IQ4_XS.gguf", "qwen2e5KI_3072x24x8x8192x200064_h128r96",
     "qwen2e5큰 KI 3072 24 8 8192 200064 --헤드 128 --RoPE 96"),
    ("phi4-mini-W16", "구조회귀/Phi-4-mini-instruct.BF16.gguf", "qwen2e5W16_3072x24x8x8192x200064_h128r96",
     "qwen2e5큰 W16 3072 24 8 8192 200064 --헤드 128 --RoPE 96"),
    ("phi4-mini-K", "구조회귀/Phi-4-mini-instruct-Q4_K_M.gguf", "qwen2e5K_3072x24x8x8192x200064_h128r96",
     "qwen2e5큰 K 3072 24 8 8192 200064 --헤드 128 --RoPE 96"),
    ("phi3-mini-K", "구조회귀/Phi-3-mini-4k-instruct-q4.gguf", "qwen2e5K_3072x32x32x8192x32064_h96",
     "qwen2e5큰 K 3072 32 32 8192 32064 --헤드 96 --RoPE 96"),
    ("phi3-mini-Q3", "구조회귀/Phi-3-mini-4k-instruct-Q3_K_M.gguf", "qwen2e5K_3072x32x32x8192x32064_h96",
     "qwen2e5큰 K 3072 32 32 8192 32064 --헤드 96 --RoPE 96"),
    ("phi4-Q3", "구조회귀/phi-4-Q3_K_M.gguf", "qwen2e5K_5120x40x10x17920x100352",
     "qwen2e5큰 K 5120 40 10 17920 100352"),
    ("phi3-mini-Q8", "구조회귀/Phi-3-mini-4k-instruct-Q8_0.gguf", "qwen2e5Q8_3072x32x32x8192x32064_h96",
     "qwen2e5큰 Q8_0 3072 32 32 8192 32064 --헤드 96 --RoPE 96"),
    ("phi4-K", "구조회귀/phi-4-Q4_K_M.gguf", "qwen2e5K_5120x40x10x17920x100352",
     "qwen2e5큰 K 5120 40 10 17920 100352"),
    ("phi3-mini-IQ4", "구조회귀/Phi-3-mini-4k-instruct-IQ4_XS.gguf", "qwen2e5KI_3072x32x32x8192x32064_h96",
     "qwen2e5큰 KI 3072 32 32 8192 32064 --헤드 96 --RoPE 96"),
    ("phi3-mini-F16", "구조회귀/Phi-3-mini-4k-instruct-fp16.gguf", "qwen2e5W16_3072x32x32x8192x32064_h96",
     "qwen2e5큰 W16 3072 32 32 8192 32064 --헤드 96 --RoPE 96"),
    ("phi4-f16", "구조회귀/phi-4-f16.gguf", "qwen2e5W16_5120x40x10x17920x100352",
     "qwen2e5큰 W16 5120 40 10 17920 100352"),
    ("phi4-IQ3_XS", "구조회귀/phi-4-IQ3_XS.gguf", "qwen2e5K_5120x40x10x17920x100352_IQ3S_IQ3E_IQ3X",
     "qwen2e5큰 K 5120 40 10 17920 100352 --IQ3S --IQ3S낱말 --IQ3X"),
    ("phi4-IQ2_M", "구조회귀/phi-4-IQ2_M.gguf", "qwen2e5K_5120x40x10x17920x100352_IQ3S_IQ3E_IQ2",
     "qwen2e5큰 K 5120 40 10 17920 100352 --IQ3S --IQ3S낱말 --IQ2"),
    ("phi4-IQ4_NL", "구조회귀/phi-4-IQ4_NL.gguf", "qwen2e5K_5120x40x10x17920x100352_IQ4NL_IQ4E",
     "qwen2e5큰 K 5120 40 10 17920 100352 --IQ4NL --IQ4NL낱말"),
    ("phi3-mini-IQ3_XS", "구조회귀/Phi-3-mini-4k-instruct-IQ3_XS.gguf", "qwen2e5K_3072x32x32x8192x32064_h96_IQ3S_IQ3E_IQ3X",
     "qwen2e5큰 K 3072 32 32 8192 32064 --헤드 96 --RoPE 96 --IQ3S --IQ3S낱말 --IQ3X"),
    ("phi3-mini-IQ2_M", "구조회귀/Phi-3-mini-4k-instruct-IQ2_M.gguf", "qwen2e5K_3072x32x32x8192x32064_h96_IQ3S_IQ3E_IQ2",
     "qwen2e5큰 K 3072 32 32 8192 32064 --헤드 96 --RoPE 96 --IQ3S --IQ3S낱말 --IQ2"),
    ("phi3-mini-IQ2_XS", "구조회귀/Phi-3-mini-4k-instruct-IQ2_XS.gguf", "qwen2e5K_3072x32x32x8192x32064_h96_Q2K_Q2E_IQ2",
     "qwen2e5큰 K 3072 32 32 8192 32064 --헤드 96 --RoPE 96 --Q2K --Q2K낱말 --IQ2"),
    ("phi3-mini-IQ2_XXS", "구조회귀/Phi-3-mini-4k-instruct-IQ2_XXS.gguf", "qwen2e5K_3072x32x32x8192x32064_h96_Q2K_Q2E_IQ2_IQ2XX",
     "qwen2e5큰 K 3072 32 32 8192 32064 --헤드 96 --RoPE 96 --Q2K --Q2K낱말 --IQ2 --IQ2XX"),
    ("phi4-IQ2_XS", "구조회귀/phi-4-IQ2_XS.gguf", "qwen2e5K_5120x40x10x17920x100352_Q2K_Q2E_IQ2",
     "qwen2e5큰 K 5120 40 10 17920 100352 --Q2K --Q2K낱말 --IQ2"),
    ("phi3-mini-IQ4_NL", "구조회귀/Phi-3-mini-4k-instruct-IQ4_NL.gguf", "qwen2e5K_3072x32x32x8192x32064_h96_IQ4NL_IQ4E",
     "qwen2e5큰 K 3072 32 32 8192 32064 --헤드 96 --RoPE 96 --IQ4NL --IQ4NL낱말"),
    ("phi4-Q4_1", "구조회귀/phi-4-Q4_1.gguf", "qwen2e5K_5120x40x10x17920x100352_Q41",
     "qwen2e5큰 K 5120 40 10 17920 100352 --Q41"),
    ("phi4-Q41down", "구조회귀/phi-4-Q4_0.gguf", "qwen2e5Q4_5120x40x10x17920x100352_K_Q41down",
     "qwen2e5큰 Q4_0 5120 40 10 17920 100352 --K낱말 --Q41down"),
    ("phi4-Q8V-Q2", "구조회귀/phi-4-Q2_K_L.gguf", "qwen2e5K_5120x40x10x17920x100352_Q8V_Q2K",
     "qwen2e5큰 K 5120 40 10 17920 100352 --Q8낱말 --Q2K"),
    ("phi4-Q8V-Q3", "구조회귀/phi-4-Q3_K_XL.gguf", "qwen2e5K_5120x40x10x17920x100352_Q8V",
     "qwen2e5큰 K 5120 40 10 17920 100352 --Q8낱말"),
    ("phi4-Q8V", "구조회귀/phi-4-Q4_K_L.gguf", "qwen2e5K_5120x40x10x17920x100352_Q8V",
     "qwen2e5큰 K 5120 40 10 17920 100352 --Q8낱말"),
    ("phi4-IQ4", "구조회귀/phi-4-IQ4_XS.gguf", "qwen2e5KI_5120x40x10x17920x100352",
     "qwen2e5큰 KI 5120 40 10 17920 100352"),
    ("phi3-mini-IQ3", "구조회귀/Phi-3-mini-4k-instruct-IQ3_M.gguf", "qwen2e5K_3072x32x32x8192x32064_h96_IQ3S_IQ3E",
     "qwen2e5큰 K 3072 32 32 8192 32064 --헤드 96 --RoPE 96 --IQ3S --IQ3S낱말"),
    ("phi3-mini-Q2", "구조회귀/Phi-3-mini-4k-instruct-Q2_K.gguf", "qwen2e5K_3072x32x32x8192x32064_h96_Q2K_Q2E",
     "qwen2e5큰 K 3072 32 32 8192 32064 --헤드 96 --RoPE 96 --Q2K --Q2K낱말"),
    ("phi4-IQ3", "구조회귀/phi-4-IQ3_M.gguf", "qwen2e5K_5120x40x10x17920x100352_IQ3S_IQ3E",
     "qwen2e5큰 K 5120 40 10 17920 100352 --IQ3S --IQ3S낱말"),
    ("phi4-Q2", "구조회귀/phi-4-Q2_K.gguf", "qwen2e5K_5120x40x10x17920x100352_Q2K_Q2E",
     "qwen2e5큰 K 5120 40 10 17920 100352 --Q2K --Q2K낱말"),
    ("qwen2-h64-Q8-정밀", "v1/models/qwen2.5-0.5b-instruct-q8_0.gguf", "qwen2Q8_896x14x2x4864x151936_h64_먼",
     "qwen2큰 Q8_0 896 14 2 4864 151936 --먼 --헤드 64 --RoPE 64"),
    ("qwen2-h64-Q8-빠른", "v1/models/qwen2.5-0.5b-instruct-q8_0.gguf", "qwen2Q8_896x14x2x4864x151936_h64_빠른",
     "qwen2큰 Q8_0 896 14 2 4864 151936 --빠른 --헤드 64 --RoPE 64"),
    ("qwen2-h64-W16-정밀", "v12/gen/qwen2.5-0.5b-F16.gguf", "qwen2W16_896x14x2x4864x151936_h64_먼",
     "qwen2큰 W16 896 14 2 4864 151936 --먼 --헤드 64 --RoPE 64"),
    ("qwen2-Q8-정밀", "v12/models/qwen2.5-1.5b-instruct-q8_0.gguf", "qwen2Q8_1536x12x2x8960x151936_먼",
     "qwen2큰 Q8_0 1536 12 2 8960 151936 --먼"),
    ("qwen2-K-F2", "f2/models/Qwen2.5-7B-Instruct-Q4_K_M.gguf", "qwen2K_3584x28x4x18944x152064_빠른_F2_KV8",
     "qwen2큰 K 3584 28 4 18944 152064 --빠른 --F2"),
    ("qwen3-Q8-정밀", "v12/models/Qwen3-0.6B-Q8_0.gguf", "qwen3Q8_1024x16x8x3072x151936_먼",
     "qwen3큰 Q8_0 1024 16 8 3072 151936 --먼"),
    ("qwen3-K-빠른", "v1/models/Qwen3-0.6B-Q4_K_M-rq.gguf", "qwen3K_1024x16x8x3072x151936_빠른",
     "qwen3큰 K 1024 16 8 3072 151936 --빠른"),
    ("qwen3-KI-정밀", "v1/models/Qwen3-0.6B-IQ4_XS-rq.gguf", "qwen3KI_1024x16x8x3072x151936_먼",
     "qwen3큰 KI 1024 16 8 3072 151936 --먼"),
    ("llama-Q8-정밀", "모델/Llama-3.2-3B-Instruct-Q8_0.gguf", "llamaQ8_3072x24x8x8192x128256_먼",
     "llama큰 Q8_0 3072 24 8 8192 128256 --먼"),
    ("llama-K-F2", "v12/models/hyperclovax-seed-text-instruct-1.5b-q4_k_m.gguf", "llamaK_2048x16x8x7168x110592_빠른_F2_KV8",
     "llama큰 K 2048 16 8 7168 110592 --빠른 --F2"),
    ("llamae6-K-정밀", "v12/models/MiniCPM5-2B-Q4_K_M.gguf", "llamae6K_2048x16x2x6144x130560_먼",
     "llamae6큰 K 2048 16 2 6144 130560 --먼"),
    ("qwen35-9B-IQ3", "구조회귀/Ingot-II-Affine-9B.gguf", "qwen35KI_4096x16x4x12288x248320_GU_QKV_IQ3S_IQ3X_Q2E",
     "qwen35큰 KI 4096 16 4 12288 248320 --분리GU --분리QKV --IQ3S --IQ3X --Q2K --Q2K낱말"),
    ("qwen35-9B-IQ3-I", "구조회귀/Ingot-I-Affine-9B.gguf", "qwen35KI_4096x16x4x12288x248320_GU_QKV_IQ3S_IQ3X_XE",
     "qwen35큰 KI 4096 16 4 12288 248320 --분리GU --분리QKV --IQ3S --IQ3X --IQ3X낱말"),
    ("qwen35-9B-IQ3-III", "구조회귀/Ingot-III-Affine-9B.gguf", "qwen35KI_4096x16x4x12288x248320_GU_QKV_IQ3S_IQ3X_XE",
     "qwen35큰 KI 4096 16 4 12288 248320 --분리GU --분리QKV --IQ3S --IQ3X --IQ3X낱말"),
    ("qwen35-27B-IQ2-mix", "구조회귀/Underdog-Saluki-27B-1.0-IQ2-mix.gguf", "qwen35KI_5120x24x4x17408x248320_GU_IQ1M_IQ2_IQ3_Q2K",
     "qwen35큰 KI 5120 24 4 17408 248320 --분리GU --IQ1 --IQ1M낱말 --IQ2 --IQ2XX --IQ3S --IQ3X --Q2K"),
    ("qwen35-Q8", "v12/models/Qwen3.5-0.8B-Q8_0.gguf", "qwen35Q8_1024x8x2x3584x248320",
     "qwen35큰 Q8_0 1024 8 2 3584 248320"),
    ("qwen35-K", "v12/models/Qwen3.5-4B-Q4_K_M.gguf", "qwen35K_2560x16x4x9216x248320",
     "qwen35큰 K 2560 16 4 9216 248320"),
    ("qwen3moe-작은", "구조회귀/q3moe-1.gguf", "qwen3moeKW16_2048x32x4x768x151936_MoEK",
     "qwen3큰 K 2048 32 4 768 151936 --W16 --MoE K"),
    ("qwen3moe-iq4", "Qwen3-30B-A3B-IQ4_XS.gguf", "qwen3moeKIW16_2048x32x4x768x151936_MoEKI",
     "qwen3큰 KI 2048 32 4 768 151936 --W16 --MoE KI"),
    ("qwen35moe-작은", "구조회귀/작은MoE.gguf", "qwen35moeQ8_2048x16x2x512x248320_MoEKN",
     "qwen35큰 Q8_0 2048 16 2 512 248320 --MoE K --W16 --K낱말"),
    ("qwen35-Q8-빠른", "v12/models/Qwen3.5-0.8B-Q8_0.gguf", "qwen35Q8_1024x8x2x3584x248320_빠른",
     "qwen35큰 Q8_0 1024 8 2 3584 248320 --빠른"),
    ("qwen35-K-빠른", "v12/models/Qwen3.5-4B-Q4_K_M.gguf", "qwen35K_2560x16x4x9216x248320_빠른",
     "qwen35큰 K 2560 16 4 9216 248320 --빠른"),
    ("qwen35moe-작은-빠른", "구조회귀/작은MoE.gguf", "qwen35moeQ8_2048x16x2x512x248320_MoEKN_빠른",
     "qwen35큰 Q8_0 2048 16 2 512 248320 --MoE K --W16 --K낱말 --빠른"),
    # Qwen3.8-27B 의 모양(v 헤드 48) · MTP 층(nextn) — 시험/합성35.py 로 실제 파일의 머리(bartowski · lmstudio 의 Q4_K_M — 앞 16 MB)에서 만든
    # 층 4 + MTP 의 합성 파일(값은 무작위)
    ("qwen35-27b-Q8-합성", "q38/syn/q38-27b-q8-mtp.gguf", "qwen35Q8_5120x24x4x17408x248320",
     "qwen35큰 Q8_0 5120 24 4 17408 248320"),
    # 시험/합성35.py --층 4 --gate Q4_K --up Q4_K에 --q · --k · --v를 지정한 네 번째 층.
    ("qwen35-q8-k4-v6", "구조회귀/q38-mixqkv.gguf", "qwen35K_5120x24x4x17408x248320_QKV",
     "qwen35큰 K 5120 24 4 17408 248320 --분리QKV"),
    ("qwen35-q4-k8-v8", "구조회귀/q38-kv8.gguf", "qwen35K_5120x24x4x17408x248320_QKV",
     "qwen35큰 K 5120 24 4 17408 248320 --분리QKV"),
    ("qwen35moe-iq3x-S", "구조회귀/Qwen3.5-35B-A3B-Q3_K_S.gguf",
     "qwen35moeKIW16_2048x16x2x512x248320_MoEIQ3XK", "qwen35큰 KI 2048 16 2 512 248320 --W16 --MoE IQ3XK"),
    ("qwen35moe-iq3x-M", "구조회귀/Qwen3.5-35B-A3B-Q3_K_M.gguf",
     "qwen35moeKIW16_2048x16x2x512x248320_MoEIQ3XK", "qwen35큰 KI 2048 16 2 512 248320 --W16 --MoE IQ3XK"),
    ("qwen35moe-iq3x-XL", "구조회귀/Qwen3.5-35B-A3B-UD-Q3_K_XL.gguf",
     "qwen35moeKIW16_2048x16x2x512x248320_MoEIQ3XK_Q8V", "qwen35큰 KI 2048 16 2 512 248320 --W16 --MoE IQ3XK --Q8낱말"),
    ("qwen36moe-iq3x-S", "구조회귀/Qwen3.6-35B-A3B-UD-Q3_K_S.gguf",
     "qwen35moeKIW16_2048x16x2x512x248320_MoEIQ3XK", "qwen35큰 KI 2048 16 2 512 248320 --W16 --MoE IQ3XK"),
    ("qwen36moe-iq3x-M", "구조회귀/Qwen3.6-35B-A3B-UD-Q3_K_M.gguf",
     "qwen35moeKIW16_2048x16x2x512x248320_MoEIQ3XK", "qwen35큰 KI 2048 16 2 512 248320 --W16 --MoE IQ3XK"),
    ("qwen36moe-iq3x-XL", "구조회귀/Qwen3.6-35B-A3B-UD-Q3_K_XL.gguf",
     "qwen35moeKIW16_2048x16x2x512x248320_MoEIQ3XK_Q8V", "qwen35큰 KI 2048 16 2 512 248320 --W16 --MoE IQ3XK --Q8낱말"),
    ("qwen35moe-ud-IQ2_M", "구조회귀/Qwen3.5-35B-A3B-UD-IQ2_M.gguf",
     "qwen35moeKIW16_2048x16x2x512x248320_MoEIQ2X", "qwen35큰 KI 2048 16 2 512 248320 --W16 --MoE IQ2X"),
    ("qwen35moe-ud-IQ2_XXS", "구조회귀/Qwen3.5-35B-A3B-UD-IQ2_XXS.gguf",
     "qwen35moeKIW16_2048x16x2x512x248320_MoEIQ2X", "qwen35큰 KI 2048 16 2 512 248320 --W16 --MoE IQ2X"),
    ("qwen35moe-ud-Q2_K_XL", "구조회귀/Qwen3.5-35B-A3B-UD-Q2_K_XL.gguf",
     "qwen35moeKIW16_2048x16x2x512x248320_MoEIQ2X", "qwen35큰 KI 2048 16 2 512 248320 --W16 --MoE IQ2X"),
    ("qwen36moe-ud-IQ2_M", "구조회귀/Qwen3.6-35B-A3B-UD-IQ2_M.gguf",
     "qwen35moeKIW16_2048x16x2x512x248320_MoEIQ2X", "qwen35큰 KI 2048 16 2 512 248320 --W16 --MoE IQ2X"),
    ("qwen36moe-ud-IQ2_XXS", "구조회귀/Qwen3.6-35B-A3B-UD-IQ2_XXS.gguf",
     "qwen35moeKIW16_2048x16x2x512x248320_MoEIQ2X", "qwen35큰 KI 2048 16 2 512 248320 --W16 --MoE IQ2X"),
    ("qwen36moe-ud-Q2_K_XL", "구조회귀/Qwen3.6-35B-A3B-UD-Q2_K_XL.gguf",
     "qwen35moeKIW16_2048x16x2x512x248320_MoEIQ2X", "qwen35큰 KI 2048 16 2 512 248320 --W16 --MoE IQ2X"),
    ("qwen36moe-ud-IQ1_M", "구조회귀/Qwen3.6-35B-A3B-UD-IQ1_M.gguf",
     "qwen35moeKIW16_2048x16x2x512x248320_MoEIQ2X", "qwen35큰 KI 2048 16 2 512 248320 --W16 --MoE IQ2X"),
    ("qwen35moe-UD-IQ4-NL", "구조회귀/Qwen3.6-35B-A3B-UD-IQ4_NL.gguf",
     "qwen35moeKW16_2048x16x2x512x248320_MoEIQ34K_Q8V", "qwen35큰 K 2048 16 2 512 248320 --W16 --MoE IQ34K --Q8낱말"),
    ("qwen35moe-UD-IQ4-NL-XL", "구조회귀/Qwen3.6-35B-A3B-UD-IQ4_NL_XL.gguf",
     "qwen35moeKW16_2048x16x2x512x248320_MoEIQ34K_Q8V", "qwen35큰 K 2048 16 2 512 248320 --W16 --MoE IQ34K --Q8낱말"),
    ("qwen35moe-UD-IQ3-S", "구조회귀/Qwen3.6-35B-A3B-UD-IQ3_S.gguf",
     "qwen35moeKIW16_2048x16x2x512x248320_MoEIQ23", "qwen35큰 KI 2048 16 2 512 248320 --W16 --MoE IQ23"),
    ("qwen35moe-UD-IQ3-XXS", "구조회귀/Qwen3.6-35B-A3B-UD-IQ3_XXS.gguf",
     "qwen35moeKIW16_2048x16x2x512x248320_MoEIQ23", "qwen35큰 KI 2048 16 2 512 248320 --W16 --MoE IQ23"),
    ("qwen35moe-UD-IQ4-XS", "구조회귀/Qwen3.6-35B-A3B-UD-IQ4_XS.gguf",
     "qwen35moeKIW16_2048x16x2x512x248320_MoEIQ3K_Q8V", "qwen35큰 KI 2048 16 2 512 248320 --W16 --MoE IQ3K --Q8낱말"),
    ("qwen35moe-MXFP4", "구조회귀/Qwen3.6-35B-A3B-MXFP4_MOE.gguf",
     "qwen35moeKW16_2048x16x2x512x248320_MoEMXK_Q8V", "qwen35큰 K 2048 16 2 512 248320 --W16 --MoE MXK --Q8낱말"),
    ("qwen35moe-IQ4-XS", "구조회귀/Qwen_Qwen3.6-35B-A3B-IQ4_XS.gguf",
     "qwen35moeKIW16_2048x16x2x512x248320_MoEKI_QKV", "qwen35큰 KI 2048 16 2 512 248320 --W16 --MoE KI --분리QKV"),
    ("qwen35moe-q4-l", "구조회귀/Qwen_Qwen3.6-35B-A3B-Q4_K_L.gguf",
     "qwen35moeKW16_2048x16x2x512x248320_MoEK_Q8V_QKV", "qwen35큰 K 2048 16 2 512 248320 --W16 --MoE K --Q8낱말 --분리QKV"),
    ("qwen35moe-q6-l", "구조회귀/Qwen_Qwen3.6-35B-A3B-Q6_K_L.gguf",
     "qwen35moeKW16_2048x16x2x512x248320_MoEK8_Q8V_QKV", "qwen35큰 K 2048 16 2 512 248320 --W16 --MoE K8 --Q8낱말 --분리QKV"),
    ("qwen35moe-ud-q4-xl", "구조회귀/Qwen3.5-35B-A3B-UD-Q4_K_XL.gguf",
     "qwen35moeQ8_2048x16x2x512x248320_MoEK", "qwen35큰 Q8_0 2048 16 2 512 248320 --MoE K --W16"),
    ("qwen35moe-ud-q5-xl", "구조회귀/Qwen3.5-35B-A3B-UD-Q5_K_XL.gguf",
     "qwen35moeQ8_2048x16x2x512x248320_MoEK8", "qwen35큰 Q8_0 2048 16 2 512 248320 --MoE K8 --W16"),
    ("qwen35moe-ud-q6-xl", "구조회귀/Qwen3.5-35B-A3B-UD-Q6_K_XL.gguf",
     "qwen35moeKW16_2048x16x2x512x248320_MoEK8_Q8V", "qwen35큰 K 2048 16 2 512 248320 --W16 --MoE K8 --Q8낱말"),
    ("qwen36moe-ud-q4-xl", "구조회귀/Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf",
     "qwen35moeQ8_2048x16x2x512x248320_MoEK", "qwen35큰 Q8_0 2048 16 2 512 248320 --MoE K --W16"),
    ("qwen36moe-ud-q5-xl", "구조회귀/Qwen3.6-35B-A3B-UD-Q5_K_XL.gguf",
     "qwen35moeQ8_2048x16x2x512x248320_MoEK8", "qwen35큰 Q8_0 2048 16 2 512 248320 --MoE K8 --W16"),
    ("qwen36moe-ud-q6-xl", "구조회귀/Qwen3.6-35B-A3B-UD-Q6_K_XL.gguf",
     "qwen35moeQ8_2048x16x2x512x248320_MoEK8", "qwen35큰 Q8_0 2048 16 2 512 248320 --MoE K8 --W16"),
    ("qwen35moe-ud-q8-xl", "구조회귀/Qwen3.6-35B-A3B-UD-Q8_K_XL.gguf", "qwen35moeKW16_2048x16x2x512x248320_MoEW8_Q8V",
     "qwen35큰 K 2048 16 2 512 248320 --W16 --MoE W8 --Q8낱말"),
    ("qwen35moe-q8-p-20", "구조회귀/m35w8.gguf", "qwen35moeKW16_2048x16x2x512x248320_MoEW8_Q8V",
     "qwen35큰 K 2048 16 2 512 248320 --W16 --MoE W8 --Q8낱말"),
    ("qwen35moe-ud-q5", "구조회귀/Qwen3.6-35B-A3B-UD-Q5_K_M.gguf", "qwen35moeQ8_2048x16x2x512x248320_MoEK8",
     "qwen35큰 Q8_0 2048 16 2 512 248320 --MoE K8 --W16"),
    ("qwen35moe-q5-p", "구조회귀/Qwen3.6-35B-A3B-Uncensored-HauhauCS-Aggressive-Q5_K_P.gguf", "qwen35moeKW16_2048x16x2x512x248320_MoEK8",
     "qwen35큰 K 2048 16 2 512 248320 --W16 --MoE K8"),
    ("qwen35moe-q8-k8-v4", "구조회귀/moe-qk8.gguf", "qwen35moeKW16_2048x16x2x512x248320_MoEK_QKV",
     "qwen35큰 K 2048 16 2 512 248320 --W16 --MoE K --분리QKV"),
    ("qwen35moe-공유-Q8V", "구조회귀/moe-q8v4.gguf", "qwen35moeKW16_2048x16x2x512x248320_MoEK_Q8V",
     "qwen35큰 K 2048 16 2 512 248320 --W16 --MoE K --Q8낱말"),
    ("qwen35-27b-Q8-P", "구조회귀/Qwen3.8-27B-Uncensored-HauhauCS-Aggressive-Q8_K_P.gguf",
     "qwen35KW16_5120x24x4x17408x248320_Q8V", "qwen35큰 K 5120 24 4 17408 248320 --W16 --Q8낱말"),
    ("qwen35-08B-Q4-L", "구조회귀/Qwen_Qwen3.5-0.8B-Q4_K_L.gguf", "qwen35KW16_1024x8x2x3584x248320_Q8V",
     "qwen35큰 K 1024 8 2 3584 248320 --W16 --Q8낱말"),
    ("qwen35-2B-Q4-L", "구조회귀/Qwen_Qwen3.5-2B-Q4_K_L.gguf", "qwen35KW16_2048x8x2x6144x248320_Q8V",
     "qwen35큰 K 2048 8 2 6144 248320 --W16 --Q8낱말"),
    ("qwen35-공유-Q8V", "구조회귀/q38-q8v.gguf", "qwen35K_5120x24x4x17408x248320_Q8V",
     "qwen35큰 K 5120 24 4 17408 248320 --Q8낱말"),
    ("qwen35-27b-K-합성", "q38/syn/q38-27b-k-mtp.gguf", "qwen35K_5120x24x4x17408x248320",
     "qwen35큰 K 5120 24 4 17408 248320"),
    # 행렬마다 형식이 섞인 k-양자화 파일 — ggml-org 머리(어텐션 · GDN 투영 Q8_0 → 고전 판), lmstudio 머리(k-양자화 β · α · MTP 층), 형식 원본
    ("qwen35-27b-ggml-합성", "q38/syn/q38-27b-ggml-원본.gguf", "qwen35K_5120x24x4x17408x248320",
     "qwen35큰 K 5120 24 4 17408 248320"),
    ("qwen35-27b-ggml-합성-빠른", "q38/syn/q38-27b-ggml-원본.gguf", "qwen35K_5120x24x4x17408x248320_빠른",
     "qwen35큰 K 5120 24 4 17408 248320 --빠른"),
    ("qwen35-27b-lms-합성", "q38/syn/q38-27b-lms-원본.gguf", "qwen35K_5120x24x4x17408x248320",
     "qwen35큰 K 5120 24 4 17408 248320"),
    ("qwen35-27b-lms-합성-빠른", "q38/syn/q38-27b-lms-원본.gguf", "qwen35K_5120x24x4x17408x248320_빠른",
     "qwen35큰 K 5120 24 4 17408 248320 --빠른"),
    # Qwen2.5 0.5B — 공유 Q8_0 표와 Q5_0 · Q5_1 · Q4_0 층.
    ("qwen2-05-k", "Qwen2.5-0.5B-Instruct-Q4_K_M.gguf", "qwen2Q8_896x14x2x4864x151936_h64_Kdown",
     "qwen2큰 Q8_0 896 14 2 4864 151936 --헤드 64 --RoPE 64 --Kdown"),
    ("qwen2-05-q2k", "Qwen2.5-0.5B-Instruct-Q2_K.gguf", "qwen2Q8_896x14x2x4864x151936_h64_Kdown_Q51",
     "qwen2큰 Q8_0 896 14 2 4864 151936 --헤드 64 --RoPE 64 --Kdown --Q51"),
    ("qwen2-05-iq4nl", "Qwen2.5-0.5B-Instruct-Q3_K_M.gguf", "qwen2Q8_896x14x2x4864x151936_h64_Kdown_Q51",
     "qwen2큰 Q8_0 896 14 2 4864 151936 --헤드 64 --RoPE 64 --Kdown --Q51"),
    ("qwen2-05-m", "Qwen2.5-0.5B-Instruct-Q5_K_M.gguf", "qwen2Q8_896x14x2x4864x151936_h64_Kdown_Q51",
     "qwen2큰 Q8_0 896 14 2 4864 151936 --헤드 64 --RoPE 64 --Kdown --Q51"),
    ("qwen2-05-d", "Qwen2.5-0.5B-Instruct-Q4_0.gguf", "qwen2Q8_896x14x2x4864x151936_h64_Q41down",
     "qwen2큰 Q8_0 896 14 2 4864 151936 --헤드 64 --RoPE 64 --Q41down"),
    # Q4_1 down과 공유 Q6_K 출력 — 표준 Q4_0 실파일.
    ("qwen2-15-Q3K", "Qwen2.5-1.5B-Instruct-Q3_K_M.gguf", "qwen2K_1536x12x2x8960x151936",
     "qwen2큰 K 1536 12 2 8960 151936"),
    ("llama-1-Q3K", "Llama-3.2-1B-Instruct-Q3_K_M.gguf", "llamaK_2048x32x8x8192x128256_h64",
     "llama큰 K 2048 32 8 8192 128256 --헤드 64 --RoPE 64"),
    ("q215-iq3xs", "Qwen2.5-1.5B-Instruct-IQ3_XS.gguf", "qwen2K_1536x12x2x8960x151936_IQ3S_IQ3X",
     "qwen2큰 K 1536 12 2 8960 151936 --IQ3S --IQ3X"),
    ("q205-iq3xs", "Qwen2.5-0.5B-Instruct-IQ3_XS.gguf", "qwen2Q8_896x14x2x4864x151936_h64_Kdown_Q51_IQ3down",
     "qwen2큰 Q8_0 896 14 2 4864 151936 --헤드 64 --RoPE 64 --Kdown --Q51 --IQ3down"),
    ("q306-iq3xs", "Qwen_Qwen3-0.6B-IQ3_XS.gguf", "qwen3K_1024x16x8x3072x151936_IQ3S_IQ3E_IQ3X",
     "qwen3큰 K 1024 16 8 3072 151936 --IQ3S --IQ3S낱말 --IQ3X"),
    ("q306-iq3xxs", "Qwen_Qwen3-0.6B-IQ3_XXS.gguf", "qwen3K_1024x16x8x3072x151936_IQ3S_IQ3E_IQ3X_IQ2",
     "qwen3큰 K 1024 16 8 3072 151936 --IQ3S --IQ3S낱말 --IQ3X --IQ2"),
    ("q306-iq2m", "Qwen_Qwen3-0.6B-IQ2_M.gguf", "qwen3K_1024x16x8x3072x151936_IQ3S_IQ3E_IQ2",
     "qwen3큰 K 1024 16 8 3072 151936 --IQ3S --IQ3S낱말 --IQ2"),
    ("q215-iq2m", "Qwen2.5-1.5B-Instruct-IQ2_M.gguf", "qwen2K_1536x12x2x8960x151936_IQ3S_IQ2",
     "qwen2큰 K 1536 12 2 8960 151936 --IQ3S --IQ2"),
    ("q205-iq2m", "Qwen2.5-0.5B-Instruct-IQ2_M.gguf", "qwen2Q8_896x14x2x4864x151936_h64_Kdown_Q51_IQ3down_IQ2",
     "qwen2큰 Q8_0 896 14 2 4864 151936 --헤드 64 --RoPE 64 --Kdown --Q51 --IQ3down --IQ2"),
    ("q306-udq2", "Qwen3-0.6B-UD-Q2_K_XL.gguf", "qwen3KI_1024x16x8x3072x151936_IQ3S_IQ3X_IQ2_Q2K",
     "qwen3큰 KI 1024 16 8 3072 151936 --IQ3S --IQ3X --IQ2 --Q2K"),
    ("q306-udiq3", "Qwen3-0.6B-UD-IQ3_XXS.gguf", "qwen3KI_1024x16x8x3072x151936_IQ3S_IQ3X_IQ2",
     "qwen3큰 KI 1024 16 8 3072 151936 --IQ3S --IQ3X --IQ2"),
    ("q306-udq3", "Qwen3-0.6B-UD-Q3_K_XL.gguf", "qwen3KI_1024x16x8x3072x151936_IQ3S_IQ3X",
     "qwen3큰 KI 1024 16 8 3072 151936 --IQ3S --IQ3X"),
    ("q306-udiq2", "Qwen3-0.6B-UD-IQ2_M.gguf", "qwen3KI_1024x16x8x3072x151936_IQ3S_IQ3X_IQ2",
     "qwen3큰 KI 1024 16 8 3072 151936 --IQ3S --IQ3X --IQ2"),
    ("llama1-udiq2", "Llama-3.2-1B-Instruct-UD-IQ2_M.gguf", "llamaKI_2048x32x8x8192x128256_h64_IQ3S_IQ3X_IQ2",
     "llama큰 KI 2048 32 8 8192 128256 --헤드 64 --RoPE 64 --IQ3S --IQ3X --IQ2"),
    ("q306-udiq2xxs", "Qwen3-0.6B-UD-IQ2_XXS.gguf", "qwen3K_1024x16x8x3072x151936_IQ3S_IQ3X_IQ2_IQ2XX",
     "qwen3큰 K 1024 16 8 3072 151936 --IQ3S --IQ3X --IQ2 --IQ2XX"),
    ("llama1-udiq2xxs", "Llama-3.2-1B-Instruct-UD-IQ2_XXS.gguf", "llamaK_2048x32x8x8192x128256_h64_IQ3S_IQ2_IQ2XX",
     "llama큰 K 2048 32 8 8192 128256 --헤드 64 --RoPE 64 --IQ3S --IQ2 --IQ2XX"),
    ("q306-iq4nl", "Qwen3-0.6B-IQ4_NL.gguf", "qwen3K_1024x16x8x3072x151936_IQ4NL",
     "qwen3큰 K 1024 16 8 3072 151936 --IQ4NL"),
    ("llama1-iq4nl", "Llama-3.2-1B-Instruct-IQ4_NL.gguf", "llamaK_2048x32x8x8192x128256_h64_IQ4NL",
     "llama큰 K 2048 32 8 8192 128256 --헤드 64 --RoPE 64 --IQ4NL"),
    ("q306-udiq1s", "Qwen3-0.6B-UD-IQ1_S.gguf", "qwen3K_1024x16x8x3072x151936_IQ3S_IQ3X_IQ2_IQ2XX_IQ1_Q2K",
     "qwen3큰 K 1024 16 8 3072 151936 --IQ3S --IQ3X --IQ2 --IQ2XX --IQ1 --Q2K"),
    ("llama1-udiq1s", "Llama-3.2-1B-Instruct-UD-IQ1_S.gguf", "llamaK_2048x32x8x8192x128256_h64_IQ3S_IQ2_IQ2XX_IQ1",
     "llama큰 K 2048 32 8 8192 128256 --헤드 64 --RoPE 64 --IQ3S --IQ2 --IQ2XX --IQ1"),
    ("q306-udiq1m", "Qwen3-0.6B-UD-IQ1_M.gguf", "qwen3K_1024x16x8x3072x151936_IQ3S_IQ3X_IQ2_IQ2XX_IQ1_Q2K",
     "qwen3큰 K 1024 16 8 3072 151936 --IQ3S --IQ3X --IQ2 --IQ2XX --IQ1 --Q2K"),
    ("llama1-udiq1m", "Llama-3.2-1B-Instruct-UD-IQ1_M.gguf", "llamaK_2048x32x8x8192x128256_h64_IQ3S_IQ2_IQ2XX_IQ1",
     "llama큰 K 2048 32 8 8192 128256 --헤드 64 --RoPE 64 --IQ3S --IQ2 --IQ2XX --IQ1"),
    ("q306-iq4nle", "Qwen_Qwen3-0.6B-IQ4_NL.gguf", "qwen3K_1024x16x8x3072x151936_IQ4NL_IQ4E",
     "qwen3큰 K 1024 16 8 3072 151936 --IQ4NL --IQ4NL낱말"),
    ("q215-iq3m", "Qwen2.5-1.5B-Instruct-IQ3_M.gguf", "qwen2K_1536x12x2x8960x151936_IQ3S",
     "qwen2큰 K 1536 12 2 8960 151936 --IQ3S"),
    ("llama1-iq3m", "Llama-3.2-1B-Instruct-IQ3_M.gguf", "llamaK_2048x32x8x8192x128256_h64_IQ3S",
     "llama큰 K 2048 32 8 8192 128256 --헤드 64 --RoPE 64 --IQ3S"),
    ("q306-iq3m", "Qwen_Qwen3-0.6B-IQ3_M.gguf", "qwen3K_1024x16x8x3072x151936_IQ3S_IQ3E",
     "qwen3큰 K 1024 16 8 3072 151936 --IQ3S --IQ3S낱말"),
    ("q2n15", "Qwen2.5-1.5B-Instruct-Q2_K.gguf", "qwen2K_1536x12x2x8960x151936_Q2K",
     "qwen2큰 K 1536 12 2 8960 151936 --Q2K"),
    ("q2nl", "Llama-3.2-1B-Instruct-Q2_K.gguf", "llamaK_2048x32x8x8192x128256_h64_Q2K",
     "llama큰 K 2048 32 8 8192 128256 --헤드 64 --RoPE 64 --Q2K"),
    ("q2ne", "Qwen_Qwen3-0.6B-Q2_K.gguf", "qwen3K_1024x16x8x3072x151936_Q2K_Q2E",
     "qwen3큰 K 1024 16 8 3072 151936 --Q2K --Q2K낱말"),
    ("q3-Q2K", "Qwen3-0.6B-Q2_K.gguf", "qwen3K_1024x16x8x3072x151936_Q2K",
     "qwen3큰 K 1024 16 8 3072 151936 --Q2K"),
    ("q3-Q3K", "Qwen3-0.6B-Q3_K_M.gguf", "qwen3K_1024x16x8x3072x151936",
     "qwen3큰 K 1024 16 8 3072 151936"),
    ("q3-Q41down", "Qwen3-0.6B-Q4_0.gguf", "qwen3Q4_1024x16x8x3072x151936_K_Q41down",
     "qwen3큰 Q4_0 1024 16 8 3072 151936 --K낱말 --Q41down"),
    ("q2-Q41down", "Qwen2.5-1.5B-Instruct-Q4_0.gguf", "qwen2Q4_1536x12x2x8960x151936_K_Q41down",
     "qwen2큰 Q4_0 1536 12 2 8960 151936 --K낱말 --Q41down"),
    ("ll-Q41down", "Llama-3.2-1B-Instruct-Q4_0.gguf", "llamaQ4_2048x32x8x8192x128256_h64_K_Q41down",
     "llama큰 Q4_0 2048 32 8 8192 128256 --헤드 64 --RoPE 64 --K낱말 --Q41down"),
    *[(f"granite-3.3-{크기}-{양자화}", f"granite-3.3-{크기}-instruct-{양자화}.gguf",
       f"granite{판}_{D}x32x8x{F}x49159" + ("_h64" if D == 2048 else ""),
       f"granite큰 {형식} {D} 32 8 {F} 49159" + (" --헤드 64 --RoPE 64" if D == 2048 else ""))
      for 크기, D, F in (("2b", 2048, 8192), ("8b", 4096, 12800))
      for 양자화, 판, 형식 in (("Q4_K_M", "K", "K"), ("Q8_0", "Q8", "Q8_0"))],
    *[(f"GPT-OSS-20B-{양자화}", f"gpt-oss-20b-{양자화}.gguf", "gptossQ8_2880x64x8x2880x201088_h64",
       "gpt-oss큰 Q8_0 2880 64 8 2880 201088 --헤드 64 --W16") for 양자화 in ("MXFP4", "Q8_0", "Q4_K_M")],
    *[(f"Spark-X{판}-4B-Q4_K_M", f"Spark-X{판}-4B-Q4_K_M.gguf",
       f"spark2_5K{꼬리}_2560x16x4x10240x131072_h256",
       f"spark2_5큰 K 2560 16 4 10240 131072{옵션} --헤드 256 --RoPE 256")
      for 판, 꼬리, 옵션 in (("2.5", "", ""), ("2.6", "W16", " --W16"))],
    ("LFM2.5-8B-A1B-Q4_K_M", "LFM2.5-8B-A1B-Q4_K_M.gguf", "lfm2moeKW16_2048x32x8x7168x128000_h64_MoEK",
     "lfm2moe큰 K 2048 32 8 7168 128000 --W16 --헤드 64 --RoPE 64 --MoE K"),
    ("LFM2.5-8B-A1B-Q8_0", "LFM2.5-8B-A1B-Q8_0.gguf", "lfm2moeQ8_2048x32x8x7168x128000_h64_MoEQ8",
     "lfm2moe큰 Q8_0 2048 32 8 7168 128000 --헤드 64 --RoPE 64 --MoE Q8_0 --W16"),
    *[(f"LFM3-1.7B-{양자화}", f"LFM3-1.7B-{양자화}.gguf", f"lfm3{판}_2048x16x4x7680x128000",
       f"lfm3큰 {형식} 2048 16 4 7680 128000")
      for 양자화, 판, 형식 in (("Q4_K_M", "K", "K"), ("Q8_0", "Q8", "Q8_0"))],
    # LFM2와 LFM2.5의 같은 크기는 생성 모듈을 공유하되 원본마다 회귀 결과를 남긴다.
    *[(f"{이름}-{양자화}", f"{이름}-{양자화}.gguf", f"lfm2{판}_{D}x{D//64}x8x{F}x{V}_h64",
       f"lfm2큰 {형식} {D} {D//64} 8 {F} {V} --헤드 64 --RoPE 64")
      for 이름, D, F, V in (("LFM2-350M", 1024, 4608, 65536), ("LFM2-700M", 1536, 6912, 65536),
                          ("LFM2-1.2B", 2048, 8192, 65536), ("LFM2.5-350M", 1024, 4608, 65536),
                          ("LFM2.5-1.2B-Instruct", 2048, 8192, 65536), ("LiquidAI_LFM2.5-1.2B-Instruct", 2048, 8192, 65536),
                          ("LFM2.5-2.6B", 2048, 10752, 128000))
      for 양자화, 판, 형식 in (("Q4_K_M", "K", "K"), ("Q8_0", "Q8", "Q8_0"))],
    ("gemma2-2b-Q4_K_M", "gemma-2-2b-it-Q4_K_M.gguf", "gemma2K_2304x8x4x9216x256000",
     "gemma2큰 K 2304 8 4 9216 256000"),
    ("gemma2-2b-Q8_0", "gemma-2-2b-it-Q8_0.gguf", "gemma2Q8_2304x8x4x9216x256000",
     "gemma2큰 Q8_0 2304 8 4 9216 256000"),
    ("gemma2-9b-Q4_K_M", "gemma-2-9b-it-Q4_K_M.gguf", "gemma2K_3584x16x8x14336x256000",
     "gemma2큰 K 3584 16 8 14336 256000"),
    ("gemma2-9b-Q8_0", "gemma-2-9b-it-Q8_0.gguf", "gemma2Q8_3584x16x8x14336x256000",
     "gemma2큰 Q8_0 3584 16 8 14336 256000"),
    ("gemma4-작은-K", "구조회귀/작은젬마K.gguf", "gemma4K_3840x16x8x15360x262144",
     "gemma4큰 K 3840 16 8 15360 262144"),
    ("gemma4-작은-Q41", "구조회귀/작은젬마Q41.gguf", "gemma4Q4_3840x16x8x15360x262144_K41",
     "gemma4큰 Q4_0 3840 16 8 15360 262144 --K낱말 --Q41down"),
    ("gemma4-작은-QAT", "구조회귀/작은젬마QAT.gguf", "gemma4Q4_3840x16x8x15360x262144_K",
     "gemma4큰 Q4_0 3840 16 8 15360 262144 --K낱말"),
    ("gemma4-작은-Q8V", "구조회귀/작은젬마Q8V.gguf", "gemma4K_3840x16x8x15360x262144_Q8V",
     "gemma4큰 K 3840 16 8 15360 262144 --Q8낱말"),
    ("gemma4-작은-Q8", "구조회귀/작은젬마Q8.gguf", "gemma4Q8_3840x16x8x15360x262144",
     "gemma4큰 Q8_0 3840 16 8 15360 262144"),
    # Gemma 3 4B 의 층 0 … 5(윈도 층 다섯 · 전체 어텐션 층 하나 — 규칙 l mod 6 < 5)와, Q8_0 파일의 층 0 · 5 · 6(층마다의 배열) — 시험/작은젬마.py
    ("gemma3-작은-K", "구조회귀/작은gemma3K.gguf", "gemma3K_2560x8x4x10240x262208",
     "gemma3큰 K 2560 8 4 10240 262208"),
    ("gemma3-작은-Q8", "구조회귀/작은gemma3Q8.gguf", "gemma3Q8_2560x8x4x10240x262208",
     "gemma3큰 Q8_0 2560 8 4 10240 262208"),
    # Gemma 3 270M 의 실제 파일(291 MB) — 너비 640(256 의 배수가 아닌 Q8_0), 윈도 512, KV 헤드 하나
    ("gemma3-270m-Q8", "구조회귀/gemma-3-270m-it-Q8_0.gguf", "gemma3Q8_640x4x1x2048x262144",
     "gemma3큰 Q8_0 640 4 1 2048 262144"),
    # qkv · gate/up Q5_0 · Q5_1 · Q8_0, o · down 은 k-양자화.
    ("gemma3-270m-IQ4_XS", "구조회귀/gemma-3-270m-it-IQ4_XS.gguf", "gemma3Q8_640x4x1x2048x262144_KI",
     "gemma3큰 Q8_0 640 4 1 2048 262144 --KI낱말"),
    ("gemma3-270m-Q5_K_M", "구조회귀/gemma-3-270m-it-Q5_K_M.gguf", "gemma3Q8_640x4x1x2048x262144_K51",
     "gemma3큰 Q8_0 640 4 1 2048 262144 --K낱말"),
    ("gemma3-1b-Q5_K_M", "구조회귀/gemma-3-1b-it-Q5_K_M.gguf", "gemma3Q8_1152x4x1x6912x262144_K51",
     "gemma3큰 Q8_0 1152 4 1 6912 262144 --K낱말"),
    ("gemma3-1b-Q6_K", "구조회귀/gemma-3-1b-it-Q6_K.gguf", "gemma3Q8_1152x4x1x6912x262144_K",
     "gemma3큰 Q8_0 1152 4 1 6912 262144 --K낱말"),
    ("gemma3-270m-Q4_K_M", "구조회귀/gemma-3-270m-it-Q4_K_M.gguf", "gemma3Q8_640x4x1x2048x262144_K",
     "gemma3큰 Q8_0 640 4 1 2048 262144 --K낱말"),
    ("gemma3-270m-Q6_K", "구조회귀/gemma-3-270m-it-Q6_K.gguf", "gemma3Q8_640x4x1x2048x262144_K",
     "gemma3큰 Q8_0 640 4 1 2048 262144 --K낱말"),
    ("gemma3-1b-Q4_K_M", "구조회귀/gemma-3-1b-it-Q4_K_M.gguf", "gemma3Q8_1152x4x1x6912x262144_K",
     "gemma3큰 Q8_0 1152 4 1 6912 262144 --K낱말"),
    # 0.24.0 — 헤드 128 의 실행 경로(27B 와 같은 헤드 크기): 4B 의 층 0 … 5 를 헤드 128 로 읽는 파일(시험/작은젬마.py --헤드 128 — 헤드 16 · KV 8)
    ("gemma3-작은-h128", "구조회귀/작은gemma3K_h128.gguf", "gemma3K_2560x16x8x10240x262208_h128",
     "gemma3큰 K 2560 16 8 10240 262208 --헤드 128"),
    # 0.24.0 — 16비트 블록 가중치의 실행 경로(계약 1.3): 270M 의 Q8_0 을 풀어 F16 으로 적은 파일(시험/작은젬마.py --W16 F16 — 층 18 개 모두)
    ("gemma3-270m-F16", "구조회귀/gemma3-270m-F16.gguf", "gemma3W16_640x4x1x2048x262144",
     "gemma3큰 W16 640 4 1 2048 262144"),
    # BF16: Gemma 3 4B 의 층 0 · 5 · 6(k-양자화를 풀어 — 층마다의 배열)과 Gemma 4 12B 의 층 0 · 5 · 6(작은젬마K 에서 — 헤드 256 · 512)
    ("gemma3-작은-BF16", "구조회귀/작은gemma3BF16.gguf", "gemma3W16_2560x8x4x10240x262208",
     "gemma3큰 W16 2560 8 4 10240 262208"),
    ("gemma4-작은-BF16", "구조회귀/작은젬마BF16.gguf", "gemma4W16_3840x16x8x15360x262144",
     "gemma4큰 W16 3840 16 8 15360 262144"),
    # 0.24.0 의 24-5 — Gemma 4 E2B(층마다의 입력 · KV 공유 · 층마다 다른 FFN 폭): Q4_K_M 의 층 0 · 13 · 14 · 15 · 19(시험/작은젬마.py —
    # FFN 폭 6,144 의 층, 자기 KV 가 있는 마지막 윈도 층 · 전체 어텐션 층, 그 둘의 KV 를 보는 윈도 층 · 전체 어텐션 층(FFN 폭 12,288))
    ("gemma4-E2B-BF16", "구조회귀/작은젬마E2B-BF16.gguf", "gemma4W16_1536x8x1x12288x262144_ple",
     "gemma4큰 W16 1536 8 1 12288 262144 --층입력"),
    ("gemma4-E2B-QAT", "구조회귀/작은젬마E2B-QAT.gguf", "gemma4Q4_1536x8x1x12288x262144_K_ple",
     "gemma4큰 Q4_0 1536 8 1 12288 262144 --K낱말 --W16 --층입력"),
    ("gemma4-E2B-Q8", "구조회귀/작은젬마E2B-Q8.gguf", "gemma4Q8_1536x8x1x12288x262144_ple",
     "gemma4큰 Q8_0 1536 8 1 12288 262144 --W16 --층입력"),
    ("gemma4-E2B-작은", "구조회귀/작은젬마E2B.gguf", "gemma4KW16_1536x8x1x12288x262144_ple",
     "gemma4큰 K 1536 8 1 12288 262144 --W16 --층입력"),
    # E4B: Q4_K_M 의 층 0 · 22 · 23 · 24 · 29(KV 헤드 둘 · FFN 폭이 모든 층에서 같다 — 자기 KV 가 있는 마지막 두 층과 그 KV 를 보는 두 층)
    ("gemma4-E4B-Q8", "구조회귀/작은젬마E4B-Q8.gguf", "gemma4Q8_2560x8x2x10240x262144_ple",
     "gemma4큰 Q8_0 2560 8 2 10240 262144 --W16 --층입력"),
    ("gemma4-E4B-작은", "구조회귀/작은젬마E4B.gguf", "gemma4KW16_2560x8x2x10240x262144_ple",
     "gemma4큰 K 2560 8 2 10240 262144 --W16 --층입력"),
    # Unsloth BF16 두 조각을 합친 파일. 전문가의 gate/up과 down도 16비트 블록이다.
    ("g26-iq34tiny", "g26-iq34tiny.gguf", "gemma4Q8_256x4x2x512x4096_MoEIQ34",
     "gemma4큰 Q8_0 256 4 2 512 4096 --MoE IQ34 --W16"),
    ("g26-mx51tiny", "g26-mx51tiny.gguf", "gemma4Q8_256x4x2x512x4096_MoEMX51",
     "gemma4큰 Q8_0 256 4 2 512 4096 --MoE MX51 --W16"),
    ("g26-iq34", "gemma-4-26B-A4B-it-UD-IQ4_NL.gguf", "gemma4Q8_2816x16x8x2112x262144_MoEIQ34",
     "gemma4큰 Q8_0 2816 16 8 2112 262144 --MoE IQ34 --W16"),
    ("g26-mx51", "gemma-4-26B-A4B-it-MXFP4_MOE.gguf", "gemma4Q8_2816x16x8x2112x262144_MoEMX51",
     "gemma4큰 Q8_0 2816 16 8 2112 262144 --MoE MX51 --W16"),
    ("gemma4-26B-W16", "gemma-4-26B-A4B-it-BF16.gguf", "gemma4W16_2816x16x8x2112x262144_MoEW16",
     "gemma4큰 W16 2816 16 8 2112 262144 --MoE W16"),
    # Google 26B-A4B QAT — 공유 Q6_K 낱말표, 일반층과 전문가 모두 Q4_0.
    ("gemma4-26B-QAT", "gemma-4-26B_q4_0-it.gguf", "gemma4Q4_2816x16x8x2112x262144_MoEQ4N",
     "gemma4큰 Q4_0 2816 16 8 2112 262144 --MoE Q4_0 --W16 --K낱말"),
    # Unsloth 26B-A4B Q8_0 전체 30층 — H100, 전문가 128개 모두 VRAM.
    ("gemma4-26B-Q8", "gemma-4-26B-A4B-it-Q8_0.gguf", "gemma4Q8_2816x16x8x2112x262144_MoEQ8",
     "gemma4큰 Q8_0 2816 16 8 2112 262144 --MoE Q8_0 --W16"),
    # 0.24.0 의 24-5 — Gemma 4 26B-A4B(MoE — dense 가지 + 전문가 128 개 가운데 8 개): lmstudio-community 의 Q4_K_M 의 층 0 · 3 · 5(시험/작은젬마.py —
    # dense · 전문가의 down 이 Q8_0 인 층과 Q5_0 인 층, 윈도 층 둘 · 전체 어텐션 층 하나). 전문가는 모두 VRAM(1.67 GB)
    ("gemma4-26B-작은", "구조회귀/작은젬마26B.gguf", "gemma4KW16_2816x16x8x2112x262144_MoEK8",
     "gemma4큰 K 2816 16 8 2112 262144 --W16 --MoE K8"),
    ("deepseek2-작은", "구조회귀/작은deepseek2.gguf", "deepseek2KW16_2048x20x1x10240x154880_MLA768e5",
     "deepseek2큰 K 2048 20 1 10240 154880 --W16 --MoE K --MLA 768 --eps5"),
    ("deepseek2-작은-kanana", "구조회귀/작은kanana2.gguf", "deepseek2KW16_2048x32x1x6144x128256_MLA0K",
     "deepseek2큰 K 2048 32 1 6144 128256 --W16 --MoE K --MLA 0 --MLAK"),
]
도구들 = {"커널생성": "커널/커널생성.gl", "ptx-backend": "백엔드/PTX/PTX.gl", "시험_7B": "엔진/시험_7B.gl"}


def 해시(경로):
    h = hashlib.sha256()
    with open(경로, "rb") as f:
        for 덩이 in iter(lambda: f.read(1 << 20), b""):
            h.update(덩이)
    return h.hexdigest()


def 돌리기(명령, 기록, **kw):
    with open(기록, "wb") as f:
        r = subprocess.run(명령, stdout=f, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, **kw)
    return r.returncode, open(기록, "rb").read().decode("utf-8", "replace").strip().splitlines()[-3:]


def 빌드(글, bin폴더, 컴파일러=None):
    os.makedirs(bin폴더, exist_ok=True)
    env = dict(os.environ, GEUL_ROOT=글)
    컴 = 컴파일러 or os.path.join(글, "build", "self_컴파일러" + EXE)

    def 하나(항목):
        이름, 소스 = 항목
        rc, 끝 = 돌리기([컴, 소스, "-o", os.path.join(bin폴더, 이름 + EXE)], os.path.join(bin폴더, f"빌드_{이름}.txt"), cwd=ROOT, env=env)
        return 이름, rc, 끝
    with ThreadPoolExecutor(3) as ex:
        for 이름, rc, 끝 in ex.map(하나, 도구들.items()):
            if rc != 0:
                raise SystemExit(f"빌드 실패 {이름}: {끝}")


def 입력쓰기(경로, 어휘):
    """[최대길이][로짓행][경우 수], 경우마다 [p][n][잡기시작][토큰 p 개] — 8 바이트 정수. 토큰은 정한 씨앗의 무작위(어휘 앞 100,000 안)"""
    import random
    r = random.Random(20261024)
    상한 = min(어휘, 100000)
    경우 = [(40, 17, 0), (73, 17, 0), (1100, 17, 1000)]
    with open(경로, "wb") as f:
        f.write(struct.pack("<qqq", 4096, 128, len(경우)))
        for p, n, 잡기 in 경우:
            f.write(struct.pack("<qqq", p, n, 잡기))
            f.write(struct.pack(f"<{p}q", *[r.randrange(상한) for _ in range(p)]))


def 어휘수(gguf, 인자=None):
    """모델 파일의 어휘 수. numpy 가 없는 PC(계약/gguf읽기.py 를 쓸 수 없다)에서는 그 경우의 커널 생성기 인자의 어휘 수를 쓴다 — 모듈이 그
    어휘 수로 만들어지므로 같은 값이다"""
    try:
        sys.path.insert(0, os.path.join(ROOT, "계약"))
        import gguf읽기 as GR
    except ImportError:
        if 인자 is None:
            raise
        return int(인자.split()[6])
    g = GR.GGUF(gguf)
    return g.tensors["token_embd.weight"][1][1]


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser()
    p.add_argument("--모델", required=True, help="모델 파일의 바탕 폴더(경우의 경로가 그 아래)")
    p.add_argument("--작업", required=True, help="빌드 · 모듈 · 출력 폴더(SSD)")
    p.add_argument("--기준", required=True, help="기준 JSON — --쓰기 면 쓰고, 아니면 견준다")
    p.add_argument("--쓰기", action="store_true")
    p.add_argument("--경우", default="", help="쉼표로 가른 경우 이름(기본: 모두)")
    p.add_argument("--글", default=os.path.normpath(os.path.join(ROOT, "..", "geul-lang-v2")))
    p.add_argument("--compiler", default=None, help="글(geul) 컴파일러의 경로(기본: <--글>/build/self_컴파일러 — build-linux.sh 로 만든 bin/geulc 를 줄 수 있다)")
    p.add_argument("--ptx-target", dest="ptx_target", default=None, choices=("sm_70", "sm_80"),
                   help="PTX 뒷단의 대상 — sm_70 이면 계산 능력 7.0(V100 …)의 모듈로 돌린다. 요약(로짓 · KV 해시)은 대상과 무관하게 같아야 한다")
    a = p.parse_args()
    고른 = [x for x in 경우들 if not a.경우 or x[0] in a.경우.split(",")]
    작업 = os.path.abspath(a.작업)
    bin폴더 = os.path.join(작업, "bin")
    빌드(os.path.abspath(a.글), bin폴더, a.compiler)
    print(f"빌드: {' · '.join(f'{k} {해시(os.path.join(bin폴더, k + EXE))[:12]}' for k in 도구들)}", flush=True)

    def 모듈(경우):
        이름, gguf, 모듈이름, 인자 = 경우
        d = os.path.join(작업, 이름)
        os.makedirs(d, exist_ok=True)
        gl, ptx = os.path.join(d, 모듈이름 + ".gl"), os.path.join(d, 모듈이름 + ".ptx")
        args = 인자.split()
        i = next((k for k, x in enumerate(args) if x.startswith("--")), len(args))
        rc, 끝 = 돌리기([os.path.join(bin폴더, "커널생성" + EXE)] + args[:i] + [gl] + args[i:], os.path.join(d, "생성.txt"))
        if rc != 0:
            return 이름, f"생성 실패: {끝}"
        대상 = ["--target", a.ptx_target] if a.ptx_target else []
        rc, 끝 = 돌리기([os.path.join(bin폴더, "ptx-backend" + EXE), gl, "-o", ptx] + 대상, os.path.join(d, "PTX.txt"))
        return 이름, None if rc == 0 else f"PTX 실패: {끝}"
    있는 = [x for x in 고른 if os.path.exists(os.path.join(a.모델, x[1]))]
    for x in 고른:
        if x not in 있는:
            print(f"건너뜀 {x[0]}: 모델 파일이 없다({x[1]})", flush=True)
    # 이번 실행에서만 같은 이름 · 생성 인자 · 대상을 묶는다. 입력, GPU 실행과 기준 비교는 파일마다 한다.
    대표 = {}
    for 항목 in 있는:
        대표.setdefault((항목[2], 항목[3], a.ptx_target), 항목)
    print(f"모듈 {len(대표)}개 생성 · 모델 시험 {len(있는)}개", flush=True)
    with ThreadPoolExecutor(4) as ex:
        모듈오류 = dict(ex.map(모듈, 대표.values()))
    결과 = {}
    for 이름, gguf, 모듈이름, 인자 in 있는:
        원본 = 대표[모듈이름, 인자, a.ptx_target][0]
        if 모듈오류[원본]:
            결과[이름] = {"오류": 모듈오류[원본]}
            print(f"{이름}: {모듈오류[원본]} (모듈 폴더 {원본})", flush=True)
            continue
        d = os.path.join(작업, 이름)
        os.makedirs(d, exist_ok=True)
        경로 = os.path.join(a.모델, gguf)
        입력 = os.path.join(d, "입력.bin")
        입력쓰기(입력, 어휘수(경로, 인자))
        출력 = os.path.join(d, "출력")
        os.makedirs(출력, exist_ok=True)
        if os.path.exists(os.path.join(출력, "요약.txt")):
            os.remove(os.path.join(출력, "요약.txt"))
        ptx = os.path.join(작업, 원본, 모듈이름 + ".ptx")
        rc, 끝 = 돌리기([sys.executable, "-I", "-X", "utf8", os.path.join(HERE, "GPU줄.py"), "실행", "--조용히", "--이름",
                         f"구조 회귀 — {이름}", "--", os.path.join(bin폴더, "시험_7B" + EXE), 경로, ptx, 입력, 출력],
                        os.path.join(d, "시험_7B.txt"))
        요약 = os.path.join(출력, "요약.txt")
        if rc != 0 or not os.path.exists(요약):
            결과[이름] = {"오류": f"시험_7B 종료 {rc}: {끝}"}
            print(f"{이름}: 시험_7B 종료 {rc} — {끝}", flush=True)
            continue
        with open(요약, encoding="utf-8") as f:
            글 = f.read()
        결과[이름] = {"모듈PTX": 해시(ptx), "요약": 글}
        print(f"{이름}: {'모두 같음 1' if '모두 같음 1' in 글 else '길끼리 다름!'} · 요약 {hashlib.sha256(글.encode()).hexdigest()[:12]}", flush=True)
    if a.쓰기:
        with open(a.기준, "w", encoding="utf-8", newline="\n") as f:
            json.dump(결과, f, ensure_ascii=False, indent=1)
        나쁜 = [k for k, v in 결과.items() if "오류" in v or "모두 같음 1" not in v["요약"]]
        print(f"구조 회귀: 기준을 적음 — 경우 {len(결과)} 개" + (f", 문제 {나쁜}" if 나쁜 else ""))
        return 1 if 나쁜 else 0
    with open(a.기준, encoding="utf-8") as f:
        기준 = json.load(f)
    다름 = []
    for 이름, v in 결과.items():
        b = 기준.get(이름)
        if b is None:
            print(f"{이름}: 기준에 없다")
            continue
        if "오류" in v or v.get("요약") != b.get("요약"):
            다름.append(이름)
            print(f"다름 {이름}: " + (v.get("오류") or "요약이 다르다"))
        elif v["모듈PTX"] != b.get("모듈PTX"):
            print(f"{이름}: 요약은 같고 모듈 PTX 가 다르다(커널 생성기가 바뀜)")
    print("구조 회귀: 모두 같음" if not 다름 else f"구조 회귀: 다름 {len(다름)} {다름}")
    return 1 if 다름 else 0


if __name__ == "__main__":
    sys.exit(main())
