#!/bin/bash
# BF16 행렬곱 B0(판단 기준: GeulPUv2 문서/BF16행렬곱.md — 측정 전에 올림): 텐서 코어 bf16 MMA 의 비트(MMA-Sim 의 Hopper 모델과) · 길 불변 · 천장.
#   1. 천장: 재기/H100/mmabench.py — bf16 mma.sync · wgmma(SM 마다 워프그룹 1 ~ 4), 견줄 것으로 s8 mma.sync · wgmma
#   2. 비트: 재기/H100/bf16비트.py gpu(손으로 쓴 PTX) → 모델(MMA-Sim 의 파이썬 소스를 올린 것 · vLLM 가상환경의 torch, CPU)
# 받는 것 없음(가지의 스크립트는 git, mmasim 은 이 PC 에서 올림). ~/geulpu-woo 안에서만. GPU 의 클럭 · 전력을 2 초마다 적는다.
set -u
W=~/geulpu-woo
O=$W/bf16b0
BR=perf/wgmma-epilogue-probe
PY=$W/vllm-venv/bin/python
mkdir -p $O
cd $W || exit 1
say() { echo "[$(date -u +%T)] $*"; }
gpu() { nvidia-smi --query-gpu=name,clocks.sm,power.draw,temperature.gpu --format=csv,noheader 2>&1 | head -1; }
say "== 시작 · $(gpu)"
nvidia-smi 2> /dev/null | grep -q "No running processes found" || { say "멈춤: GPU 를 쓰는 다른 프로세스가 있다"; nvidia-smi 2>&1 | tail -8; exit 2; }
pgrep -f '[s]erver-cuda' > /dev/null && { say "멈춤: GeulPU 서버가 돌고 있다"; exit 2; }
pgrep -f 'vllm-venv/bin/[v]llm serve' > /dev/null && { say "멈춤: vLLM 서버가 돌고 있다"; exit 2; }
[ -f $O/mmasim/mmasim/nv_ptx/sim.py ] || { say "멈춤: mmasim 을 올리지 않았다"; exit 1; }
export GIT_CONFIG_GLOBAL=/tmp/woo-gitconfig
git config --global --add safe.directory '*'
git -C $W/GeulPUv2 fetch -q origin $BR || { say "멈춤: fetch"; exit 1; }
for f in mmabench.py bf16비트.py; do
  git -C $W/GeulPUv2 show FETCH_HEAD:재기/H100/$f > $O/$f || { say "멈춤: $f"; exit 1; }
done
say "  가지 $(git -C $W/GeulPUv2 rev-parse --short FETCH_HEAD) · mmabench $(sha256sum < $O/mmabench.py | cut -c1-16) · bf16비트 $(sha256sum < $O/bf16비트.py | cut -c1-16)"
rm -f $O/DONE
( while [ ! -e $O/DONE ]; do echo "$(date +%s) $(nvidia-smi --query-gpu=clocks.sm,power.draw,temperature.gpu --format=csv,noheader,nounits 2>&1 | head -1)"; sleep 2; done ) > $O/gpu.log 2>&1 &
GPID=$!
trap 'touch $O/DONE; kill $GPID 2> /dev/null' EXIT

say "== 1. 천장(mmabench)"
$PY $O/mmabench.py --만 mma_s8,mma_bf16,wgmma_s8,wgmma_bf16 --json $O/mma-b0.json > $O/mma-b0.log 2>&1
say "  rc $?"; cat $O/mma-b0.log

say "== 2. 비트 — GPU"
$PY $O/bf16비트.py gpu $O/b0.npz > $O/b0-gpu.log 2>&1
say "  rc $?"; cat $O/b0-gpu.log

say "== 3. 비트 — 모델(MMA-Sim 의 Hopper, CPU)"
$PY $O/bf16비트.py 모델 $O/b0.npz $O/b0.json --mmasim $O/mmasim > $O/b0-model.log 2>&1
say "  rc $?"; tail -n 45 $O/b0-model.log
say "== 끝 · $(gpu)"
