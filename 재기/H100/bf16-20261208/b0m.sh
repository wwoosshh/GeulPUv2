#!/bin/bash
# B0 의 모델 단계만 다시(CPU — GPU 를 쓰지 않는다): 가지의 bf16비트.py(d54fd8c 이후)로 b0.npz 를 MMA-Sim 의 Hopper 모델과 견준다.
set -u
W=~/geulpu-woo
O=$W/bf16b0
PY=$W/vllm-venv/bin/python
say() { echo "[$(date -u +%T)] $*"; }
export GIT_CONFIG_GLOBAL=/tmp/woo-gitconfig
git -C $W/GeulPUv2 fetch -q origin perf/wgmma-epilogue-probe || { say "멈춤: fetch"; exit 1; }
git -C $W/GeulPUv2 show FETCH_HEAD:재기/H100/bf16비트.py > $O/bf16비트-모델.py || exit 1
say "가지 $(git -C $W/GeulPUv2 rev-parse --short FETCH_HEAD) · $(sha256sum < $O/bf16비트-모델.py | cut -c1-16) · npz $(sha256sum < $O/b0.npz | cut -c1-16)"
$PY $O/bf16비트-모델.py 모델 $O/b0.npz $O/b0.json --mmasim $O/mmasim > $O/b0-model3.log 2>&1
say "rc $?"
tail -n 70 $O/b0-model3.log
