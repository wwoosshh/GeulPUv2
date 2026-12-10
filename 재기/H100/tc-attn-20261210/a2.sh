#!/bin/bash
# 텐서 코어 어텐션 A2(판단 기준: GeulPUv2 문서/텐서코어어텐션.md 'A2 — 판단 기준' — 측정 전에 올림): 계약 2.3(F16 곱 · fp32 누적)의 하드웨어 비트,
# wgmma = mma.sync, 타일의 천장.
#   1. 천장: 재기/H100/mmabench.py — f16 · bf16 의 mma.sync · wgmma(SM 마다 워프그룹 1 ~ 4)
#   2. 비트 · 타일 천장 — GPU: 재기/H100/f16비트.py gpu(손으로 쓴 PTX — (가) ~ (마)의 출력과 (바)의 처리율)
#   3. 비트 — 참조: f16비트.py 참조(계약/정수계약.py 의 계열 H — vLLM 가상환경의 numpy, OPENBLAS_CORETYPE=SKYLAKEX), 진단으로 MMA-Sim(B0 에
#      올린 것)의 Hopper f16 모델도
# 받는 것 없음(가지의 스크립트는 git). ~/geulpu-woo 안에서만. GPU 의 클럭 · 전력을 2 초마다 적는다.
set -u
W=~/geulpu-woo
O=$W/tcattn-a2
BR=feat/attn-contract-f16
PY=$W/vllm-venv/bin/python
mkdir -p $O
cd $W || exit 1
say() { echo "[$(date -u +%T)] $*"; }
gpu() { nvidia-smi --query-gpu=name,clocks.sm,power.draw,temperature.gpu --format=csv,noheader 2>&1 | head -1; }
say "== 시작 · $(gpu)"
nvidia-smi 2> /dev/null | grep -q "No running processes found" || { say "멈춤: GPU 를 쓰는 다른 프로세스가 있다"; nvidia-smi 2>&1 | tail -8; exit 2; }
pgrep -f '[s]erver-cuda' > /dev/null && { say "멈춤: GeulPU 서버가 돌고 있다"; exit 2; }
pgrep -f 'vllm-venv/bin/[v]llm serve' > /dev/null && { say "멈춤: vLLM 서버가 돌고 있다"; exit 2; }
export GIT_CONFIG_GLOBAL=/tmp/woo-gitconfig
git config --global --add safe.directory '*'
git -C $W/GeulPUv2 fetch -q origin $BR || { say "멈춤: fetch"; exit 1; }
for f in 재기/H100/mmabench.py 재기/H100/f16비트.py 계약/정수계약.py; do
  git -C $W/GeulPUv2 show FETCH_HEAD:$f > $O/$(basename $f) || { say "멈춤: $f"; exit 1; }
done
say "  가지 $(git -C $W/GeulPUv2 rev-parse --short FETCH_HEAD) · f16비트 $(sha256sum < $O/f16비트.py | cut -c1-16) · 정수계약 $(sha256sum < $O/정수계약.py | cut -c1-16)"
rm -f $O/DONE
( while [ ! -e $O/DONE ]; do echo "$(date +%s) $(nvidia-smi --query-gpu=clocks.sm,power.draw,temperature.gpu --format=csv,noheader,nounits 2>&1 | head -1)"; sleep 2; done ) > $O/gpu.log 2>&1 &
GPID=$!
trap 'touch $O/DONE; kill $GPID 2> /dev/null' EXIT

say "== 1. 천장(mmabench)"
$PY $O/mmabench.py --만 mma_f16,mma_bf16,wgmma_f16,wgmma_bf16 --json $O/mma-a2.json > $O/mma-a2.log 2>&1
say "  rc $?"; cat $O/mma-a2.log

say "== 2. 비트 · 타일 천장 — GPU"
$PY $O/f16비트.py gpu $O/a2.npz > $O/a2-gpu.log 2>&1
say "  rc $?"; cat $O/a2-gpu.log

say "== 3. 비트 — 참조(계약 2.3, 계열 H)"
MS=""
[ -f $W/bf16b0/mmasim/mmasim/nv_ptx/sim.py ] && MS="--mmasim $W/bf16b0/mmasim"
OPENBLAS_CORETYPE=SKYLAKEX $PY $O/f16비트.py 참조 $O/a2.npz $O/a2.json --계약 $O $MS > $O/a2-ref.log 2>&1
say "  rc $?"; tail -n 70 $O/a2-ref.log
say "== 끝 · $(gpu)"
