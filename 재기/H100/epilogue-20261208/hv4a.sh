#!/bin/bash
# 대용량 처리 4단계의 첫 측정(판단 기준: GeulPUv2 문서/대용량처리.md 의 4단계 — 측정 전에 eb7bd3c 로 올림):
#   1. 시험 커널(재기/H100/mmabench.py — 가지 perf/wgmma-epilogue-probe): 텐서 코어 명령에 빠른 모드 계약의 에필로그를 붙인 천장
#   2. 지금의 실제 선형층 속도: 1단계의 새 빌드(hv1/bin-new) · 모듈(hv1/mod-new)로 재기_걸음 프롬프트 2,048 · 8,192 — 청크 512 · 1,024 행
#      (Qwen3-8B 16비트 빠른 · Qwen2.5-7B Q4_K_M 빠른)
# 받는 것 없음. ~/geulpu-woo 안에서만. GPU 의 클럭 · 전력을 2 초마다 적는다.
set -u
W=~/geulpu-woo
R=$W/hv1
O=$W/hv4a
BR=perf/wgmma-epilogue-probe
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
git -C $W/GeulPUv2 show FETCH_HEAD:재기/H100/mmabench.py > $O/mmabench.py || { say "멈춤: mmabench.py"; exit 1; }
say "  mmabench.py $(sha256sum < $O/mmabench.py | cut -c1-16) · 가지 $(git -C $W/GeulPUv2 rev-parse --short FETCH_HEAD)"
rm -f $O/DONE
( while [ ! -e $O/DONE ]; do echo "$(date +%s) $(nvidia-smi --query-gpu=clocks.sm,power.draw,temperature.gpu --format=csv,noheader,nounits 2>&1 | head -1)"; sleep 2; done ) > $O/gpu.log 2>&1 &
GPID=$!
trap 'touch $O/DONE; kill $GPID 2> /dev/null' EXIT

say "== 1. 시험 커널(mmabench)"
python3 $O/mmabench.py --json $O/mma.json > $O/mma.log 2>&1
say "  rc $?"; cat $O/mma.log

say "== 2. 선형층의 실제 속도 — 재기_걸음 프롬프트 2,048 · 8,192, 청크 512 · 1,024"
mod() { echo $R/mod-new/$(cat $R/mod-new/$1-$2.name).ptx; }
F8=$W/models/Qwen3-8B-BF16.gguf
Q25=$(ls $W/models/*.gguf 2> /dev/null | grep -i 'qwen2.5-7b' | grep -i 'q4_k_m' | head -1)
for spec in "q3|$F8|fast" "q25|$Q25|fast"; do
  IFS='|' read -r t F mode <<< "$spec"
  for rows in 512 1024; do
    out=$O/prompt-$t-$mode-r$rows.txt
    $R/bin-new/jaegi-step $F $(mod $t $mode) $R/in/long.bin 9216 --프롬프트 2048,8192 --rows $rows > $out 2>&1
    rc=$?
    say "  $t $mode 청크 $rows: rc $rc · $(grep -E '^프롬프트' $out | sed -E 's/ · 띄움 합.*//' | tr '\n' ' ' | cut -c1-200)"
  done
done
say "== 끝 · $(gpu)"
