#!/bin/bash
# BF16 행렬곱 B3-1 의 느린 까닭 — 둘째 진단(첫 진단 b31d: 올리기만으로 단의 시간이 다 든다, 울타리 · 기다림은 까닭이 아니다). b31d 의 판 아홉에
# 공유 메모리의 배치만 바꾼 판 넷을 더한다: 행 우선(행 하나의 조각 넷을 나란히 — 시간만) · 그 판의 wgmma 없이 · 128B 엇갈림(Hopper 의 표준
# 배치와 그 서술자 — mma.sync 판과 비트를 견준다) · 그 판의 wgmma 없이. 행 2,048 의 gate+up · o. 이 서버는 Nsight Compute 를 막아 두었다.
#   1. 가지의 소스로 kernel-gen · ptx-backend(1단계의 고정 판 글 컴파일러 hv1/bin-new/geulc), 모듈 qwen3큰 W16 … --빠른 --BF16 --wgmma
#   2. 시험/판BF16.py --B31진단(vLLM 가상환경의 파이썬)
# 받는 것 없음. ~/geulpu-woo 안에서만. GPU 의 클럭 · 전력을 2 초마다 적는다.
set -u
W=~/geulpu-woo
O=$W/bf16b3d2
G=$W/geul-pin
GC=$W/hv1/bin-new/geulc
PY=$W/vllm-venv/bin/python
BR=perf/bf16-wgmma
mkdir -p $O
cd $W || exit 1
say() { echo "[$(date -u +%T)] $*"; }
gpu() { nvidia-smi --query-gpu=name,clocks.sm,power.draw,temperature.gpu --format=csv,noheader 2>&1 | head -1; }
say "== 시작 · $(gpu)"
nvidia-smi 2> /dev/null | grep -q "No running processes found" || { say "멈춤: GPU 를 쓰는 다른 프로세스가 있다"; nvidia-smi 2>&1 | tail -8; exit 2; }
pgrep -f '[s]erver-cuda' > /dev/null && { say "멈춤: GeulPU 서버가 돌고 있다"; exit 2; }
pgrep -f 'vllm-venv/bin/[v]llm serve' > /dev/null && { say "멈춤: vLLM 서버가 돌고 있다"; exit 2; }
[ -x $GC ] || { say "멈춤: 글 컴파일러 $GC 가 없다"; exit 1; }
export GIT_CONFIG_GLOBAL=/tmp/woo-gitconfig
git config --global --add safe.directory '*'
git -C $W/GeulPUv2 fetch -q origin $BR || { say "멈춤: fetch"; exit 1; }
CM=$(git -C $W/GeulPUv2 rev-parse FETCH_HEAD)          # FETCH_HEAD 는 작업 트리마다 따로다 — 커밋 번호로
D=$O/src
[ -d $D ] || git -C $W/GeulPUv2 worktree add -q --detach $D $CM || { say "멈춤: 작업 트리"; exit 1; }
git -C $D checkout -q --detach -f $CM && git -C $D clean -qfd || { say "멈춤: checkout $CM"; exit 1; }
[ "$(tr -d '[:space:]' < $D/시험/글저장소커밋.txt)" = "$(git -C $G rev-parse HEAD)" ] || { say "멈춤: 글 고정 판이 다르다"; exit 1; }
say "  가지 $(git -C $D log --oneline -1 | cut -c1-80)"
( cd $D && GEUL_ROOT=$G $GC 커널/커널생성.gl -o $O/kernel-gen && GEUL_ROOT=$G $GC 백엔드/PTX/PTX.gl -o $O/ptx-backend ) > $O/build.log 2>&1 || { say "멈춤: 빌드"; tail -n 8 $O/build.log; exit 1; }
$O/kernel-gen qwen3큰 W16 4096 32 8 12288 151936 $O/q3wg.gl --빠른 --BF16 --wgmma > $O/gen.log 2>&1 || { say "멈춤: 생성"; tail -n 5 $O/gen.log; exit 1; }
$O/ptx-backend $O/q3wg.gl -o $O/q3wg.ptx > $O/ptx.log 2>&1 || { say "멈춤: PTX"; tail -n 5 $O/ptx.log; exit 1; }
say "  모듈 $(stat -c %s $O/q3wg.ptx) B · $(grep -m1 '^\.target' $O/q3wg.ptx) · wgmma $(grep -c 'wgmma.mma_async' $O/q3wg.ptx) · $(sha256sum < $O/q3wg.ptx | cut -c1-16)"
rm -f $O/DONE
( while [ ! -e $O/DONE ]; do echo "$(date +%s) $(nvidia-smi --query-gpu=clocks.sm,power.draw,temperature.gpu --format=csv,noheader,nounits 2>&1 | head -1)"; sleep 2; done ) > $O/gpu.log 2>&1 &
GPID=$!
trap 'touch $O/DONE; kill $GPID 2> /dev/null' EXIT

say "== 판BF16 --B31진단"
export CUDA_CACHE_PATH=$W/cache/nv CUDA_CACHE_MAXSIZE=4294967296
$PY $D/시험/판BF16.py $O/q3wg.ptx $O/b31d2.json --B31진단 > $O/b31d2.log 2>&1
say "  rc $?"; cat $O/b31d2.log
say "== 끝 · $(gpu)"
