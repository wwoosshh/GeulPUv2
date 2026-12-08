#!/bin/bash
# BF16 행렬곱 B2-2(판단 기준: GeulPUv2 문서/BF16행렬곱.md 'B2-2 — 판단 기준' — 측정 전에 올림): --BF16 모듈의 쓰는 쪽 넷 · 어텐션 병합 셋 · 한 행 판
#   셋을 CPU 참조 · 실수 출력 판 · 타일 판과 비트까지, 그리고 생성 걸음 모양(행 하나)의 한 행 판 · 타일 판 속도(기록).
#   1. 가지의 소스로 kernel-gen · ptx-backend(1단계의 고정 판 글 컴파일러 hv1/bin-new/geulc)
#   2. 모듈: qwen3큰 W16 4096 32 8 12288 151936 --빠른 --BF16 → PTX
#   3. 시험/판BF16.py --B22(vLLM 가상환경의 파이썬 — numpy · ctypes)
# 받는 것 없음. ~/geulpu-woo 안에서만. GPU 의 클럭 · 전력을 2 초마다 적는다.
set -u
W=~/geulpu-woo
O=$W/bf16b22
G=$W/geul-pin
GC=$W/hv1/bin-new/geulc
PY=$W/vllm-venv/bin/python
BR=perf/wgmma-epilogue-probe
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
CM=$(git -C $W/GeulPUv2 rev-parse FETCH_HEAD)          # FETCH_HEAD 는 작업 트리마다 따로다 — 커밋 번호로(첫 실행이 여기서 멈췄다)
D=$O/src
[ -d $D ] || git -C $W/GeulPUv2 worktree add -q --detach $D $CM || { say "멈춤: 작업 트리"; exit 1; }
git -C $D checkout -q --detach -f $CM && git -C $D clean -qfd || { say "멈춤: checkout $CM"; exit 1; }
[ "$(tr -d '[:space:]' < $D/시험/글저장소커밋.txt)" = "$(git -C $G rev-parse HEAD)" ] || { say "멈춤: 글 고정 판이 다르다"; exit 1; }
say "  가지 $(git -C $D log --oneline -1 | cut -c1-80)"
( cd $D && GEUL_ROOT=$G $GC 커널/커널생성.gl -o $O/kernel-gen && GEUL_ROOT=$G $GC 백엔드/PTX/PTX.gl -o $O/ptx-backend ) > $O/build.log 2>&1 || { say "멈춤: 빌드"; tail -n 8 $O/build.log; exit 1; }
$O/kernel-gen qwen3큰 W16 4096 32 8 12288 151936 $O/q3bf16.gl --빠른 --BF16 > $O/gen.log 2>&1 || { say "멈춤: 생성"; tail -n 5 $O/gen.log; exit 1; }
$O/ptx-backend $O/q3bf16.gl -o $O/q3bf16.ptx > $O/ptx.log 2>&1 || { say "멈춤: PTX"; tail -n 5 $O/ptx.log; exit 1; }
say "  모듈 $(stat -c %s $O/q3bf16.ptx) B · bf16 mma $(grep -c 'mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32' $O/q3bf16.ptx) · $(sha256sum < $O/q3bf16.ptx | cut -c1-16)"
rm -f $O/DONE
( while [ ! -e $O/DONE ]; do echo "$(date +%s) $(nvidia-smi --query-gpu=clocks.sm,power.draw,temperature.gpu --format=csv,noheader,nounits 2>&1 | head -1)"; sleep 2; done ) > $O/gpu.log 2>&1 &
GPID=$!
trap 'touch $O/DONE; kill $GPID 2> /dev/null' EXIT

say "== 판BF16 --B22(비트 · 속도)"
export CUDA_CACHE_PATH=$W/cache/nv CUDA_CACHE_MAXSIZE=4294967296
export OPENBLAS_CORETYPE=SKYLAKEX          # 이 서버의 numpy(OpenBLAS 0.3.20)가 CPU 를 잘못 알아 큰 fp64 곱이 틀린다(2026-11-10) — 참조가 BLAS 를 쓰지 않아도 지킨다
$PY $D/시험/판BF16.py $O/q3bf16.ptx $O/b22.json --B22 > $O/b22.log 2>&1
say "  rc $?"; cat $O/b22.log
say "== 끝 · $(gpu)"
