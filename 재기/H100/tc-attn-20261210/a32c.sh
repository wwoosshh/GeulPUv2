#!/bin/bash
# 텐서 코어 어텐션 A3-2 두 번째 고침 뒤 다시(a32b — 행 1 · 깊이 640 만 미달 → 타일이 없는 블록이 곧 끝난다). A3-2(판단 기준: GeulPUv2 문서/텐서코어어텐션.md 'A3-2 — 생성 길: 판단 기준' — 짜기 전에 올림): 계약 2.3 의 생성 길 판
# (정수조각어텐션 · 칸 · 넷 · 넷칸 · 넷표 · 넷표4, 정수조각어텐션묶음표 · 넷묶음표, 정수조각접기 일곱 — 커널/생성F16어텐션.gl)을 프롬프트 길 · CPU 참조와
# 비트까지(프롬프트 길의 시험도 다시), 표 스텝 어텐션의 시간을 지금의 정수 모듈과.
#   1. 가지의 소스로 kernel-gen · ptx-backend(1단계의 고정 판 글 컴파일러 hv1/bin-new/geulc)
#   2. 모듈: qwen3큰 W16 4096 32 8 12288 151936 --빠른 --BF16 --F16어텐션, 견줄 것으로 --빠른 --BF16(지금의 정수 어텐션)
#   3. 시험/판F16어텐션.py(vLLM 가상환경의 파이썬 — numpy · ctypes, 참조는 일꾼 32)
# 받는 것 없음. ~/geulpu-woo 안에서만. GPU 의 클럭 · 전력을 2 초마다 적는다.
set -u
W=~/geulpu-woo
O=$W/tcattn-a32c
G=$W/geul-pin
GC=$W/hv1/bin-new/geulc
PY=$W/vllm-venv/bin/python
BR=feat/attn-f16-kernels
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
$O/kernel-gen qwen3큰 W16 4096 32 8 12288 151936 $O/q3f16a.gl --빠른 --BF16 --F16어텐션 > $O/gen.log 2>&1 || { say "멈춤: 생성"; tail -n 5 $O/gen.log; exit 1; }
$O/ptx-backend $O/q3f16a.gl -o $O/q3f16a.ptx > $O/ptx.log 2>&1 || { say "멈춤: PTX"; tail -n 5 $O/ptx.log; exit 1; }
$O/kernel-gen qwen3큰 W16 4096 32 8 12288 151936 $O/q3bf16.gl --빠른 --BF16 > $O/gen0.log 2>&1 && $O/ptx-backend $O/q3bf16.gl -o $O/q3bf16.ptx > $O/ptx0.log 2>&1 || { say "멈춤: 정수 어텐션 모듈"; exit 1; }
say "  F16 어텐션 모듈 $(stat -c %s $O/q3f16a.ptx) B · $(grep -m1 '^\.target' $O/q3f16a.ptx) · f16 mma $(grep -c 'mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32' $O/q3f16a.ptx) · gl $(sha256sum < $O/q3f16a.gl | cut -c1-16) · ptx $(sha256sum < $O/q3f16a.ptx | cut -c1-16)"
say "  정수 어텐션 모듈 $(stat -c %s $O/q3bf16.ptx) B · gl $(sha256sum < $O/q3bf16.gl | cut -c1-16) · ptx $(sha256sum < $O/q3bf16.ptx | cut -c1-16)"
rm -f $O/DONE
( while [ ! -e $O/DONE ]; do echo "$(date +%s) $(nvidia-smi --query-gpu=clocks.sm,power.draw,temperature.gpu --format=csv,noheader,nounits 2>&1 | head -1)"; sleep 2; done ) > $O/gpu.log 2>&1 &
GPID=$!
trap 'touch $O/DONE; kill $GPID 2> /dev/null' EXIT

say "== 판F16어텐션(비트 · 속도)"
export CUDA_CACHE_PATH=$W/cache/nv CUDA_CACHE_MAXSIZE=4294967296
export OPENBLAS_CORETYPE=SKYLAKEX          # 이 서버의 numpy(OpenBLAS 0.3.20)가 CPU 를 잘못 알아 큰 fp64 곱이 틀린다(2026-11-10)
$PY $D/시험/판F16어텐션.py $O/q3f16a.ptx $O/a32c.json --정수 $O/q3bf16.ptx --일꾼 32 > $O/a32c.log 2>&1
say "  rc $?"; cat $O/a32c.log
say "== 끝 · $(gpu)"
