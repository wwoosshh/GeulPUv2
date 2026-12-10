#!/bin/bash
# 선형층 진단(GeulPUv2 문서/BF16행렬곱.md '선형층 진단' — 재기 전에 적음): 원격 서버의 H100(NVL MIG 3g.47gb, 계정 a.gordillo)에서
#   L1 · L3 — 지금 BF16 빠른 모듈(qwen3큰 W16 --빠른 --BF16 --wgmma)의 wgmma 판 둘의 시간(시험/판BF16.py --선형진단)
#   L2 — 같은 모양 · 같은 행의 cuBLAS 와 vLLM 결정 모드의 행렬곱(재기/H100/linear-20261210/선형견주기.py — vllm-venv)
# 모델을 쓰지 않는다(무작위 행렬). 받는 것 없음. ~/geulpu-woo 안에서만. GPU 의 클럭 · 전력을 2 초마다 적는다.
set -u
W=~/geulpu-woo
O=$W/linear-ld1
G=$W/geul-pin
GC=$W/hv1/bin-new/geulc
PY=$W/vllm-venv/bin/python
C=$W/cuda13
T=$C/targets/x86_64-linux/lib
K=$W/cache
BR=perf/linear-diag
MN=qwen3W16_4096x32x8x12288x151936_빠른_BF16_wgmma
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
CM=$(git -C $W/GeulPUv2 rev-parse FETCH_HEAD)
D=$O/src
[ -d $D ] || git -C $W/GeulPUv2 worktree add -q --detach $D $CM || { say "멈춤: 작업 트리"; exit 1; }
git -C $D checkout -q --detach -f $CM && git -C $D clean -qfd || { say "멈춤: checkout $CM"; exit 1; }
[ "$(tr -d '[:space:]' < $D/시험/글저장소커밋.txt)" = "$(git -C $G rev-parse HEAD)" ] || { say "멈춤: 글 고정 판이 다르다"; exit 1; }
say "  가지 $(git -C $D log --oneline -1 | cut -c1-80)"
( cd $D && GEUL_ROOT=$G $GC 커널/커널생성.gl -o $O/kernel-gen && GEUL_ROOT=$G $GC 백엔드/PTX/PTX.gl -o $O/ptx-backend ) > $O/build.log 2>&1 || { say "멈춤: 빌드"; tail -n 8 $O/build.log; exit 1; }
$O/kernel-gen qwen3큰 W16 4096 32 8 12288 151936 $O/m.gl --빠른 --BF16 --wgmma > $O/gen.log 2>&1 && $O/ptx-backend $O/m.gl -o $O/m.ptx > $O/ptx.log 2>&1 || { say "멈춤: 모듈"; tail -n 5 $O/gen.log $O/ptx.log; exit 1; }
# bash 의 변수 이름은 ASCII 만 — 2026-12-10 의 첫 재기는 한글 이름이라 이 견줌이 '다르다'로 잘못 찍었다(값은 오류 줄에 나왔고 같았다)
REC=$(grep "^$MN |" $D/시험/모듈해시.txt | awk -F' [|] ' '{print $3" "$4}')
MADE="$(sha256sum < $O/m.gl | cut -d' ' -f1) $(sha256sum < $O/m.ptx | cut -d' ' -f1)"
[ "$REC" = "$MADE" ] && say "  모듈 $MN — 해시가 시험/모듈해시.txt 와 같다 ($(echo $MADE | cut -c1-8) · ptx $(echo $MADE | cut -d' ' -f2 | cut -c1-8))" \
  || say "  모듈 해시가 시험/모듈해시.txt 와 다르다: 만든 $MADE · 적힌 $REC"
say "  wgmma $(grep -c 'wgmma.mma_async' $O/m.ptx) 줄 · cp.async.cg $(grep -c 'cp.async.cg.shared.global' $O/m.ptx) 줄"
rm -f $O/DONE
( while [ ! -e $O/DONE ]; do echo "$(date +%s) $(nvidia-smi --query-gpu=clocks.sm,power.draw,temperature.gpu --format=csv,noheader,nounits 2>&1 | head -1)"; sleep 2; done ) > $O/gpu.log 2>&1 &
GPID=$!
trap 'touch $O/DONE; kill $GPID 2> /dev/null' EXIT

say "== L1 · L3 — 우리 wgmma 판(판BF16 --선형진단)"
export CUDA_CACHE_PATH=$W/cache/nv CUDA_CACHE_MAXSIZE=4294967296
export OPENBLAS_CORETYPE=SKYLAKEX
$PY $D/시험/판BF16.py $O/m.ptx $O/ld1-ours.json --선형진단 > $O/ld1-ours.log 2>&1
say "  rc $? · $(gpu)"; cat $O/ld1-ours.log
say "== L2 — cuBLAS · vLLM 결정 모드(같은 모양 · 같은 행)"
( export TRITON_CACHE_DIR=$K/triton TORCHINDUCTOR_CACHE_DIR=$K/inductor VLLM_CACHE_ROOT=$K/vllm
  export CUDA_HOME=$C PATH=$C/bin:$PATH LD_LIBRARY_PATH=$C/lib:$T:${LD_LIBRARY_PATH:-}
  exec $PY $D/재기/H100/linear-20261210/선형견주기.py $O/ld1-ref.json ) > $O/ld1-ref.log 2>&1
say "  rc $? · $(gpu)"; grep -v "^  소스:" $O/ld1-ref.log | cut -c1-300; grep "^  소스:" $O/ld1-ref.log | head -40
say "== 끝 · $(gpu)"
