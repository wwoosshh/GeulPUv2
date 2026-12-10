#!/bin/bash
# 텐서 코어 어텐션 A3-1 의 속도 진단(판단 기준 'A3-1 — 판단 기준'의 판정: 속도만 못 미치면 커널 안의 시간을 나눠 잰다 — 문서/텐서코어어텐션.md):
# 같은 프롬프트 어텐션 판의 변형(커널생성 --F16진단 — 같은 이름 · 인자)을 같은 차례(Qwen3-8B 8,192, 청크 512 열여섯 × 36)로, 어텐션 커널 · 접기
# 커널을 따로.
#   기본(a31 과 같은 모듈) · 무올리기(전역에서 키 · 값을 올리지 않는다) · 올리기만(타일 셈 없이 올리기 · 기다림 · 동기화) · 값기다림(값을 기다리는 자리를
#   가중합 바로 앞으로 — 셈은 그대로라 비트 시험도 한다)
# 받는 것 없음. ~/geulpu-woo 안에서만. GPU 의 클럭 · 전력을 2 초마다 적는다.
set -u
W=~/geulpu-woo
O=$W/tcattn-a31d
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
CM=$(git -C $W/GeulPUv2 rev-parse FETCH_HEAD)
D=$O/src
[ -d $D ] || git -C $W/GeulPUv2 worktree add -q --detach $D $CM || { say "멈춤: 작업 트리"; exit 1; }
git -C $D checkout -q --detach -f $CM && git -C $D clean -qfd || { say "멈춤: checkout $CM"; exit 1; }
[ "$(tr -d '[:space:]' < $D/시험/글저장소커밋.txt)" = "$(git -C $G rev-parse HEAD)" ] || { say "멈춤: 글 고정 판이 다르다"; exit 1; }
say "  가지 $(git -C $D log --oneline -1 | cut -c1-80)"
( cd $D && GEUL_ROOT=$G $GC 커널/커널생성.gl -o $O/kernel-gen && GEUL_ROOT=$G $GC 백엔드/PTX/PTX.gl -o $O/ptx-backend ) > $O/build.log 2>&1 || { say "멈춤: 빌드"; tail -n 8 $O/build.log; exit 1; }
for v in 기본 무올리기 올리기만 값기다림; do
  FL=""; [ $v != 기본 ] && FL="--F16진단 $v"
  $O/kernel-gen qwen3큰 W16 4096 32 8 12288 151936 $O/m-$v.gl --빠른 --BF16 --F16어텐션 $FL > $O/gen-$v.log 2>&1 && $O/ptx-backend $O/m-$v.gl -o $O/m-$v.ptx > $O/ptx-$v.log 2>&1 || { say "멈춤: 모듈 $v"; tail -n 5 $O/gen-$v.log $O/ptx-$v.log; exit 1; }
  say "  $v: ptx $(stat -c %s $O/m-$v.ptx) B · gl $(sha256sum < $O/m-$v.gl | cut -c1-12) · ptx $(sha256sum < $O/m-$v.ptx | cut -c1-12) · cp.async $(grep -c cp.async $O/m-$v.ptx) · f16 mma $(grep -c 'm16n8k16.row.col.f32.f16.f16.f32' $O/m-$v.ptx)"
done
rm -f $O/DONE
( while [ ! -e $O/DONE ]; do echo "$(date +%s) $(nvidia-smi --query-gpu=clocks.sm,power.draw,temperature.gpu --format=csv,noheader,nounits 2>&1 | head -1)"; sleep 2; done ) > $O/gpu.log 2>&1 &
GPID=$!
trap 'touch $O/DONE; kill $GPID 2> /dev/null' EXIT

say "== 판F16어텐션 — 값기다림(비트 · 속도) + 기본 · 무올리기 · 올리기만(속도)"
export CUDA_CACHE_PATH=$W/cache/nv CUDA_CACHE_MAXSIZE=4294967296
export OPENBLAS_CORETYPE=SKYLAKEX
$PY $D/시험/판F16어텐션.py $O/m-값기다림.ptx $O/a31d.json --이름 값기다림 --변형 기본=$O/m-기본.ptx --변형 무올리기=$O/m-무올리기.ptx \
    --변형 올리기만=$O/m-올리기만.ptx --변형 기본2=$O/m-기본.ptx --일꾼 32 > $O/a31d.log 2>&1
say "  rc $?"; cat $O/a31d.log
say "== 끝 · $(gpu)"
