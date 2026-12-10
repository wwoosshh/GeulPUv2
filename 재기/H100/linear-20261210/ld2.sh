#!/bin/bash
# 선형층 진단 둘째 재기(GeulPUv2 문서/BF16행렬곱.md '선형층 진단 — 결과'의 '다음' — 판단 기준은 고치기 전에 적음): 원격 서버의 H100(NVL MIG
# 3g.47gb, 계정 a.gordillo)에서
#   비트 — 끝손질을 고친 BF16 빠른 모듈(qwen3큰 W16 --빠른 --BF16 --wgmma)의 wgmma 판 둘을 B3-1 의 비트 경우 여덟에서 CPU 참조 ·
#          같은 입력의 mma.sync 판과(시험/판BF16.py --B31 --비트만)
#   속도 — 고치기 전 모듈(ld1 이 만든 것 — 해시로 확인)과 고친 모듈을 같은 작업에서 차례로: 옛 · 새 · 옛(시험/판BF16.py --선형진단 —
#          한 번씩과 20 번 이어 띄운 것 둘 다)
#   견줄 것 — vLLM 결정 모드의 실제 선형층 길(linear_batch_invariant — Triton)과 split-K 를 끈 cuBLAS(재기/H100/linear-20261210/선형견주기2.py)
# 모델을 쓰지 않는다(무작위 행렬). 받는 것 없음. ~/geulpu-woo 안에서만. GPU 의 클럭 · 전력을 2 초마다 적는다.
# bash 의 변수 이름은 ASCII 만(한글 이름은 이 서버의 bash 가 명령으로 읽는다 — ld1 의 함정).
set -u
W=~/geulpu-woo
O=$W/linear-ld2
G=$W/geul-pin
GC=$W/hv1/bin-new/geulc
PY=$W/vllm-venv/bin/python
C=$W/cuda13
T=$C/targets/x86_64-linux/lib
K=$W/cache
BR=perf/linear-diag
MN=qwen3W16_4096x32x8x12288x151936_빠른_BF16_wgmma
OLD=$W/linear-ld1/m.ptx
OLDSHA=511a6362de1211f1aad21997bf4094814301bfc8c8cd96b9e05193b6bae3bf3c
mkdir -p $O
cd $W || exit 1
say() { echo "[$(date -u +%T)] $*"; }
gpu() { nvidia-smi --query-gpu=name,clocks.sm,power.draw,temperature.gpu --format=csv,noheader 2>&1 | head -1; }
say "== 시작 · $(gpu)"
nvidia-smi 2> /dev/null | grep -q "No running processes found" || { say "멈춤: GPU 를 쓰는 다른 프로세스가 있다"; nvidia-smi 2>&1 | tail -8; exit 2; }
pgrep -f '[s]erver-cuda' > /dev/null && { say "멈춤: GeulPU 서버가 돌고 있다"; exit 2; }
pgrep -f 'vllm-venv/bin/[v]llm serve' > /dev/null && { say "멈춤: vLLM 서버가 돌고 있다"; exit 2; }
[ -x $GC ] || { say "멈춤: 글 컴파일러 $GC 가 없다"; exit 1; }
[ "$(sha256sum < $OLD | cut -d' ' -f1)" = "$OLDSHA" ] || { say "멈춤: 옛 모듈 $OLD 의 해시가 ld1 의 것과 다르다"; exit 1; }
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
$O/kernel-gen qwen3큰 W16 4096 32 8 12288 151936 $O/m2.gl --빠른 --BF16 --wgmma > $O/gen.log 2>&1 && $O/ptx-backend $O/m2.gl -o $O/m2.ptx > $O/ptx.log 2>&1 || { say "멈춤: 모듈"; tail -n 5 $O/gen.log $O/ptx.log; exit 1; }
REC=$(grep "^$MN |" $D/시험/모듈해시.txt | awk -F' [|] ' '{print $3" "$4}')
MADE="$(sha256sum < $O/m2.gl | cut -d' ' -f1) $(sha256sum < $O/m2.ptx | cut -d' ' -f1)"
[ "$REC" = "$MADE" ] && say "  새 모듈 $MN — 해시가 시험/모듈해시.txt 와 같다 ($(echo $MADE | cut -c1-8) · ptx $(echo $MADE | cut -d' ' -f2 | cut -c1-8))" \
  || { say "멈춤: 새 모듈의 해시가 시험/모듈해시.txt 와 다르다: 만든 $MADE · 적힌 $REC"; exit 1; }
say "  새 모듈 wgmma $(grep -c 'wgmma.mma_async' $O/m2.ptx) 줄 · 끝손질 치우침 레지스터 $(grep -c 'ld.global.f32 %cb' $O/m2.ptx) 줄 · 옛 모듈 $(echo $OLDSHA | cut -c1-8)"
rm -f $O/DONE
( while [ ! -e $O/DONE ]; do echo "$(date +%s) $(nvidia-smi --query-gpu=clocks.sm,power.draw,temperature.gpu --format=csv,noheader,nounits 2>&1 | head -1)"; sleep 2; done ) > $O/gpu.log 2>&1 &
GPID=$!
trap 'touch $O/DONE; kill $GPID 2> /dev/null' EXIT

export CUDA_CACHE_PATH=$W/cache/nv CUDA_CACHE_MAXSIZE=4294967296
export OPENBLAS_CORETYPE=SKYLAKEX          # 이 서버의 numpy(OpenBLAS 0.3.20)가 CPU 를 잘못 알아 큰 fp64 곱이 틀린다(2026-11-10)
say "== 비트 — 새 모듈의 wgmma 판 둘 × B3-1 의 모양 넷(CPU 참조 · mma.sync 판)"
$PY $D/시험/판BF16.py $O/m2.ptx $O/ld2-bits.json --B31 --비트만 > $O/ld2-bits.log 2>&1
say "  rc $? · $(gpu)"; cat $O/ld2-bits.log
for RUN in old new old2; do
  P=$OLD
  [ $RUN = new ] && P=$O/m2.ptx
  say "== 속도 — $RUN 모듈(판BF16 --선형진단)"
  $PY $D/시험/판BF16.py $P $O/ld2-$RUN.json --선형진단 > $O/ld2-$RUN.log 2>&1
  say "  rc $? · $(gpu)"; grep -E "^L1 행 [0-9]+:|^L3 [a-z+]+(\(|:)" $O/ld2-$RUN.log | cut -c1-260
done
say "== 견줄 것 — vLLM 결정 모드의 실제 선형층 길 · split-K 를 끈 cuBLAS"
( export TRITON_CACHE_DIR=$K/triton TORCHINDUCTOR_CACHE_DIR=$K/inductor VLLM_CACHE_ROOT=$K/vllm VLLM_BATCH_INVARIANT=1
  export CUDA_HOME=$C PATH=$C/bin:$PATH LD_LIBRARY_PATH=$C/lib:$T:${LD_LIBRARY_PATH:-}
  exec $PY $D/재기/H100/linear-20261210/선형견주기2.py $O/ld2-ref.json ) > $O/ld2-ref.log 2>&1
say "  rc $? · $(gpu)"; grep -v "USDT\|profiler_st" $O/ld2-ref.log | cut -c1-300
say "== 끝 · $(gpu)"
