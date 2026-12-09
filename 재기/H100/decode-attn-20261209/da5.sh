#!/bin/bash
# 대용량처리 '조각 겹치기'(판단 기준: GeulPUv2 문서/대용량처리.md — 재기 전에 적음): 표 스텝 어텐션(정수조각어텐션넷표 · 넷표4)이 키 · 값을
# 따로 기다리고, 블록이 조각 여럿을 돌면 다음 조각의 키 · 값을 셈과 겹쳐 올린다 — 원격 서버의 H100(NVL MIG 3g.47gb, 계정 a.gordillo).
#   1. 빌드: 가지 머리의 kernel-gen · ptx-backend · jaegi-step · t7b · long-test · spec-test(1단계의 고정 판 글 컴파일러 hv1/bin-new/geulc)
#   2. 모듈: 새 = 이 가지의 생성기 qwen3큰 W16 … --빠른 --BF16, 기준 = da4 의 새 모듈(빈 행 건너뛰기 — main 과 같은 생성기)
#   3. 비트(새 모듈): 시험_7B 다섯 길의 요약 = 87c854a2(기본 격자 · --net-grid 2), 시험_긴문맥(기본 · --far 16384,4096,2), 시험_추측
#   4. 걸음(같은 빌드의 재기_걸음): 깊이 640 · 2,048 × 행 1 · 8 · 16 · 32 · 64 — 기준 · 새 × 격자 128 · 8 · 4 · 2(두 번 — 기준의 8 · 4 · 2 는
#      한 번), O1 · O2
# 받는 것 없음. ~/geulpu-woo 안에서만. GPU 의 클럭 · 전력을 2 초마다 적는다.
set -u
NEWB=perf/decode-attn-overlap
PIN=66810c5b41e5d9176cc999f754d2e486cb6cce67
Q3SUM=87c854a22b117c89
BASESUM=b8f29b69
W=~/geulpu-woo
R=$W/dattn5
S=$W/bf16b32
G=$W/geul-pin
GC=$W/hv1/bin-new/geulc
F8=$W/models/Qwen3-8B-BF16.gguf
mkdir -p $R/bits $R/step
cd $W || exit 1
say() { echo "[$(date -u +%T)] $*"; }
gpu() { nvidia-smi --query-gpu=name,clocks.sm,power.draw,temperature.gpu --format=csv,noheader 2>&1 | head -1; }
say "== 시작 · $(gpu)"
nvidia-smi 2> /dev/null | grep -q "No running processes found" || { say "멈춤: GPU 를 쓰는 다른 프로세스가 있다"; nvidia-smi 2>&1 | tail -8; exit 2; }
pgrep -f '[s]erver-cuda' > /dev/null && { say "멈춤: GeulPU 서버가 돌고 있다"; exit 2; }
pgrep -f 'vllm-venv/bin/[v]llm serve' > /dev/null && { say "멈춤: vLLM 서버가 돌고 있다"; exit 2; }
BASE=$(ls $W/dattn4/mod/*_빠른_BF16.ptx 2> /dev/null | head -1)
for f in $GC $F8 $S/mod/q3.json $S/in/long.bin $S/in/t7b-q3.bin $BASE; do [ -e $f ] || { say "멈춤: $f 가 없다"; exit 2; }; done
[ "$(sha256sum < $BASE | cut -c1-8)" = $BASESUM ] || { say "멈춤: 기준 모듈이 da4 의 새 모듈($BASESUM)이 아니다"; exit 2; }
export GIT_CONFIG_GLOBAL=/tmp/woo-gitconfig          # 고정 판을 보기 전에(다른 사용자의 저장소 — safe.directory 없이는 git 이 읽지 않는다)
git config --global --add safe.directory '*'
[ "$(git -C $G rev-parse HEAD 2> /dev/null)" = "$PIN" ] || { say "멈춤: $G 가 고정 판 $PIN 이 아니다"; exit 2; }
git -C $W/GeulPUv2 fetch -q origin $NEWB || { say "멈춤: fetch"; exit 1; }
CM=$(git -C $W/GeulPUv2 rev-parse FETCH_HEAD)
D=$R/src
[ -d $D ] || git -C $W/GeulPUv2 worktree add -q --detach $D $CM || { say "멈춤: 작업 트리"; exit 1; }
git -C $D checkout -q --detach -f $CM && git -C $D clean -qfd || { say "멈춤: checkout $CM"; exit 1; }
[ "$(tr -d '[:space:]' < $D/시험/글저장소커밋.txt)" = "$PIN" ] || { say "멈춤: 글 고정 판이 다르다"; exit 1; }
say "  가지 $(git -C $D log --oneline -1 | cut -c1-90)"
B=$R/bin
mkdir -p $B
for p in 커널/커널생성.gl:kernel-gen 백엔드/PTX/PTX.gl:ptx-backend 엔진/재기_걸음.gl:jaegi-step 엔진/시험_7B.gl:t7b 엔진/시험_긴문맥.gl:long-test 엔진/시험_추측.gl:spec-test; do
  ( cd $D && GEUL_ROOT=$G $GC ${p%%:*} -o $B/${p##*:} ) > $R/build-${p##*:}.log 2>&1 || { say "멈춤: ${p##*:} 빌드"; tail -n 5 $R/build-${p##*:}.log; exit 1; }
done
rm -f $R/DONE
( while [ ! -e $R/DONE ]; do echo "$(date +%s) $(nvidia-smi --query-gpu=clocks.sm,power.draw,temperature.gpu --format=csv,noheader,nounits 2>&1 | head -1)"; sleep 2; done ) > $R/gpu.log 2>&1 &
GPID=$!
trap 'touch $R/DONE; kill $GPID 2> /dev/null' EXIT

say "== 모듈"
python3 - $B $S $R <<'PY' || { say "멈춤: 모듈"; exit 1; }
import json, os, subprocess, sys
B, S, R = sys.argv[1:4]
d = json.load(open(f"{S}/mod/q3.json", encoding="utf-8"))
gen, opts, name = d["gen"], d.get("gen_opts") or [], d["module"]
os.makedirs(f"{R}/mod", exist_ok=True)
gl, ptx = f"{R}/mod/{name}_빠른_BF16.gl", f"{R}/mod/{name}_빠른_BF16.ptx"
a = subprocess.run([f"{B}/kernel-gen"] + gen + [gl] + opts + ["--빠른", "--BF16"], capture_output=True, text=True)
if a.returncode or not os.path.exists(gl):
    print("kernel-gen failed", (a.stdout + a.stderr)[-300:]); sys.exit(1)
b = subprocess.run([f"{B}/ptx-backend", gl, "-o", ptx], capture_output=True, text=True)
if b.returncode or not os.path.exists(ptx):
    print("ptx-backend failed", (b.stdout + b.stderr)[-300:]); sys.exit(1)
os.remove(gl)
print(f"  새 모듈 {os.path.getsize(ptx) / 1e6:.1f} MB")
PY
NEW=$(ls $R/mod/*_빠른_BF16.ptx)
say "  기준 $(sha256sum < $BASE | cut -c1-16) · 새 $(sha256sum < $NEW | cut -c1-16)"

say "== 비트(새 모듈)"
for g in 기본 2; do
  O=$R/bits/t7b-$g
  rm -rf $O; mkdir -p $O
  ga=""; [ $g = 2 ] && ga="--net-grid 2"
  $B/t7b $F8 $NEW $S/in/t7b-q3.bin $O $ga > $O.log 2>&1; rc=$?
  rm -f $O/*.bin
  SUM=$(sha256sum < $O/요약.txt 2> /dev/null | cut -c1-16)
  say "  t7b 격자 $g: rc $rc · $(tail -n 1 $O.log | cut -c1-70) · 요약 $SUM · $([ "$SUM" = $Q3SUM ] && echo 같음 || echo 다름)"
done
$B/long-test $F8 $NEW $S/in/long.bin 9216 2048,8192 > $R/bits/long.log 2>&1; rc=$?
say "  시험_긴문맥 기본: rc $rc · $(tail -n 1 $R/bits/long.log | cut -c1-100)"
$B/long-test $F8 $NEW $S/in/long.bin 9216 2048,8192 --far 16384,4096,2 > $R/bits/long-far.log 2>&1; rc=$?
say "  시험_긴문맥 --far 16384,4096,2: rc $rc · $(tail -n 1 $R/bits/long-far.log | cut -c1-100)"
$B/spec-test $F8 $NEW $S/in/long.bin > $R/bits/spec.log 2>&1; rc=$?
say "  시험_추측: rc $rc · $(tail -n 1 $R/bits/spec.log | cut -c1-100)"

say "== 걸음(기준 · 새 × 격자, 번갈아)"
step() {  # step 모듈(base|new) 격자 번
  local m=$1 g=$2 k=$3
  local P=$BASE; [ $m = new ] && P=$NEW
  local t0=$(date +%s)
  $B/jaegi-step $F8 $P $S/in/long.bin 2112 --깊이 640,2048 --행 1,8,16,32,64 --distinct-slots --번 10 --net-grid $g > $R/step/$m-g$g-$k.txt 2>&1; local rc=$?
  say "  $m 격자 $g · $k: rc $rc · $(( $(date +%s) - t0 )) 초 · $(gpu)"
}
for g in 128 8 4 2; do step base $g 1; step new $g 1; done
for g in 128 8 4 2; do
  [ $g = 128 ] && step base $g 2
  step new $g 2
done

say "== 요약"
python3 - $R <<'PY'
import glob, os, re, sys
R = sys.argv[1]
def 읽기(p):
    표, 지금 = {}, None
    for 줄 in open(p, encoding="utf-8", errors="replace"):
        m = re.match(r"깊이 (\d+) 행 (\d+) 그래프 ms ([\d.]+)", 줄)
        if m:
            지금 = (int(m[1]), int(m[2])); 표[지금] = {"걸음": float(m[3])}; continue
        m = re.match(r"\s+([\d.]+) ms \(\s*\d+\) (\S+)$", 줄.rstrip())
        if m and 지금:
            표[지금][m[2]] = float(m[1])
    return 표
측 = {}
for p in sorted(glob.glob(f"{R}/step/*-g*-*.txt")):
    m, g, k = re.match(r"(base|new)-g(\d+)-(\d+)\.txt", os.path.basename(p)).groups()
    측.setdefault((m, int(g)), []).append(읽기(p))
def 평균(m, g, key, 항):
    xs = [t[key][항] for t in 측.get((m, g), []) if key in t and 항 in t[key]]
    return sum(xs) / len(xs) if xs else None
def 커널(m, g, key):
    for 이름 in ("정수조각어텐션넷표4", "정수조각어텐션넷표"):
        v = 평균(m, g, key, 이름)
        if v:
            return 이름, v
    return "", None
격자들 = (128, 8, 4, 2)
키들 = sorted(측[("base", 128)][0])
print("깊이 행 | 걸음 ms: 기준128 · 새 128 · 8 · 4 · 2 | 어텐션 커널 ms: 기준128 · 새 128 · 8 · 4 · 2 | 기준 8 · 4 · 2 (걸음)")
for key in 키들:
    b = 평균("base", 128, key, "걸음")
    ns = [평균("new", g, key, "걸음") for g in 격자들]
    이름, kb = 커널("base", 128, key)
    ks = [커널("new", g, key)[1] for g in 격자들]
    bs = [평균("base", g, key, "걸음") for g in (8, 4, 2)]
    f = lambda xs: " · ".join(f"{x:.2f}" if x else "-" for x in xs)
    print(f"{key[0]} {key[1]} | {b:.2f} · {f(ns)} | {이름[-2:]} {kb:.2f} · {f(ks)} | {f(bs)}")
# 행 수마다 고른 격자 — 두 깊이의 걸음 합이 가장 작은 새 격자
고름 = {}
for 행 in sorted({k[1] for k in 키들}):
    합 = {g: sum(평균("new", g, (d, 행), "걸음") or 1e9 for d in (640, 2048)) for g in 격자들}
    고름[행] = min(합, key=합.get)
print("행 수마다 고른 격자:", 고름)
O2 = True
for key in 키들:
    b, n = 평균("base", 128, key, "걸음"), 평균("new", 고름[key[1]], key, "걸음")
    r = n / b
    if r > 1.01:
        O2 = False
    print(f"  {key[0]} {key[1]}: 격자 {고름[key[1]]} · 걸음 새÷기준 {r:.3f}")
O1 = []
for d in (640, 2048):
    _, kb = 커널("base", 128, (d, 64))
    _, kn = 커널("new", 고름[64], (d, 64))
    if kb and kn:
        O1.append(kn / kb)
print(f"O1(행 64 · 깊이 640 · 2,048 의 어텐션 커널 새(고른 격자)÷기준(격자 128) ≤ 0.85): {' · '.join(f'{x:.3f}' for x in O1)} → {'통과' if len(O1) == 2 and all(x <= 0.85 for x in O1) else '못 미침'}")
print(f"O2(고른 격자의 걸음 새÷기준 ≤ 1.01, 모든 깊이 · 행): {'통과' if O2 else '못 미침'}")
PY
say "== 끝 · $(gpu)"
