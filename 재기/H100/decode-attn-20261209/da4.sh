#!/bin/bash
# 대용량처리 '빈 행 건너뛰기'(판단 기준: GeulPUv2 문서/대용량처리.md — 재기 전에 적음): 표 스텝 어텐션(정수조각어텐션넷표 · 넷표4)이 가상 행 8 ~ 15
# 의 몫을 내지 않는 생성기 — 원격 서버의 H100(NVL MIG 3g.47gb, 계정 a.gordillo).
#   1. 빌드: 가지 머리의 kernel-gen · ptx-backend · jaegi-step · t7b · long-test · spec-test(1단계의 고정 판 글 컴파일러 hv1/bin-new/geulc)
#   2. 모듈: 새 = 이 가지의 생성기 qwen3큰 W16 … --빠른 --BF16, 기준 = bf16b32 의 같은 모듈(지금 생성기 — 표 어텐션이 main 과 같다)
#   3. 비트(새 모듈): 시험_7B 다섯 길의 요약 = 87c854a2(da1 · da2 · B3-2), 시험_긴문맥(2,048 · 8,192), 시험_추측
#   4. 걸음(같은 빌드의 재기_걸음, 기준 · 새를 번갈아 두 번): 깊이 640 · 2,048 × 행 1 · 2 · 8 · 16 · 32 · 64 — L1 · L2
# 받는 것 없음. ~/geulpu-woo 안에서만. GPU 의 클럭 · 전력을 2 초마다 적는다.
set -u
NEWB=perf/decode-attn-mma
PIN=66810c5b41e5d9176cc999f754d2e486cb6cce67
Q3SUM=87c854a22b117c89
W=~/geulpu-woo
R=$W/dattn4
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
for f in $GC $F8 $S/mod/q3.json $S/mod/q3-base.name $S/in/long.bin $S/in/t7b-q3.bin; do [ -e $f ] || { say "멈춤: $f 가 없다"; exit 2; }; done
export GIT_CONFIG_GLOBAL=/tmp/woo-gitconfig          # 고정 판을 보기 전에(다른 사용자의 저장소 — safe.directory 없이는 git 이 읽지 않는다 — 첫 실행이 여기서 멈췄다)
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
BASE=$S/mod/$(cat $S/mod/q3-base.name).ptx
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
O=$R/bits/t7b
rm -rf $O; mkdir -p $O
$B/t7b $F8 $NEW $S/in/t7b-q3.bin $O > $O.log 2>&1; rc=$?
rm -f $O/*.bin
SUM=$(sha256sum < $O/요약.txt 2> /dev/null | cut -c1-16)
say "  t7b: rc $rc · $(tail -n 1 $O.log | cut -c1-70) · 요약 $SUM · $([ "$SUM" = $Q3SUM ] && echo 같음 || echo 다름)"
$B/long-test $F8 $NEW $S/in/long.bin 9216 2048,8192 > $R/bits/long.log 2>&1; rc=$?
say "  시험_긴문맥: rc $rc · $(tail -n 1 $R/bits/long.log | cut -c1-100)"
$B/spec-test $F8 $NEW $S/in/long.bin > $R/bits/spec.log 2>&1; rc=$?
say "  시험_추측: rc $rc · $(tail -n 1 $R/bits/spec.log | cut -c1-100)"

say "== 걸음(기준 · 새 번갈아 두 번)"
for k in 1 2; do
  for m in base new; do
    P=$BASE; [ $m = new ] && P=$NEW
    t0=$(date +%s)
    $B/jaegi-step $F8 $P $S/in/long.bin 2112 --깊이 640,2048 --행 1,2,8,16,32,64 --distinct-slots --번 10 > $R/step/$m-$k.txt 2>&1; rc=$?
    say "  $m $k: rc $rc · $(( $(date +%s) - t0 )) 초 · $(gpu)"
  done
done

say "== 요약"
python3 - $R <<'PY'
import re, sys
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
측 = {m: [읽기(f"{R}/step/{m}-{k}.txt") for k in (1, 2)] for m in ("base", "new")}
def 평균(m, key, 항):
    xs = [t[key].get(항) for t in 측[m] if key in t and 항 in t[key]]
    return sum(xs) / len(xs) if xs else None
L2 = True
print("깊이 행 | 걸음 기준 · 새 ms · 새÷기준 | 어텐션 커널(넷표 · 넷표4) 기준 · 새 ms · 새÷기준")
for key in sorted(측["base"][0]):
    b, n = 평균("base", key, "걸음"), 평균("new", key, "걸음")
    커 = "정수조각어텐션넷표4" if 평균("base", key, "정수조각어텐션넷표4") else "정수조각어텐션넷표"
    kb, kn = 평균("base", key, 커), 평균("new", key, 커)
    if b and n and n / b > 1.01:
        L2 = False
    print(f"{key[0]} {key[1]} | {b:.3f} · {n:.3f} · {n / b:.3f} | {커[-2:]} {kb if kb else 0:.3f} · {kn if kn else 0:.3f} · {(kn / kb) if kb and kn else 0:.3f}")
L1 = []
for d in (640, 2048):
    kb, kn = 평균("base", (d, 64), "정수조각어텐션넷표4"), 평균("new", (d, 64), "정수조각어텐션넷표4")
    if kb and kn:
        L1.append(kn / kb)
print(f"L1(행 64 · 깊이 640 · 2,048 의 넷표4 새÷기준 ≤ 0.88): {' · '.join(f'{x:.3f}' for x in L1)} → {'통과' if L1 and all(x <= 0.88 for x in L1) else '못 미침'}")
print(f"L2(걸음 새÷기준 ≤ 1.01, 모든 깊이 · 행): {'통과' if L2 else '못 미침'}")
PY
say "== 끝 · $(gpu)"
