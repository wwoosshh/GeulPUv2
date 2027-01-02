"""Phi-3.5 Mini LongRoPE. GPU의 생성 · 점수 기록을 앱에서 내보내고 CPU와 대조한다.

GPU줄.py 실행 --이름 Phi35-repro -- python3 -I phi3재현.py 기록 서버 모델.gguf 모듈.ptx 기록.json
python -I -X utf8 시험/phi3재현.py 내보내기 GeulPU.exe 기록.json 재현.json
python -I -X utf8 도구/repro_check.py 재현.json 모델.gguf
"""
import argparse
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import socket
import subprocess
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request


@contextmanager
def 띄우기(명령):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        포트 = s.getsockname()[1]
    with tempfile.TemporaryFile() as 로그:
        p = subprocess.Popen([*명령, "--port", str(포트)], stdout=로그, stderr=subprocess.STDOUT,
                             stdin=subprocess.DEVNULL)
        try:
            끝 = time.monotonic() + 480
            while time.monotonic() < 끝 and p.poll() is None:
                try:
                    with socket.create_connection(("127.0.0.1", 포트), timeout=.5):
                        break
                except OSError:
                    time.sleep(.3)
            else:
                raise RuntimeError("시험 서버가 시작되지 않았다")
            yield f"http://127.0.0.1:{포트}"
        finally:
            if p.poll() is None:
                p.terminate()
                try:
                    p.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    p.kill()
                    p.wait()
            로그.seek(0)
            print(로그.read().decode("utf8", "replace")[-360:], flush=True)


def 기록(a):
    h = hashlib.sha256()
    with a.모델.open("rb") as f:
        while b := f.read(8 << 20):
            h.update(b)
    입력 = [13483, 22710, 13612, 11057, 550, 12302, 19190, 21117]
    결과 = {}
    for 길이, 개수 in [(8192, 3), (4096, 5)]:
        명령 = [str(a.서버.resolve()), str(a.모델.resolve()), "--ptx", str(a.모듈.resolve()),
              "--host", "127.0.0.1", "--ctx", str(길이), "--chunk", "64", "--slots", "1"]
        서버 = {"sha256": h.hexdigest(), "precision": "exact", "layer": "cuda", "rope_context": 길이}
        with 띄우기(명령) as 주소:
            def 실행(요청):
                req = urllib.request.Request(주소 + "/v1/completions", json.dumps(요청).encode(),
                                             {"Content-Type": "application/json"})
                with urllib.request.urlopen(req, timeout=480) as r:
                    return {"server": 서버, "request": 요청, "response": json.load(r)}

            if 길이 == 8192:
                결과["생성"] = 실행({"prompt": 입력, "temperature": 0, "max_tokens": 3, "seed": 17,
                                  "geulpu": {"logit_hash": True, "prompt_tokens": True}})
                g = 결과["생성"]["response"]["geulpu"]
                if not g["tokens"] or g["prompt_tokens"] != 입력:
                    raise ValueError("입력 또는 생성 토큰이 다르다")
            # 같은 파일 · 같은 토큰, 다른 표에서 후보 수가 더 큰 점수를 우선하지 않아야 한다.
            점수 = 실행({"prompt": 입력 + g["tokens"], "echo": True, "max_tokens": 0, "logprobs": 개수,
                       "geulpu": {"echo_from": len(입력), "top_logprobs": 개수, "logit_hash": True}})
            해시 = 점수["response"]["geulpu"]["prompt_logit_hashes"]
            if len(해시) != len(g["tokens"]) or (해시 == g["logit_hashes"]) != (길이 == 8192):
                raise ValueError(f"문맥 {길이}의 생성 및 점수 로짓 비교 실패")
            결과[str(길이)] = 점수
            print(길이, g["tokens"], 해시, flush=True)
    with a.기록.open("x", encoding="utf8") as f:
        json.dump(결과, f, ensure_ascii=False)


def 내보내기(a):
    기록들 = json.loads(a.기록.read_text(encoding="utf8"))
    생성 = 기록들["생성"]
    해시 = 생성["response"]["geulpu"]["logit_hashes"]
    if (기록들["8192"]["response"]["geulpu"]["prompt_logit_hashes"] != 해시 or
            기록들["4096"]["response"]["geulpu"]["prompt_logit_hashes"] == 해시):
        raise ValueError("두 표의 점수 기록을 확인해야 한다")
    with tempfile.TemporaryDirectory() as 임시:
        폴더 = Path(임시)
        자료 = 폴더 / "data"
        자료.mkdir()
        with 띄우기([str(a.앱.resolve()), "--data", str(자료), "--no-open"]) as 주소:
            경로 = 주소 + "/api/experiments/repro?" + urllib.parse.urlencode({"path": str(폴더), "run": "answer"})
            def 시험(점수들):
                항목 = []
                for 이름, 실행 in [("answer", 생성), *점수들]:
                    파일 = 폴더 / (이름 + ".json")
                    파일.write_text(json.dumps(실행, ensure_ascii=False), encoding="utf8")
                    항목.append({"id": 이름, "operation": "run.complete" if 이름 == "answer" else "run.score",
                               "kind": "generate" if 이름 == "answer" else "score", "record": 파일.name})
                (폴더 / "experiment.json").write_text(json.dumps({"id": "longrope", "runs": 항목}), encoding="utf8")
                with urllib.request.urlopen(경로, timeout=30) as 응답:
                    return json.load(응답)

            짧은 = ("short", 기록들["4096"])
            긴 = ("long", 기록들["8192"])
            재현 = 시험([짧은, 긴])
            if (재현["format"] != "geulpu-capsule/1" or 재현["made_on"]["rope_context"] != 8192
                    or 재현["result"]["logit_hashes"] != 해시 or 재현["result"]["tokens"] != 생성["response"]["geulpu"]["tokens"]):
                raise ValueError("재현 파일에 다른 LongRoPE 표의 점수가 섞였다")
            try:
                시험([짧은])
            except urllib.error.HTTPError as e:
                if e.code != 409:
                    raise
            else:
                raise ValueError("짧은 표의 점수만으로 긴 표의 재현 파일을 만들었다")
    with a.재현.open("x", encoding="utf8") as f:
        json.dump(재현, f, ensure_ascii=False)
    print("긴 표 선택 및 짧은 표 단독 거부 통과", 해시)


def main():
    p = argparse.ArgumentParser()
    명령 = p.add_subparsers(required=True)
    for 이름, 인자들 in [("기록", ("서버", "모델", "모듈", "기록")), ("내보내기", ("앱", "기록", "재현"))]:
        q = 명령.add_parser(이름)
        for 인자 in 인자들:
            q.add_argument(인자, type=Path)
        q.set_defaults(실행=이름)
    a = p.parse_args()
    if a.실행 == "기록":
        기록(a)
    else:
        내보내기(a)


if __name__ == "__main__":
    main()
