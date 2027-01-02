"""Phi-3.5 Mini와 EXAONE 4.0 32B의 실제 4,096토큰 초과 입력을 서로 다른 청크 두 개와 캐시로 검사한다.

GPU줄.py 실행 --이름 Phi35-long -- python3 -I 시험/phi3긴문맥.py 서버 모델.gguf 모듈.ptx [--exaone4]
서버는 루프백 임시 포트만 쓰고, 지정한 세 파일은 수정하지 않는다.
"""
import argparse
import json
from pathlib import Path
import socket
import subprocess
import tempfile
import time
import urllib.request


def 요청(주소, 질문):
    자료 = {"model": "geulpu", "messages": [{"role": "user", "content": 질문}],
          "temperature": 0, "max_tokens": 32, "logprobs": True, "top_logprobs": 3}
    req = urllib.request.Request(주소 + "/v1/chat/completions", json.dumps(자료).encode(),
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=480) as 응답:
        결과 = json.load(응답)
    사용 = 결과["usage"]
    선택 = 결과["choices"][0]
    답 = 선택["message"]["content"]
    확률 = 선택["logprobs"]["content"]
    재사용 = 사용["prompt_tokens_details"]["cached_tokens"]
    길이 = 사용["prompt_tokens"]
    print(길이, 재사용, 사용["completion_tokens"], 선택["finish_reason"], repr(답), flush=True)
    if not (4096 < 길이 < 8192 and 선택["finish_reason"] == "stop" and 답.strip() and 확률):
        raise ValueError("긴 입력의 생성 또는 로그확률 확인 실패")
    return (길이, 답, 확률), 재사용


def 검사(인자, 청크, 질문):
    with socket.socket() as 자리:
        자리.bind(("127.0.0.1", 0))
        포트 = 자리.getsockname()[1]
    주소 = f"http://127.0.0.1:{포트}"
    명령 = [str(인자.서버.resolve()), str(인자.모델.resolve()), "--ptx", str(인자.모듈.resolve()),
          "--host", "127.0.0.1", "--port", str(포트), "--ctx", "8192", "--chunk", str(청크), "--slots", "1"]
    with tempfile.TemporaryFile() as 기록:
        서버 = subprocess.Popen(명령, stdin=subprocess.DEVNULL, stdout=기록, stderr=기록)
        try:
            끝 = time.monotonic() + 480
            while time.monotonic() < 끝 and 서버.poll() is None:
                try:
                    with socket.create_connection(("127.0.0.1", 포트), timeout=.5):
                        break
                except OSError:
                    time.sleep(.3)
            else:
                raise RuntimeError("시험 서버 시작 실패")
            처음, 비움 = 요청(주소, 질문)
            다시, 재사용 = 요청(주소, 질문)
            if 비움 != 0 or 재사용 <= 4096 or 처음 != 다시:
                raise ValueError(f"청크 {청크}에서 캐시 재사용 또는 결과 일치 실패")
            return 처음
        finally:
            if 서버.poll() is None:
                서버.terminate()
                try:
                    서버.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    서버.kill()
                    서버.wait()
            기록.seek(0)
            print(기록.read().decode("utf8", "replace")[-600:], flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for 이름 in ("서버", "모델", "모듈"):
        p.add_argument(이름, type=Path)
    p.add_argument("--exaone4", action="store_true", help="32B의 이동 창과 5,120토큰 묶음 경계를 넘는 입력")
    인자 = p.parse_args()
    반복 = 458 if 인자.exaone4 else 380
    질문 = ("Remember that the secret word is ORANGE. Read the notes, then answer the final question.\n"
          + "The train stops at the station and the doors open.\n" * 반복
          + "What was the secret word at the start? Answer only with the word.")
    첫째 = 검사(인자, 256, 질문)
    둘째 = 검사(인자, 512, 질문)
    if 인자.exaone4 and (첫째[0] <= 5120 or 첫째[1].strip().strip(".").upper() != "ORANGE"):
        raise ValueError("EXAONE 32B의 묶음 경계 또는 첫 단어 회상 실패")
    if 첫째 != 둘째:
        raise ValueError("청크에 따라 생성 결과 또는 상위 로그확률이 달라짐")
    print("EXAONE 4.0 32B" if 인자.exaone4 else "Phi-3.5", "긴 입력과 캐시의 답변 · 상위 로그확률 일치", flush=True)


if __name__ == "__main__":
    main()
