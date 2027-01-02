"""LiquidAI LFM3 1.7B Q4_K_M의 닫는 표지와 숫자 경계를 확인한다.

    python -I -X utf8 시험/lfm3대화.py http://127.0.0.1:44639

고정 원본의 SHA-256과 검증 환경은 문서/모델지원작업.md에 있다.
"""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from 도구호출 import post  # noqa: E402


def 검사(주소):
    def 응답(문제, 생각=False, 특수=False):
        요청 = {"model": "geulpu", "messages": [{"role": "user", "content": 문제}],
              "temperature": 0, "max_tokens": 896, "chat_template_kwargs": {"enable_thinking": 생각},
              "geulpu": {"special": 특수}}
        결과 = []
        for 흘림 in [False, True]:
            상태, 몸 = post(주소, dict(요청, stream=흘림), 흘림)
            if 상태 != 200:
                raise RuntimeError(f"대화 HTTP {상태}")
            답 = 몸["choices"][0]
            if 답.get("finish_reason") != "stop":
                raise AssertionError("스스로 응답을 마치지 않았다")
            결과.append(tuple(답["message"].get(k) or "" for k in ("content", "reasoning_content")))
        if 결과[0] != 결과[1]:
            raise AssertionError("일반 응답과 흘림의 본문 또는 생각이 다르다")
        return 결과[0]

    빼기 = "What is 12 - 4? Give only the number."
    원문, 생각 = 응답(빼기, 특수=True)
    if 원문 != "12 - 4 = 8</think>8" or 생각:
        raise AssertionError("원본의 특수 토큰 재현 실패")
    글, 생각 = 응답(빼기)
    if 글 != "12 - 4 = 8\n\n8" or 생각:
        raise AssertionError("이미 닫힌 표지 앞뒤 숫자가 붙었다")
    글, 생각 = 응답("What is 2 + 2? Give only the number.", 생각=True)
    if 글.strip() != "4" or not 생각.strip() or any(t in 글 + 생각 for t in ("<think>", "</think>")):
        raise AssertionError("미리 열린 생각의 분리 실패")
    print("LFM3 1.7B Q4_K_M · 원문 보존 · 닫는 표지의 숫자 경계 · 생각 분리 · 일반과 흘림 일치")


if __name__ == "__main__":
    검사(sys.argv[1].rstrip("/"))
