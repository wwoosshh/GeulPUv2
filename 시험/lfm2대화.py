"""LFM2.5 2.6B의 도구 없는 대화. 일반 응답과 SSE에서 생각과 답을 같은 위치에서 나누는지 검사한다.

    python -I -X utf8 시험/lfm2대화.py http://127.0.0.1:44639

원본 채팅 틀은 enable_thinking과 무관하게 생성 직전에 <think>를 연다.
문맥 1,024 이상의 전용 서버를 사용한다. 계산 결과의 정오와 분리 동작은 별도로 판정한다.
"""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from 도구호출 import post  # noqa: E402


def 검사(주소, 일반=None):
    요청 = {"model": "geulpu", "messages": [{"role": "user", "content": "What is 2 + 2? Give only the number."}],
          "temperature": 0, "max_tokens": 960, "chat_template_kwargs": {"enable_thinking": False}}
    if 일반 is None:
        상태, 일반 = post(주소, 요청)
        if 상태 != 200:
            raise RuntimeError(f"일반 응답 HTTP {상태}")
    상태, 흘림 = post(주소, dict(요청, stream=True), True)
    if 상태 != 200:
        raise RuntimeError(f"흘림 응답 HTTP {상태}")
    a, b = 일반["choices"][0], 흘림["choices"][0]
    if a.get("finish_reason") != "stop" or b.get("finish_reason") != "stop":
        raise AssertionError("대화가 정상 종료되지 않았다")
    for 열쇠 in ("content", "reasoning_content"):
        글 = a["message"].get(열쇠)
        if not 글 or not 글.strip() or 글 != b["message"].get(열쇠):
            raise AssertionError(f"{열쇠} 칸이 비었거나 두 응답이 다르다")
        if "<think>" in 글 or "</think>" in 글:
            raise AssertionError(f"{열쇠} 칸에 구분 표지가 남았다")
    print("LFM2.5 2.6B · 일반 응답과 흘림의 답, 생각 분리, 종료 사유 일치", flush=True)


if __name__ == "__main__":
    검사(sys.argv[1].rstrip("/"))
