"""구조 회귀의 중복 생성과 오류 전달을 실제 GPU 없이 검사한다."""

import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import 구조회귀 as 회귀


class 모듈공유시험(unittest.TestCase):
    def 실행(self, 경우, 실패=False):
        with tempfile.TemporaryDirectory() as tmp:
            폴더 = Path(tmp)
            for _, 파일, _, _ in 경우:
                경로 = 폴더 / 파일
                경로.parent.mkdir(exist_ok=True, parents=True)
                경로.touch()
            생성, 시험 = [], []
            def 돌리기(명령, 기록):
                if Path(명령[0]).stem == "커널생성":
                    생성.append(명령)
                    return 0, ""
                if Path(명령[0]).stem == "ptx-backend":
                    if 실패 and Path(기록).parent.name == "첫째":
                        return 1, "시험 오류"
                    Path(명령[명령.index("-o") + 1]).write_bytes(b"PTX")
                    return 0, ""
                self.assertTrue(Path(명령[-3]).is_file())
                self.assertTrue(Path(명령[-2]).is_file())
                시험.append(명령)
                (Path(명령[-1]) / "요약.txt").write_text("모두 같음 1", encoding="utf-8")
                return 0, ""

            기준 = 폴더 / "기준.json"
            argv = ["구조회귀.py", "--모델", tmp, "--작업", str(폴더 / "작업"), "--기준", str(기준), "--쓰기", "--ptx-target", "sm_70"]
            with patch.object(sys, "argv", argv), contextlib.redirect_stdout(io.TextIOWrapper(io.BytesIO(), encoding="utf-8")), patch.multiple(
                회귀, 도구들={}, 빌드=lambda *args: None, 경우들=경우, 돌리기=돌리기, 어휘수=lambda *args: 128256
            ):
                rc = 회귀.main()
            return rc, 생성, 시험, json.loads(기준.read_text("utf-8"))

    def test_전체(self):
        경우 = 회귀.경우들
        rc, 생성, 시험, 결과 = self.실행(경우)
        self.assertEqual(rc, 0)
        self.assertEqual(len(생성), len({(모듈, 인자) for _, _, 모듈, 인자 in 경우}))
        self.assertEqual(len({x[-1] for x in 시험}), len(경우))
        self.assertEqual(set(결과), {x[0] for x in 경우})

    def test_공유실패와_인자구분(self):
        경우 = [("첫째", "1.gguf", "같음", "K"), ("둘째", "2.gguf", "같음", "K"),
              ("셋째", "3.gguf", "같음", "K --빠른"), ("넷째", "4.gguf", "다름", "K")]
        rc, 생성, 시험, 결과 = self.실행(경우, 실패=True)
        self.assertEqual((rc, len(생성), len(시험)), (1, 3, 2))
        self.assertEqual({k for k, v in 결과.items() if "오류" in v}, {"첫째", "둘째"})


if __name__ == "__main__":
    unittest.main()
