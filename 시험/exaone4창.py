"""EXAONE 4.0 32B 정밀 모듈의 이동 창과 묶음 접기를 합성 KV로 대조한다.

python -I -X utf8 시험/GPU줄.py 실행 --이름 exaone4-창 -- python -I -X utf8 시험/exaone4창.py <32B PTX>
실제 40/8 머리의 배치에서 첫 키가 조각과 묶음의 경계를 넘을 때, 한 행씩과 여러 행의 자리와 지수를 모두 본다.
"""
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import 머리128 as H  # noqa: E402

머리, KV, 폭 = 40, 8, 128


class 창판(H.글커널):
    def __init__(self, 경로):
        self.dr = H.시험장치.드라이버()
        mod = self.dr.모듈(Path(경로).read_bytes())
        self.f = {n: self.dr.함수(mod, n) for n in ("창어텐션묶음", "창묶음접기")}

    def 대조(self, q, k, v, 위치, 행수):
        길이 = (위치 + 행수 + 63) // 64 * 64
        묶음 = (길이 + 1023) // 1024
        패딩 = (행수 + 63) // 64 * 64
        d = self.dr

        def 올림(x):
            p = d.할당(x.nbytes)
            d.올리기(p, x)
            return (1, p)

        # 머리 다섯 개가 키와 값을 공유한다. 짝수와 홀수 KV 머리는 서로 다른 값을 쓴다.
        자, 정 = H.q자리바이트(np.tile(q[위치:], (1, 머리)))
        입력 = [올림(자), 올림(np.pad(정.T, ((0, 0), (0, 패딩 - 행수))))]
        키, 키지 = H.C.키캐시(k, 길이)
        값, 값지 = H.C.값캐시(v, 길이)
        입력.extend(올림(np.stack([x] * KV)) for x in (키, 값))
        입력.append(올림(np.stack([키지] * KV)))
        입력.append(올림(np.stack([값지 + (i % 2) for i in range(KV)])))
        상태 = (1, d.할당(행수 * 머리 * 묶음 * 132 * 4))
        정보 = d.할당(2 * 머리 * 4 * 패딩 * 4)
        자리 = d.할당(2 * 행수 * 머리 * 폭)
        치수 = [(0, 행수), (0, 행수), (0, 위치), (0, 길이)]
        self.띄우기("창어텐션묶음", (패딩 // 64 * 머리 * min(묶음, 6), 1), 128, 입력 + [상태] + 치수)
        self.띄우기("창묶음접기", (머리, 행수), 128, [상태, (1, 정보), (1, 자리)] + 치수)
        d.맞추기()
        실제자 = d.내리기(자리, np.empty((2, 행수, 머리 * 폭), np.int8))
        실제정 = d.내리기(정보, np.empty((머리 * 4, 패딩), np.int32))[:, :행수].T
        y = H.C.어텐션(q, k, v, 첫행=위치, 창=4096)
        기대자, 기대정 = H.자리바이트(np.concatenate([y * (1 + (i // 5) % 2) for i in range(머리)], 1))
        np.testing.assert_array_equal(실제자, 기대자)
        np.testing.assert_array_equal(실제정, 기대정)
        print(위치, 행수, 실제자.size + 실제정.size, "칸 일치", flush=True)


def main(경로):
    rng = np.random.default_rng(4096)
    for 위치, 행수 in [(4095, 1), (4096, 1), (4091, 75), (5118, 67), (6143, 1), (7166, 65)]:
        q, k, v = rng.standard_normal((3, 위치 + 행수, 폭)).astype(np.float32)
        # 처음 제외할 키와 처음 포함할 키의 값을 키워 한 칸 차이가 드러나게 한다.
        if 위치 >= 4096:
            v[위치 - 4096:위치 - 4094] *= 128
        판 = 창판(경로)
        try:
            판.대조(q, k, v, 위치, 행수)
        finally:
            판.dr.놓기()


if __name__ == "__main__":
    main(sys.argv[1])
