"""Contract linear layer with the CPU's vector instructions (cpu_layer.c). Same output bits as the existing classes.

CpuLayer    takes the place of CpuLinear     (CPU only: integer part and FP32 accumulation together)
VectorPost  takes the place of ParallelPost  (NPU path: only the FP32 accumulation of ready partial sums)

    linear = CpuLayer(4)
    npu = JoinedPrefill(AdaptiveOutputViewDevice(), finalizer=VectorPost(4), finalizer_executor=ThreadPoolExecutor(1))

Weights are packed once and kept. A packed weight array is made read-only, so changing it in place afterwards
raises an error instead of silently using the old packing.
"""
import ctypes
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from native_post import ROOT, C

DLL = ROOT / '빌드/npu/next-stage/cpu_layer.dll'


def library():
    lib = ctypes.CDLL(str(DLL))
    p, i, q = ctypes.c_void_p, ctypes.c_int, ctypes.c_int64
    lib.geul_cpu_features.argtypes = []
    lib.geul_cpu_features.restype = i
    missing = [name for bit, name in ((1, 'AVX2'), (2, 'FMA'), (4, 'AVX-VNNI')) if not lib.geul_cpu_features() & bit]
    if missing:
        raise RuntimeError('this CPU lacks ' + ', '.join(missing))
    for name, args in (('geul_fma_vec', [p]*4 + [i]*2), ('geul_pack', [p]*2 + [i]*2 + [p]*3),
                       ('geul_layer', [p]*8 + [i]*7), ('geul_finish_vec', [p]*4 + [i]*3 + [q]*3 + [i]*2)):
        getattr(lib, name).argtypes = args
        getattr(lib, name).restype = None
    lib.geul_digits2.argtypes = [p] + [i]*2 + [p]*3
    lib.geul_digits2.restype = i
    return lib


def offset_digits(lib, x, digits):
    """Digits + 128 as unsigned bytes and the block exponents; the values are those of C.자리로."""
    m, k = x.shape
    if digits == 1:
        d, e = C.자리로(x, 1)
        return (d[0] + 128).astype(np.uint8), None, np.ascontiguousarray(e, np.int64)
    lo, hi, e = np.empty((m, k), np.uint8), np.empty((m, k), np.uint8), np.empty((m, k//32), np.int64)
    if lib.geul_digits2(x.ctypes.data, m, k//32, lo.ctypes.data, hi.ctypes.data, e.ctypes.data):
        raise ValueError('activation outside the contract range')
    return lo, hi, e


class CpuLayer:
    def __init__(self, workers=4, budget=1024*1024*1024):
        self.lib = library()
        self.workers = workers
        self.pool = ThreadPoolExecutor(max_workers=workers)
        self.budget = budget
        self.plans = OrderedDict()
        self.bytes = 0
        self.profile = {}

    def prepare(self, q, scales):
        key = (q.ctypes.data, q.shape, scales.ctypes.data)
        if key in self.plans:
            self.plans.move_to_end(key)
            return self.plans[key][0]
        n, k = q.shape
        groups, kb = (n + 15)//16, k//32
        packed = (np.empty(groups*kb*512, np.int8), np.empty(groups*kb*16, np.int32), np.empty(groups*kb*16, np.float32))
        self.lib.geul_pack(q.ctypes.data, scales.ctypes.data, n, kb, *(a.ctypes.data for a in packed))
        size = sum(a.nbytes for a in packed)
        while self.plans and self.bytes + size > self.budget:
            self.bytes -= self.plans.popitem(last=False)[1][1]
        if size <= self.budget:
            # The entry keeps q and scales alive, so their addresses cannot be reused while it exists.
            q.flags.writeable = scales.flags.writeable = False
            self.plans[key] = (packed, size, q, scales)
            self.bytes += size
        return packed

    def __call__(self, x, q, scales, bias, 자리수=2, **kwargs):
        start = time.perf_counter()
        x = np.ascontiguousarray(x, np.float32)
        q = np.ascontiguousarray(q)
        scales = np.ascontiguousarray(scales, np.float32)
        bias = np.ascontiguousarray(bias, np.float32)
        if x.ndim != 2 or q.ndim != 2 or q.dtype != np.int8 or q.shape[1] != x.shape[1] or x.shape[1] % 32 or 자리수 not in (1, 2):
            raise ValueError('invalid contract input')
        m, k = x.shape
        n, kb = q.shape[0], k//32
        if scales.shape != (n, kb) or bias.shape != (n,) or not np.isfinite(x).all():
            raise ValueError('invalid scales, bias or input')
        packed = self.prepare(q, scales)
        prepared = time.perf_counter()
        lo, hi, e = offset_digits(self.lib, x, 자리수)
        out = np.empty((m, n), np.float32)
        groups = (n + 15)//16
        cuts = [groups*i//self.workers for i in range(self.workers + 1)]
        arrays = [a.ctypes.data if a is not None else None for a in (lo, hi, e, *packed, bias, out)]
        split = time.perf_counter()

        def part(i):
            self.lib.geul_layer(*arrays, m, n, kb, cuts[i], cuts[i+1], 자리수, int(C.비정규수버림))

        list(self.pool.map(part, range(self.workers)))
        end = time.perf_counter()
        self.profile = dict(plan_seconds=prepared-start, packing_seconds=split-prepared, layer_seconds=end-split)
        return out

    def close(self):
        self.pool.shutdown(wait=True)


class VectorPost:
    def __init__(self, workers=4):
        self.lib = library()
        self.workers = workers
        self.pool = ThreadPoolExecutor(max_workers=workers)

    def __call__(self, sums, exponents, scales, digits):
        sums = np.asarray(sums)
        m, kb, n = sums.shape
        row, block, item = sums.strides
        if sums.dtype != np.int32 or item != 4 or block % 4 or row != kb*block:
            sums = np.ascontiguousarray(sums, np.int32)          # otherwise read the caller's array in place
            row, block, item = sums.strides
        exponents = np.ascontiguousarray(exponents, np.int64)
        scales = np.asarray(scales, np.float32)
        if exponents.shape != (m, kb) or scales.shape != (n, kb):
            raise ValueError('post shape mismatch')
        if digits not in (1, 2) or n == 0:
            raise ValueError('invalid precision or empty output')
        if exponents.min() < -98 or exponents.max() > 100:
            raise ValueError('exponent outside the contract range')
        by_block = np.ascontiguousarray(scales.T)
        out = np.empty((m, n), np.float32)
        by_rows = m >= self.workers                              # few rows: split the columns instead
        count = m if by_rows else n
        cuts = [count*i//self.workers for i in range(self.workers + 1)]

        def part(i):
            a, b = cuts[i], cuts[i+1]
            if a == b:
                return
            r, c, rows, cols = (a, 0, b-a, n) if by_rows else (0, a, m, b-a)
            self.lib.geul_finish_vec(sums.ctypes.data + r*row + c*4, exponents.ctypes.data + r*kb*8, by_block.ctypes.data + c*4,
                                     out.ctypes.data + (r*n + c)*4, rows, cols, kb, block//4, n, n, 8*digits-3, int(C.비정규수버림))

        list(self.pool.map(part, range(self.workers)))
        return out

    def close(self):
        self.pool.shutdown(wait=True)
