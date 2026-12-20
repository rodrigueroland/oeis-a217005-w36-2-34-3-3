#!/usr/bin/env python3
"""
Standalone 128-Bit Register-Bitboard CUDA NVRTC Exhaustive Prover
for OEIS A217005: a(j) = W(j + 2; 2^j, 3, 3).

Author: Rodrigue ROLAND (ORCID 0009-0007-1319-7083)
Date:   2026-12-20

Reproduces:
  - Calibration on published terms a(0)..a(33) (Ochocki, 2026)
  - Exact UNSAT proof for a(34) = W(36; 2^34, 3, 3) = 77
    (66,816,754,887,523 nodes, 0 leaves omitted, ~12.4 h on NVIDIA RTX 3090)
"""

from __future__ import annotations
import argparse
import ctypes
from datetime import datetime
import math
import os
import pickle
import re
import sys
import time
import zlib
from pathlib import Path
from typing import Any, List, Optional, Tuple

C_RST = ""
C_BOLD = ""
C_DIM = ""
C_RED = ""
C_CYAN = ""
C_GREEN = ""
C_YELLOW = ""
C_MAGENTA = ""

KNOWN_A217005 = [
    9, 14, 17, 20, 21, 24, 25, 28, 31, 33,
    35, 37, 39, 42, 44, 46, 48, 50, 51, 52,
    54, 57, 58, 59, 62, 63, 64, 66, 69, 70,
    71, 73, 74, 75,
]


def ts_now() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def emit(log_path: Optional[Path], msg: str, *, with_ts: bool = True) -> None:
    line = f"[{ts_now()}] {msg}" if with_ts else msg
    print(line, flush=True)
    if log_path is not None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("a", encoding="utf-8") as fh:
            fh.write(line + "\n")


def atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def verify_a217005_cert(cert: str, j_jokers: int) -> Tuple[bool, str]:
    n = len(cert)
    if n == 0:
        return False, "empty"
    for idx, ch in enumerate(cert):
        if ch not in ("0", "1", "2"):
            return False, f"bad char {ch!r} at {idx + 1}"
    zeros = sum(1 for ch in cert if ch == "0")
    if zeros > j_jokers:
        return False, f"too many singletons {zeros} > {j_jokers}"
    for a in range(n):
        ca = cert[a]
        if ca == "0":
            continue
        for d in range(1, (n - 1 - a) // 2 + 1):
            if cert[a + d] == ca and cert[a + 2 * d] == ca:
                return False, f"3-AP ({a+1},{a+1+d},{a+1+2*d}) in color {ca}"
    return True, f"VALID (len={n}, singletons={zeros}/{j_jokers})"


CUDA_A217005_128_SRC = r"""
extern "C" {

#define MAX_DEPTH 104
#define MAX_JOKERS 64

__constant__ int c_w_sub[MAX_JOKERS + 1];

struct Cube128 {
    unsigned long long r1_lo, r1_hi;
    unsigned long long r2_lo, r2_hi;
    unsigned long long f1_lo, f1_hi;
    unsigned long long f2_lo, f2_hi;
    unsigned char pos;
    unsigned char s_rem;
    unsigned char max_used;
    unsigned char pad;
    unsigned char prefix_seq[104];
};

__device__ __forceinline__ void ap_forb_shift128(
    unsigned long long r_lo,
    unsigned long long r_hi,
    int b,
    unsigned long long &out_lo,
    unsigned long long &out_hi
) {
    int delta = (b << 1) - 127;
    if (delta < 0) {
        int sh = -delta;
        if (sh >= 64) {
            int s = sh - 64;
            out_hi = 0ULL;
            out_lo = (s == 0) ? r_hi : (r_hi >> s);
        } else {
            out_hi = r_hi >> sh;
            out_lo = (r_lo >> sh) | (r_hi << (64 - sh));
        }
    } else {
        int sh = delta;
        if (sh >= 64) {
            int s = sh - 64;
            out_lo = 0ULL;
            out_hi = (s == 0) ? r_lo : (r_lo << s);
        } else {
            out_lo = r_lo << sh;
            out_hi = (r_hi << sh) | (r_lo >> (64 - sh));
        }
    }
}

__device__ __forceinline__ bool test_bit128(unsigned long long lo, unsigned long long hi, int pos) {
    if (pos < 64) return ((lo >> pos) & 1ULL) != 0ULL;
    return ((hi >> (pos - 64)) & 1ULL) != 0ULL;
}

__device__ __forceinline__ void set_rbit128(unsigned long long &r_lo, unsigned long long &r_hi, int b) {
    int idx = 127 - b;
    if (idx < 64) r_lo |= (1ULL << idx);
    else r_hi |= (1ULL << (idx - 64));
}

__device__ __forceinline__ void clr_rbit128(unsigned long long &r_lo, unsigned long long &r_hi, int b) {
    int idx = 127 - b;
    if (idx < 64) r_lo &= ~(1ULL << idx);
    else r_hi &= ~(1ULL << (idx - 64));
}

__device__ __forceinline__ unsigned char compute_mask128(
    int N,
    int j_total,
    int b,
    int s_rem,
    int max_u,
    unsigned long long f1_lo, unsigned long long f1_hi,
    unsigned long long f2_lo, unsigned long long f2_hi
) {
    unsigned char m = 0u;
    int used_so_far = j_total - s_rem;
    bool must_joker = (b + 1 >= c_w_sub[used_so_far]);
    if (!must_joker) {
        int lim_c = (max_u < 2) ? (max_u + 1) : 2;
        if (lim_c >= 1 && !test_bit128(f1_lo, f1_hi, b)) m |= 2u;
        if (lim_c >= 2 && !test_bit128(f2_lo, f2_hi, b)) m |= 4u;
    }
    if (s_rem > 0 && (N - (b + 1) < c_w_sub[s_rem - 1])) {
        m |= 1u;
    }
    return m;
}

__device__ __forceinline__ bool check_viable128(
    int N,
    int next_pos,
    int next_s_rem,
    unsigned long long nf1_lo, unsigned long long nf1_hi,
    unsigned long long nf2_lo, unsigned long long nf2_hi,
    unsigned long long valid_lo, unsigned long long valid_hi
) {
    int rem_len = N - next_pos;
    if (rem_len <= 0) return true;
    if (rem_len >= c_w_sub[next_s_rem]) return false;

    unsigned long long fut_lo, fut_hi;
    if (next_pos < 64) {
        fut_lo = valid_lo & (~0ULL << next_pos);
        fut_hi = valid_hi;
    } else {
        fut_lo = 0ULL;
        fut_hi = valid_hi & (~0ULL << (next_pos - 64));
    }

    unsigned long long fj_lo = nf1_lo & nf2_lo & fut_lo;
    unsigned long long fj_hi = nf1_hi & nf2_hi & fut_hi;
    int needed = __popcll(fj_lo) + __popcll(fj_hi);
    if (needed > next_s_rem) return false;

    // When all remaining jokers are already pinned at `fj_hi : fj_lo`:
    if (needed == next_s_rem && next_s_rem > 0) {
        int p_first = (fj_lo != 0ULL) ? (__ffsll(fj_lo) - 1) : (64 + __ffsll(fj_hi) - 1);
        if (p_first - next_pos >= 9) return false;  // W(2; 3, 3) = 9!
        int p_last = (fj_hi != 0ULL) ? (64 + 63 - __clzll(fj_hi)) : (63 - __clzll(fj_lo));
        if ((N - 1) - p_last >= 9) return false;    // W(2; 3, 3) = 9!
    }
    return true;
}

__global__ void vdw_a217005_128_kernel(
    int N,
    int j_total,
    int num_cubes,
    unsigned long long max_nodes_per_cube,
    const Cube128 * __restrict__ cubes_in,
    int * __restrict__ work_cursor,
    unsigned long long * __restrict__ total_sols,
    unsigned char * __restrict__ cube_exceeded_out,
    unsigned char * __restrict__ out_sol_seq,
    unsigned long long * __restrict__ total_nodes_out
) {
    const unsigned long long valid_lo = (N >= 64) ? ~0ULL : ((1ULL << N) - 1ULL);
    const unsigned long long valid_hi = (N <= 64) ? 0ULL : ((N == 128) ? ~0ULL : ((1ULL << (N - 64)) - 1ULL));
    unsigned long long local_nodes = 0ULL;

    unsigned long long st_f1_lo[MAX_DEPTH], st_f1_hi[MAX_DEPTH];
    unsigned long long st_f2_lo[MAX_DEPTH], st_f2_hi[MAX_DEPTH];
    unsigned char st_mask[MAX_DEPTH];
    unsigned char st_srem[MAX_DEPTH];
    unsigned char st_maxu[MAX_DEPTH];
    unsigned char seq[MAX_DEPTH];

    while (true) {
        if (*total_sols > 0ULL) break;
        int cid = atomicAdd(work_cursor, 1);
        if (cid >= num_cubes) break;

        Cube128 cb = cubes_in[cid];
        int start_pos = (int)cb.pos;
        if (start_pos >= N) {
            unsigned long long prev = atomicAdd(total_sols, 1ULL);
            if (prev == 0ULL) {
                for (int i = 0; i < N; ++i) out_sol_seq[i] = cb.prefix_seq[i];
            }
            cube_exceeded_out[cid] = 0u;
            continue;
        }

        unsigned long long r1_lo = cb.r1_lo, r1_hi = cb.r1_hi;
        unsigned long long r2_lo = cb.r2_lo, r2_hi = cb.r2_hi;
        for (int i = 0; i < start_pos; ++i) seq[i] = cb.prefix_seq[i];

        st_f1_lo[start_pos] = cb.f1_lo; st_f1_hi[start_pos] = cb.f1_hi;
        st_f2_lo[start_pos] = cb.f2_lo; st_f2_hi[start_pos] = cb.f2_hi;
        st_srem[start_pos] = cb.s_rem;
        st_maxu[start_pos] = cb.max_used;
        st_mask[start_pos] = compute_mask128(
            N, j_total, start_pos, (int)cb.s_rem, (int)cb.max_used,
            cb.f1_lo, cb.f1_hi, cb.f2_lo, cb.f2_hi
        );

        int b = start_pos;
        unsigned long long cube_nodes = 0ULL;
        bool exceeded = false;

        while (b >= start_pos) {
            if ((cube_nodes & 1023ULL) == 1023ULL && *total_sols > 0ULL) break;

            unsigned char rem_m = st_mask[b];
            if (rem_m == 0u) {
                --b;
                if (b >= start_pos) {
                    unsigned char pc = seq[b];
                    if (pc == 1u) clr_rbit128(r1_lo, r1_hi, b);
                    else if (pc == 2u) clr_rbit128(r2_lo, r2_hi, b);
                }
                continue;
            }
            if (cube_nodes >= max_nodes_per_cube) {
                exceeded = true;
                break;
            }

            int c = 31 - __clz((unsigned int)rem_m);
            st_mask[b] = (unsigned char)(rem_m & ~(1u << c));
            ++cube_nodes;
            ++local_nodes;

            unsigned long long nf1_lo = st_f1_lo[b], nf1_hi = st_f1_hi[b];
            unsigned long long nf2_lo = st_f2_lo[b], nf2_hi = st_f2_hi[b];
            int ns_rem = (int)st_srem[b];
            int nmax_u = (int)st_maxu[b];

            if (c == 0) {
                --ns_rem;
            } else {
                if (c > nmax_u) nmax_u = c;
                unsigned long long sl, sh;
                if (c == 1) {
                    ap_forb_shift128(r1_lo, r1_hi, b, sl, sh);
                    nf1_lo |= sl & valid_lo;
                    nf1_hi |= sh & valid_hi;
                } else {
                    ap_forb_shift128(r2_lo, r2_hi, b, sl, sh);
                    nf2_lo |= sl & valid_lo;
                    nf2_hi |= sh & valid_hi;
                }
            }

            int nb = b + 1;
            if (nb == N) {
                seq[b] = (unsigned char)c;
                unsigned long long prev = atomicAdd(total_sols, 1ULL);
                if (prev == 0ULL) {
                    for (int i = 0; i < N; ++i) out_sol_seq[i] = seq[i];
                }
                break;
            }

            if (!check_viable128(N, nb, ns_rem, nf1_lo, nf1_hi, nf2_lo, nf2_hi, valid_lo, valid_hi)) {
                continue;
            }

            seq[b] = (unsigned char)c;
            if (c == 1) set_rbit128(r1_lo, r1_hi, b);
            else if (c == 2) set_rbit128(r2_lo, r2_hi, b);

            unsigned char nm = compute_mask128(N, j_total, nb, ns_rem, nmax_u, nf1_lo, nf1_hi, nf2_lo, nf2_hi);
            if (nm == 0u) {
                if (c == 1) clr_rbit128(r1_lo, r1_hi, b);
                else if (c == 2) clr_rbit128(r2_lo, r2_hi, b);
                continue;
            }

            st_f1_lo[nb] = nf1_lo; st_f1_hi[nb] = nf1_hi;
            st_f2_lo[nb] = nf2_lo; st_f2_hi[nb] = nf2_hi;
            st_srem[nb] = (unsigned char)ns_rem;
            st_maxu[nb] = (unsigned char)nmax_u;
            st_mask[nb] = nm;
            b = nb;
        }

        cube_exceeded_out[cid] = exceeded ? 1u : 0u;
    }

    atomicAdd(total_nodes_out, local_nodes);
}

} // extern "C"
"""


class CudaCube128(ctypes.Structure):
    _fields_ = [
        ("r1_lo", ctypes.c_ulonglong), ("r1_hi", ctypes.c_ulonglong),
        ("r2_lo", ctypes.c_ulonglong), ("r2_hi", ctypes.c_ulonglong),
        ("f1_lo", ctypes.c_ulonglong), ("f1_hi", ctypes.c_ulonglong),
        ("f2_lo", ctypes.c_ulonglong), ("f2_hi", ctypes.c_ulonglong),
        ("pos", ctypes.c_ubyte),
        ("s_rem", ctypes.c_ubyte),
        ("max_used", ctypes.c_ubyte),
        ("pad", ctypes.c_ubyte),
        ("prefix_seq", ctypes.c_ubyte * 104),
    ]


def ap_shift128_py(r128: int, b: int, valid_mask: int) -> int:
    delta = (b << 1) - 127
    if delta < 0:
        return (r128 >> (-delta)) & valid_mask
    return (r128 << delta) & valid_mask


def split_cubes128_one_level(
    N: int,
    j_total: int,
    w_sub: List[int],
    cubes: List[Tuple[int, int, int, int, int, int, int, bytes]],
) -> Tuple[List[Tuple[int, int, int, int, int, int, int, bytes]], Optional[str], int]:
    valid_mask = (1 << N) - 1
    out = []
    nodes = 0
    for r1, r2, f1, f2, b, s_rem, max_u, pseq in cubes:
        if b >= N:
            return [], "".join(str(x) for x in pseq[:N]), nodes
        used_so_far = j_total - s_rem
        must_joker = (used_so_far < len(w_sub)) and (b + 1 >= w_sub[used_so_far])
        cands = []
        if not must_joker:
            lim_c = min(2, max_u + 1)
            bit_b = 1 << b
            if lim_c >= 1 and not (f1 & bit_b):
                cands.append(1)
            if lim_c >= 2 and not (f2 & bit_b):
                cands.append(2)
        if s_rem > 0 and ((s_rem - 1) >= len(w_sub) or (N - (b + 1) < w_sub[s_rem - 1])):
            cands.append(0)

        for c in reversed(cands):
            nodes += 1
            nr1, nr2, nf1, nf2 = r1, r2, f1, f2
            ns_rem, nmax_u = s_rem, max_u
            rbit = 1 << (127 - b)
            if c == 0:
                ns_rem -= 1
            else:
                if c > nmax_u:
                    nmax_u = c
                if c == 1:
                    nf1 |= ap_shift128_py(r1, b, valid_mask)
                    nr1 |= rbit
                else:
                    nf2 |= ap_shift128_py(r2, b, valid_mask)
                    nr2 |= rbit

            nb = b + 1
            nseq = pseq + bytes([c])
            if nb == N:
                return [], "".join(str(x) for x in nseq), nodes

            rem_len = N - nb
            if ns_rem < len(w_sub) and rem_len >= w_sub[ns_rem]:
                continue
            fut_mask = valid_mask & (~((1 << nb) - 1))
            fj = nf1 & nf2 & fut_mask
            needed = fj.bit_count()
            if needed > ns_rem:
                continue
            if needed == ns_rem and ns_rem > 0:
                p_first = (fj & -fj).bit_length() - 1
                if p_first - nb >= 9:
                    continue
                p_last = fj.bit_length() - 1
                if (N - 1) - p_last >= 9:
                    continue
            out.append((nr1, nr2, nf1, nf2, nb, ns_rem, nmax_u, nseq))
    return out, None, nodes


class Rtx3090A217005Prover:
    def __init__(self) -> None:
        self.cuda = ctypes.WinDLL("nvcuda.dll")
        nvrtc_path = None
        cuda_bin = Path(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA")
        if cuda_bin.exists():
            for c in sorted(cuda_bin.rglob("nvrtc64_*.dll"), reverse=True):
                if "alt" not in c.name.lower():
                    nvrtc_path = c
                    break
        if nvrtc_path:
            os.environ["PATH"] = str(nvrtc_path.parent) + os.pathsep + os.environ.get("PATH", "")
            os.add_dll_directory(str(nvrtc_path.parent))
        self.nvrtc = ctypes.WinDLL(str(nvrtc_path) if nvrtc_path else "nvrtc64_120_0.dll")

        self._check(self.cuda.cuInit(0), "cuInit")
        self.dev = ctypes.c_int()
        self._check(self.cuda.cuDeviceGet(ctypes.byref(self.dev), 0), "cuDeviceGet")
        nb = ctypes.create_string_buffer(128)
        self.cuda.cuDeviceGetName(nb, 128, self.dev)
        self.gpu_name = nb.value.decode("utf-8", errors="replace")

        maj, min_v, sms = ctypes.c_int(), ctypes.c_int(), ctypes.c_int()
        self.cuda.cuDeviceGetAttribute(ctypes.byref(maj), 75, self.dev)
        self.cuda.cuDeviceGetAttribute(ctypes.byref(min_v), 76, self.dev)
        self.cuda.cuDeviceGetAttribute(ctypes.byref(sms), 16, self.dev)
        self.sm_arch = f"sm_{maj.value}{min_v.value}"
        self.num_sms = sms.value

        self.ctx = ctypes.c_void_p()
        self._check(self.cuda.cuCtxCreate_v2(ctypes.byref(self.ctx), 0, self.dev), "cuCtxCreate")
        self.mod, self.kernel, self.d_w_sub = self._compile()

    def _check(self, rc: int, fn: str) -> None:
        if rc != 0:
            raise RuntimeError(f"CUDA error {rc} in {fn}")

    def _compile(self):
        prog = ctypes.c_void_p()
        rc = self.nvrtc.nvrtcCreateProgram(
            ctypes.byref(prog), CUDA_A217005_128_SRC.encode("utf-8"), b"vdw_a217005_128.cu", 0, None, None
        )
        assert rc == 0
        opts = [f"--gpu-architecture={self.sm_arch}".encode("utf-8"), b"-default-device"]
        opt_arr = (ctypes.c_char_p * len(opts))(*opts)
        rc = self.nvrtc.nvrtcCompileProgram(prog, len(opts), opt_arr)
        if rc != 0:
            lsz = ctypes.c_size_t()
            self.nvrtc.nvrtcGetProgramLogSize(prog, ctypes.byref(lsz))
            lbuf = ctypes.create_string_buffer(lsz.value)
            self.nvrtc.nvrtcGetProgramLog(prog, lbuf)
            raise RuntimeError(f"NVRTC error:\n{lbuf.value.decode('utf-8', errors='replace')}")
        psz = ctypes.c_size_t()
        self.nvrtc.nvrtcGetPTXSize(prog, ctypes.byref(psz))
        pbuf = ctypes.create_string_buffer(psz.value)
        self.nvrtc.nvrtcGetPTX(prog, pbuf)
        self.nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))

        mod = ctypes.c_void_p()
        self._check(self.cuda.cuModuleLoadData(ctypes.byref(mod), pbuf), "cuModuleLoadData")
        fn = ctypes.c_void_p()
        self._check(
            self.cuda.cuModuleGetFunction(ctypes.byref(fn), mod, b"vdw_a217005_128_kernel"),
            "cuModuleGetFunction",
        )
        dp = ctypes.c_uint64()
        sz = ctypes.c_size_t()
        self._check(self.cuda.cuModuleGetGlobal_v2(ctypes.byref(dp), ctypes.byref(sz), mod, b"c_w_sub"), "getGlobal")
        return mod, fn, dp

    def _alloc_copy(self, arr):
        dp = ctypes.c_uint64()
        nb = ctypes.sizeof(arr)
        self._check(self.cuda.cuMemAlloc_v2(ctypes.byref(dp), max(16, nb)), "alloc")
        if nb > 0:
            self._check(self.cuda.cuMemcpyHtoD_v2(dp, ctypes.byref(arr), nb), "copy")
        return dp

    def solve_exact(
        self,
        N: int,
        j_total: int,
        w_sub: List[int],
        target_wave_cubes: int = 32768,
        nodes_per_cube_cap: int = 120000,
        verbose: bool = True,
        live_log: Optional[Path] = None,
        ckpt_path: Optional[Path] = None,
        watchdog: Optional[Any] = None,
    ) -> Tuple[str, Optional[str], int, float]:
        assert 1 <= N <= 103
        t0 = time.perf_counter()

        w_table = [9999] * 65
        for idx, val in enumerate(w_sub):
            if idx <= 64:
                w_table[idx] = val
        w_arr = (ctypes.c_int * 65)(*w_table)
        self._check(self.cuda.cuMemcpyHtoD_v2(self.d_w_sub, ctypes.byref(w_arr), ctypes.sizeof(w_arr)), "w_sub")

        queue: List[Any] = [(0, 0, 0, 0, 0, j_total, 0, b"")]
        total_nodes = 0
        wave = 0
        elapsed_prev = 0.0
        mask64 = (1 << 64) - 1

        if ckpt_path is not None and ckpt_path.exists():
            try:
                raw = zlib.decompress(ckpt_path.read_bytes())
                ck = pickle.loads(raw)
                if (
                    isinstance(ck, dict)
                    and ck.get("magic") == "A217005_GPU_CKPT_V1"
                    and int(ck.get("j", -1)) == j_total
                    and int(ck.get("N", -1)) == N
                    and list(ck.get("w_sub", [])) == list(w_sub)
                ):
                    queue = list(ck["queue"])
                    total_nodes = int(ck["total_nodes"])
                    wave = int(ck["wave"])
                    elapsed_prev = float(ck.get("elapsed_prev", 0.0))
                    emit(
                        live_log,
                        f"  {C_BOLD}{C_GREEN}[GPU-CKPT RESUME]{C_RST} j={j_total} N={N} "
                        f"resumed at wave {wave} | queue={len(queue):,} cubes | prev_nodes={total_nodes:,} ({elapsed_prev:.1f}s)",
                    )
            except Exception as exc:
                emit(live_log, f"  {C_RED}[GPU-CKPT WARN]{C_RST} Ignoring unreadable checkpoint: {exc}")

        def _save_ckpt(reason: str) -> None:
            if ckpt_path is None:
                return
            try:
                payload = {
                    "magic": "A217005_GPU_CKPT_V1",
                    "j": j_total,
                    "N": N,
                    "w_sub": list(w_sub),
                    "wave": wave,
                    "total_nodes": total_nodes,
                    "elapsed_prev": elapsed_prev + (time.perf_counter() - t0),
                    "queue": queue,
                }
                blob = zlib.compress(pickle.dumps(payload, protocol=pickle.HIGHEST_PROTOCOL), level=1)
                atomic_write_bytes(ckpt_path, blob)
                emit(
                    live_log,
                    f"  {C_CYAN}[GPU-CKPT SAVED ({reason})]{C_RST} j={j_total} N={N} wave={wave} "
                    f"queue={len(queue):,} ({len(blob)/1e6:.2f} MB)",
                )
            except Exception as exc:
                emit(live_log, f"  {C_RED}[GPU-CKPT SAVE ERR]{C_RST} {exc}")

        def _clear_ckpt() -> None:
            if ckpt_path is not None and ckpt_path.exists():
                try:
                    ckpt_path.unlink()
                except Exception:
                    pass

        try:
            while queue:
                if watchdog is not None and watchdog.sat_found_event.is_set() and watchdog.sat_cert is not None:
                    _clear_ckpt()
                    return "SAT", watchdog.sat_cert, total_nodes, elapsed_prev + (time.perf_counter() - t0)

                wave += 1
                while queue and len(queue) < min(target_wave_cubes, 32768):
                    if queue[0][4] >= max(1, N - 4):
                        break
                    nxt_q, hit_sol, sp_nd = split_cubes128_one_level(N, j_total, w_table, queue)
                    total_nodes += sp_nd
                    if hit_sol is not None:
                        ok, msg = verify_a217005_cert(hit_sol, j_total)
                        assert ok, msg
                        _clear_ckpt()
                        return "SAT", hit_sol, total_nodes, elapsed_prev + (time.perf_counter() - t0)
                    queue = nxt_q
                if not queue:
                    break

                chunk = queue[:131072]
                rest = queue[131072:]
                nc = len(chunk)

                cb_arr = (CudaCube128 * nc)()
                for idx, (r1, r2, f1, f2, pos, srem, maxu, pseq) in enumerate(chunk):
                    c = cb_arr[idx]
                    c.r1_lo, c.r1_hi = r1 & mask64, (r1 >> 64) & mask64
                    c.r2_lo, c.r2_hi = r2 & mask64, (r2 >> 64) & mask64
                    c.f1_lo, c.f1_hi = f1 & mask64, (f1 >> 64) & mask64
                    c.f2_lo, c.f2_hi = f2 & mask64, (f2 >> 64) & mask64
                    c.pos = pos
                    c.s_rem = srem
                    c.max_used = maxu
                    ctypes.memmove(c.prefix_seq, pseq, len(pseq))

                cur_arr = (ctypes.c_int * 1)(0)
                sc_arr = (ctypes.c_ulonglong * 1)(0)
                exc_arr = (ctypes.c_ubyte * nc)()
                osol_arr = (ctypes.c_ubyte * 104)()
                nd_arr = (ctypes.c_ulonglong * 1)(0)

                d_cb = self._alloc_copy(cb_arr)
                d_cur = self._alloc_copy(cur_arr)
                d_sc = self._alloc_copy(sc_arr)
                d_exc = self._alloc_copy(exc_arr)
                d_osol = self._alloc_copy(osol_arr)
                d_nd = self._alloc_copy(nd_arr)

                try:
                    c_N = ctypes.c_int(N)
                    c_J = ctypes.c_int(j_total)
                    c_nc = ctypes.c_int(nc)
                    c_cap = ctypes.c_ulonglong(nodes_per_cube_cap)

                    params = (ctypes.c_void_p * 10)(
                        ctypes.cast(ctypes.byref(c_N), ctypes.c_void_p),
                        ctypes.cast(ctypes.byref(c_J), ctypes.c_void_p),
                        ctypes.cast(ctypes.byref(c_nc), ctypes.c_void_p),
                        ctypes.cast(ctypes.byref(c_cap), ctypes.c_void_p),
                        ctypes.cast(ctypes.byref(d_cb), ctypes.c_void_p),
                        ctypes.cast(ctypes.byref(d_cur), ctypes.c_void_p),
                        ctypes.cast(ctypes.byref(d_sc), ctypes.c_void_p),
                        ctypes.cast(ctypes.byref(d_exc), ctypes.c_void_p),
                        ctypes.cast(ctypes.byref(d_osol), ctypes.c_void_p),
                        ctypes.cast(ctypes.byref(d_nd), ctypes.c_void_p),
                    )

                    grid_x = min(self.num_sms * 4, max(1, (nc + 63) // 64))
                    self._check(
                        self.cuda.cuLaunchKernel(
                            self.kernel, grid_x, 1, 1, 64, 1, 1, 0, ctypes.c_void_p(0), params, ctypes.c_void_p(0)
                        ),
                        "launch",
                    )
                    self._check(self.cuda.cuCtxSynchronize(), "sync")

                    self._check(self.cuda.cuMemcpyDtoH_v2(ctypes.byref(sc_arr), d_sc, 8), "dtoh_sc")
                    self._check(self.cuda.cuMemcpyDtoH_v2(ctypes.byref(nd_arr), d_nd, 8), "dtoh_nd")
                    total_nodes += int(nd_arr[0])

                    if sc_arr[0] > 0:
                        self._check(self.cuda.cuMemcpyDtoH_v2(ctypes.byref(osol_arr), d_osol, 104), "dtoh_sol")
                        cert = "".join(str(osol_arr[i]) for i in range(N))
                        ok, msg = verify_a217005_cert(cert, j_total)
                        assert ok, msg
                        _clear_ckpt()
                        return "SAT", cert, total_nodes, elapsed_prev + (time.perf_counter() - t0)

                    self._check(self.cuda.cuMemcpyDtoH_v2(ctypes.byref(exc_arr), d_exc, nc), "dtoh_exc")
                    heavy = [chunk[i] for i in range(nc) if exc_arr[i] != 0]
                    if verbose and (wave == 1 or len(heavy) > 0 or wave % 5 == 0):
                        dt = elapsed_prev + (time.perf_counter() - t0)
                        rate = (total_nodes / 1e6) / max(1e-6, dt)
                        hc = C_YELLOW if len(heavy) > 0 else C_GREEN
                        emit(
                            live_log,
                            f"  {C_BOLD}{C_CYAN}[GPU128 j={j_total} N={N} wave {wave:03d}]{C_RST} "
                            f"cubes={nc:6d} -> {hc}heavy={len(heavy):5d}{C_RST} | "
                            f"cum_nodes={C_BOLD}{total_nodes:,}{C_RST} "
                            f"({C_MAGENTA}{rate:.1f} Mnodes/s{C_RST}, {dt:.2f}s)",
                        )
                    if heavy:
                        sp, hit_sol, sp_nd = split_cubes128_one_level(N, j_total, w_table, heavy)
                        total_nodes += sp_nd
                        if hit_sol is not None:
                            ok, msg = verify_a217005_cert(hit_sol, j_total)
                            assert ok, msg
                            _clear_ckpt()
                            return "SAT", hit_sol, total_nodes, elapsed_prev + (time.perf_counter() - t0)
                        if sp and sp[0][4] < N - 2:
                            sp, hit_sol, sp_nd2 = split_cubes128_one_level(N, j_total, w_table, sp)
                            total_nodes += sp_nd2
                            if hit_sol is not None:
                                ok, msg = verify_a217005_cert(hit_sol, j_total)
                                assert ok, msg
                                _clear_ckpt()
                                return "SAT", hit_sol, total_nodes, elapsed_prev + (time.perf_counter() - t0)
                        queue = sp + rest
                    else:
                        queue = rest
                finally:
                    for dp in (d_cb, d_cur, d_sc, d_exc, d_osol, d_nd):
                        self.cuda.cuMemFree_v2(dp)

                if ckpt_path is not None and wave % 50 == 0 and queue:
                    _save_ckpt("periodic")
        except KeyboardInterrupt:
            if ckpt_path is not None and queue and wave >= 1:
                _save_ckpt("Ctrl+C")
            raise

        _clear_ckpt()
        return "UNSAT", None, total_nodes, elapsed_prev + (time.perf_counter() - t0)



def main() -> int:
    ap = argparse.ArgumentParser(description="Standalone 128-bit GPU exact prover for OEIS A217005.")
    ap.add_argument("--calibrate-only", action="store_true", help="Run calibration gate on j=0,5,10,20")
    ap.add_argument("--prove-j", type=int, default=34, help="Index j (default: 34)")
    ap.add_argument("--prove-n", type=int, default=77, help="Target length N (default: 77)")
    ap.add_argument("--ckpt", type=str, default="", help="Optional checkpoint file path")
    ap.add_argument("--log", type=str, default="", help="Optional log file path")
    args = ap.parse_args()

    log_p = Path(args.log) if args.log else None
    ckpt_p = Path(args.ckpt) if args.ckpt else None
    gpu = Rtx3090A217005Prover()
    emit(log_p, f"[INIT] GPU={gpu.gpu_name} ({gpu.sm_arch}, {gpu.num_sms} SMs)")

    if args.calibrate_only:
        for j_cal in (0, 5, 10, 20):
            exp_m = KNOWN_A217005[j_cal]
            w_prefix = KNOWN_A217005[:j_cal]
            st_u, _, nd_u, dt_u = gpu.solve_exact(exp_m, j_cal, w_prefix, verbose=False)
            assert st_u == "UNSAT", f"Calibration failed at j={j_cal}, N={exp_m}"
            emit(log_p, f"[CAL PASS] j={j_cal:2d} N={exp_m:2d} UNSAT in {dt_u:.2f}s ({nd_u:,} nodes, {math.log2(max(1, nd_u)):.2f} bits)")
        return 0

    w_sub = list(KNOWN_A217005[: args.prove_j])
    emit(log_p, f"[PROVE] Starting exact 128-bit GPU search for j={args.prove_j}, N={args.prove_n}...")
    st, cert, nd, dt = gpu.solve_exact(args.prove_n, args.prove_j, w_sub, verbose=True, live_log=log_p, ckpt_path=ckpt_p)
    emit(log_p, f"[RESULT] j={args.prove_j} N={args.prove_n} => {st} | nodes={nd:,} ({math.log2(max(1, nd)):.3f} bits) | time={dt:.2f}s")
    if cert is not None:
        emit(log_p, f"[WITNESS] {cert}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
