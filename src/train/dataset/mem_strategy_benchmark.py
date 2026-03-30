"""
Dummy benchmark to compare feature-assembly strategies:
1) list append + final concatenate
2) preallocated memmap + slice write

Run from MUA_analysis:
python -m src.train.dataset.mem_strategy_benchmark --help
"""

import argparse
import os
import tempfile
import time
from pathlib import Path

import numpy as np

try:
    import resource
except ImportError:
    resource = None


def parse_args():
    p = argparse.ArgumentParser(description="Benchmark memory/assembly strategies for large feature tensors.")
    p.add_argument("--num-samples", type=int, default=5000, help="Total samples (N)")
    p.add_argument("--channels", type=int, default=256, help="Feature channels (C)")
    p.add_argument("--height", type=int, default=28, help="Feature height (H)")
    p.add_argument("--width", type=int, default=28, help="Feature width (W)")
    p.add_argument("--batch-size", type=int, default=64, help="Batch size")
    p.add_argument("--dtype", choices=["float16", "float32"], default="float16")
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def get_rss_mb():
    if resource is None:
        return None
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # macOS returns bytes, Linux often KB.
    # Heuristic: if very large, assume bytes.
    return (r / (1024 * 1024)) if r > 10**9 else (r / 1024)


def strategy_list_concat(n, c, h, w, bs, dtype, seed):
    rng = np.random.default_rng(seed)
    parts = []
    start = time.perf_counter()
    for i in range(0, n, bs):
        cur = min(bs, n - i)
        batch = rng.standard_normal((cur, c, h, w), dtype=np.float32).astype(dtype, copy=False)
        parts.append(batch)
    mid = time.perf_counter()
    out = np.concatenate(parts, axis=0)
    end = time.perf_counter()
    bytes_final = out.nbytes
    bytes_parts = sum(x.nbytes for x in parts)
    # Rough extra-copy estimate: concat allocates full output and copies all parts once.
    est_extra_copy_bytes = bytes_final
    return {
        "assemble_time_s": mid - start,
        "finalize_time_s": end - mid,
        "total_time_s": end - start,
        "bytes_final": bytes_final,
        "bytes_parts": bytes_parts,
        "est_extra_copy_bytes": est_extra_copy_bytes,
        "result_shape": out.shape,
    }


def strategy_memmap(n, c, h, w, bs, dtype, seed):
    rng = np.random.default_rng(seed)
    tmpdir = tempfile.mkdtemp(prefix="memmap-bench-")
    path = Path(tmpdir) / "features.npy"
    start = time.perf_counter()
    mm = np.lib.format.open_memmap(path, mode="w+", dtype=dtype, shape=(n, c, h, w))
    for i in range(0, n, bs):
        cur = min(bs, n - i)
        batch = rng.standard_normal((cur, c, h, w), dtype=np.float32).astype(dtype, copy=False)
        mm[i : i + cur] = batch
    mid = time.perf_counter()
    del mm  # flush/close handle
    end = time.perf_counter()
    file_size = os.path.getsize(path)
    return {
        "assemble_time_s": mid - start,
        "finalize_time_s": end - mid,
        "total_time_s": end - start,
        "bytes_final": file_size,
        "bytes_parts": 0,
        "est_extra_copy_bytes": 0,
        "result_shape": (n, c, h, w),
        "file_path": str(path),
    }


def fmt_bytes(n):
    gib = n / (1024**3)
    mib = n / (1024**2)
    return f"{mib:.2f} MiB ({gib:.2f} GiB)"


def main():
    args = parse_args()
    dtype = np.float16 if args.dtype == "float16" else np.float32

    print("=== Benchmark config ===")
    print(
        f"N={args.num_samples}, C={args.channels}, H={args.height}, W={args.width}, "
        f"batch={args.batch_size}, dtype={args.dtype}"
    )
    expected_bytes = args.num_samples * args.channels * args.height * args.width * np.dtype(dtype).itemsize
    print(f"Expected final tensor size: {fmt_bytes(expected_bytes)}")
    rss_before = get_rss_mb()
    if rss_before is not None:
        print(f"RSS before: {rss_before:.2f} MiB")

    print("\n--- Strategy A: list + concatenate ---")
    res_a = strategy_list_concat(
        n=args.num_samples,
        c=args.channels,
        h=args.height,
        w=args.width,
        bs=args.batch_size,
        dtype=dtype,
        seed=args.seed,
    )
    rss_after_a = get_rss_mb()
    print(f"assemble_time: {res_a['assemble_time_s']:.3f}s")
    print(f"finalize_time: {res_a['finalize_time_s']:.3f}s")
    print(f"total_time:    {res_a['total_time_s']:.3f}s")
    print(f"final bytes:   {fmt_bytes(res_a['bytes_final'])}")
    print(f"parts bytes:   {fmt_bytes(res_a['bytes_parts'])}")
    print(f"extra-copy est:{fmt_bytes(res_a['est_extra_copy_bytes'])}")
    if rss_after_a is not None:
        print(f"RSS after A:   {rss_after_a:.2f} MiB")

    print("\n--- Strategy B: preallocated memmap ---")
    res_b = strategy_memmap(
        n=args.num_samples,
        c=args.channels,
        h=args.height,
        w=args.width,
        bs=args.batch_size,
        dtype=dtype,
        seed=args.seed,
    )
    rss_after_b = get_rss_mb()
    print(f"assemble_time: {res_b['assemble_time_s']:.3f}s")
    print(f"finalize_time: {res_b['finalize_time_s']:.3f}s")
    print(f"total_time:    {res_b['total_time_s']:.3f}s")
    print(f"final bytes:   {fmt_bytes(res_b['bytes_final'])}")
    print(f"extra-copy est:{fmt_bytes(res_b['est_extra_copy_bytes'])}")
    print(f"memmap file:   {res_b['file_path']}")
    if rss_after_b is not None:
        print(f"RSS after B:   {rss_after_b:.2f} MiB")

    print("\n=== Notes ===")
    print("- Strategy A holds many batch arrays, then allocates full output and copies again at concatenate.")
    print("- Strategy B writes each batch directly to disk-backed array; far lower peak RAM, no final concat copy.")


if __name__ == "__main__":
    main()

