"""Concurrency sweep: launch N independent training workers on ONE GPU and sum
their throughput. The model is tiny/latency-bound, so aggregate samples/s should
rise with N until SM/memory saturate. Tells us how many runs to pack per H200.

  CUDA_VISIBLE_DEVICES=0 python3 concurrency_sweep.py
"""
import subprocess, sys, os, re

HERE = os.path.dirname(os.path.abspath(__file__))
levels = [1, 2, 4, 6, 8]
WIN = 18

print("N\tworkers_ok\taggregate_samples/s\tper_worker_avg", flush=True)
for N in levels:
    procs = [subprocess.Popen([sys.executable, "bench_concurrent.py", str(k), str(WIN)],
                              cwd=HERE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              env={**os.environ})
             for k in range(N)]
    total, ok = 0, 0
    for p in procs:
        out = p.communicate()[0].decode()
        m = re.search(r"([\d,]+)\s*samples/s", out)
        if m:
            total += int(m.group(1).replace(",", "")); ok += 1
        else:
            # surface the first error line for debugging
            err = [l for l in out.splitlines() if l.strip()][-1:] or ["(no output)"]
            print(f"  worker error: {err[0][:100]}", flush=True)
    avg = total // ok if ok else 0
    print(f"{N}\t{ok}\t{total:,}\t{avg:,}", flush=True)
