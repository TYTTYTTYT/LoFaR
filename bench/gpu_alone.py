"""Helpers for timing on a shared machine: wait until this process is the only one on its GPU (a kernel timed next to another
process is not a measurement), and sample the GPU's clock, power and throttle state while something runs."""
import os
import subprocess
import threading
import time

import torch


def _gpu():
    return os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0]


def _smi(*q):
    return subprocess.run(["nvidia-smi", *q, "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout


def wait_alone(timeout=90):
    """Returns the seconds waited; creates the CUDA context first, so that this process is listed on the GPU."""
    torch.zeros(1, device="cuda")
    uuid = _smi("-i", _gpu(), "--query-gpu=uuid").strip()
    t0 = time.time()
    while time.time() - t0 < timeout:
        n = sum(uuid in l for l in _smi("--query-compute-apps=gpu_uuid,pid").splitlines())
        if n <= 1:
            return time.time() - t0
        time.sleep(2)
    raise RuntimeError(f"another process stayed on GPU {_gpu()} for {timeout} s")


class Sampler:
    """with Sampler() as s: ...; s.summary() -> median SM clock (MHz), median power (W), share of samples with a throttle reason."""

    def __init__(self, period_ms=100):
        self.period, self.rows, self._stop = period_ms, [], threading.Event()

    def _run(self):
        p = subprocess.Popen(["nvidia-smi", "-i", _gpu(), "--query-gpu=clocks.sm,power.draw,clocks_event_reasons.active,utilization.gpu",
                              "--format=csv,noheader,nounits", "-lms", str(self.period)], stdout=subprocess.PIPE, text=True)
        try:
            for line in p.stdout:
                if self._stop.is_set():
                    break
                try:
                    c, w, r, u = [x.strip() for x in line.split(",")]
                    self.rows.append((float(c), float(w), int(r, 16), float(u)))
                except ValueError:
                    pass
        finally:
            p.kill()

    def __enter__(self):
        self.t = threading.Thread(target=self._run, daemon=True); self.t.start()
        return self

    def __exit__(self, *a):
        self._stop.set(); self.t.join(timeout=2)

    def summary(self):
        if not self.rows:
            return None
        med = lambda i: sorted(r[i] for r in self.rows)[len(self.rows) // 2]
        return dict(samples=len(self.rows), clock_mhz=med(0), power_w=med(1), util=med(3),
                    power_cap_share=sum(bool(r[2] & 0x4) for r in self.rows) / len(self.rows),
                    any_reason_share=sum(bool(r[2] & ~0x1) for r in self.rows) / len(self.rows))
