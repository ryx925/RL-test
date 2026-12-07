"""Pause between GPU work units until a warm training device cools down."""
import os
import shutil
import subprocess
import time


class CoolingDeadline(Exception):
    """The training window ended before another GPU work unit could start."""


class ThermalGuard:
    def __init__(self, pause_at_c, resume_at_c, deadline, update):
        if not 0 < resume_at_c < pause_at_c:
            raise ValueError("Require 0 < resume temperature < pause temperature")
        self.pause_at_c = pause_at_c
        self.resume_at_c = resume_at_c
        self.deadline = deadline
        self.update = update
        self.smi = shutil.which("nvidia-smi") or "/usr/lib/wsl/lib/nvidia-smi"
        self.device = (os.environ.get("CUDA_VISIBLE_DEVICES") or "0").split(",")[0]

    def temperature(self):
        raw = subprocess.check_output(
            [self.smi, "--id=" + self.device, "--query-gpu=temperature.gpu",
             "--format=csv,noheader,nounits"], text=True, timeout=5,
        )
        return int(raw.strip())

    def __call__(self, phase):
        if time.time() >= self.deadline:
            raise CoolingDeadline()
        degrees = self.temperature()
        if degrees < self.pause_at_c:
            return
        start = time.monotonic()
        while degrees > self.resume_at_c:
            self.update(phase="cooling", waiting_for_phase=phase, gpu_temp_c=degrees)
            remaining = self.deadline - time.time()
            if remaining <= 0:
                raise CoolingDeadline()
            time.sleep(min(5, remaining))
            if time.time() >= self.deadline:
                raise CoolingDeadline()
            degrees = self.temperature()
        self.update(phase=phase, waiting_for_phase=None, gpu_temp_c=degrees,
                    last_cooling_seconds=round(time.monotonic() - start, 2))
