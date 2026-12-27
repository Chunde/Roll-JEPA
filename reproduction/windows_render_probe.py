"""Time one LIBERO episode through the native Windows NVIDIA GLFW context."""

import os
from pathlib import Path
import sys
import time


def main():
    staging = Path(os.environ.get("WIN_RENDER_ROOT", r"D:\roll-jepa-render\out"))
    sys.path.insert(0, str(staging))
    import render_224

    suite = "libero_goal"
    raw_path = sorted((render_224.RAW / suite).glob("*_demo.hdf5"))[0]
    stop = int(os.environ.get("PROBE_STOP", "1"))
    started = time.monotonic()
    render_224.generate(suite, raw_path, 0, stop)
    print(f"{stop} episodes elapsed={time.monotonic() - started:.2f}s", flush=True)


if __name__ == "__main__":
    main()
