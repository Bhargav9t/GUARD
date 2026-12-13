"""Live monitor for background CIFAKE training runs."""

import argparse
import os
from pathlib import Path
import re
import subprocess
import time
from typing import Optional

EPOCH_LINE_RE = re.compile(
    r"Epoch\s+(\d+)/(\d+)\s+\|\s+Train Loss:\s+([\d.]+)\s+\|\s+Train Acc:\s+([\d.]+)%\s+\|\s+"
    r"Val Loss:\s+([\d.]+)\s+\|\s+Val Acc:\s+([\d.]+)%\s+\|\s+LR:\s+([^\s]+)\s+\|\s+Time:\s+([\d.]+)s(.*)"
)


def _is_pid_running(pid: int) -> bool:
    if pid <= 0:
        return False
    if os.name == "nt":
        res = subprocess.run(
            ["tasklist", "/FI", f"PID eq {pid}", "/NH"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        return str(pid) in res.stdout
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def _gpu_summary() -> str:
    try:
        res = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if res.returncode == 0 and res.stdout.strip():
            name, util, mem_u, mem_t, temp = [x.strip() for x in res.stdout.strip().splitlines()[0].split(",")]
            return f"{name} | Util: {util}% | VRAM: {mem_u}/{mem_t} MiB | Temp: {temp}C"
    except Exception:
        pass
    return "GPU telemetry unavailable"


def render_status(ckpt_path: Path, tail_lines: int = 8) -> bool:
    stem = ckpt_path.stem
    log_path = ckpt_path.with_name(f"{stem}_train.log")
    cfg_path = ckpt_path.with_name(f"{stem}_config.json")
    manifest_path = ckpt_path.with_name(f"{stem}_split_manifest.json")
    pid_path = ckpt_path.with_name(f"{stem}.pid")

    pid: Optional[int] = None
    running = False
    if pid_path.is_file():
        try:
            pid = int(pid_path.read_text(encoding="utf-8").strip())
            running = _is_pid_running(pid)
        except ValueError:
            pass

    lines = log_path.read_text(encoding="utf-8", errors="ignore").splitlines() if log_path.is_file() else []
    epochs = [m.groups() for line in lines if (m := EPOCH_LINE_RE.search(line))]
    completed = any("[SUCCESS]" in line for line in lines)

    state = "COMPLETED" if completed else ("RUNNING" if running else ("NOT STARTED / STOPPED"))
    print("=" * 78)
    print(f"CIFAKE TRAINING MONITOR | Status: {state}" + (f" (PID={pid})" if pid else ""))
    print(f"GPU    : {_gpu_summary()}")
    print(f"Files  : ckpt={ckpt_path.exists()} | cfg={cfg_path.exists()} | manifest={manifest_path.exists()} | log={log_path.exists()}")
    if epochs:
        total_epochs = int(epochs[-1][1])
        done_epochs = len(epochs)
        avg_sec = sum(float(e[7]) for e in epochs) / done_epochs
        rem_min = ((total_epochs - done_epochs) * avg_sec) / 60.0
        best_acc = max(float(e[5]) for e in epochs)
        best_loss = min(float(e[4]) for e in epochs)
        print(
            f"Epochs : {done_epochs}/{total_epochs} | Best Val Acc: {best_acc:.2f}% | "
            f"Best Val Loss: {best_loss:.4f} | Avg: {avg_sec:.1f}s/ep | ETA: {rem_min:.1f} min"
        )
        for e in epochs[-5:]:
            print(f"  Ep {int(e[0]):02d}/{int(e[1]):02d} | TrLoss={e[2]} TrAcc={e[3]}% | ValLoss={e[4]} ValAcc={e[5]}% | {e[7]}s{e[8]}")
    else:
        print("Epochs : waiting for epoch 1 completion...")

    if lines:
        print(f"--- Last {min(tail_lines, len(lines))} log lines ---")
        for tail in lines[-tail_lines:]:
            print(f"  {tail}")
    print("=" * 78)
    return not completed and running


def main() -> None:
    parser = argparse.ArgumentParser(description="Monitor background CIFAKE training progress.")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/cifake_spatial_128.pth", help="Target checkpoint path.")
    parser.add_argument("--watch", action="store_true", help="Continuously refresh until training finishes.")
    parser.add_argument("--interval", type=int, default=15, help="Refresh interval in seconds when --watch is active.")
    parser.add_argument("--tail", type=int, default=8, help="Trailing log lines to display.")
    args = parser.parse_args()

    ckpt = Path(args.checkpoint)
    if not args.watch:
        render_status(ckpt, tail_lines=args.tail)
        return

    try:
        while render_status(ckpt, tail_lines=args.tail):
            time.sleep(max(2, args.interval))
    except KeyboardInterrupt:
        print("Monitor stopped.")


if __name__ == "__main__":
    main()
