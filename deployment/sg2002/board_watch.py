"""Read-only, live output of the resident SG2002 policy. Linux abstract Unix datagrams."""

from datetime import datetime, timezone
import json
from pathlib import Path
import socket


ADDRESS = b"\0isaac-grasp-output"
sender = None


def publish(record):
    global sender
    try:
        if sender is None:
            sender = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
            sender.setblocking(False)
        sender.sendto(json.dumps(record, allow_nan=False).encode(), ADDRESS)
    except OSError:
        pass  # Absent or slow observers cannot delay a control step.


def display(record):
    stamp = datetime.fromtimestamp(record["time"], timezone.utc).strftime("%H:%M:%S.%f")[:-3]
    if record["phase"] != "prediction":
        return f"{stamp}  {record['phase']}  " + " ".join(
            f"{k}={v}" for k, v in record.items() if k not in ("phase", "time", "pid")
        )
    raw = " ".join(f"{v:+9.5f}" for v in record["raw"])
    xyz = " ".join(f"{1000*v:6.1f}" for v in record["xyz"])
    return (f"{stamp} {record['step']:5} {raw}   {record['threshold']:+.2f}   "
            f"{record['hits']}/{record['needed']}   {xyz}   "
            f"{record.get('decision', 'valid' if record['valid'] else 'discarded')}")


def watch():
    with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as receiver:
        try:
            receiver.bind(ADDRESS)
        except OSError as exc:
            raise SystemExit(f"Cannot open monitor (only one live viewer per device): {exc}")
        try:
            print(display(json.loads(Path("/tmp/isaac-grasp-status.json").read_text())), flush=True)
        except FileNotFoundError:
            pass
        print("UTC           step   delta_x   delta_y   delta_z delta_yaw   handoff    enable   "
              "limit   hits      x_mm   y_mm   z_mm   decision", flush=True)
        while True:
            print(display(json.loads(receiver.recv(16384))), flush=True)


if __name__ == "__main__":
    try:
        watch()
    except (KeyboardInterrupt, BrokenPipeError):
        pass
