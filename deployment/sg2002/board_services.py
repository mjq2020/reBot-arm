"""Bring up the B601-DM control and wrist-video services on an explicit grasp start."""

import os
from pathlib import Path
import socket
import subprocess
import time


BASE = Path("/userdata/rebot-grasp")
CONTROL = BASE / "gripper-guard.zmxsjV"
VIDEO = BASE / "224x126-300ms-575/tools/rebot-vision-1.4.0-riscv64"


def listening(port):
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=0.5):
            return True
    except ConnectionRefusedError:
        return False


def service_exists(binary):
    # The installed armd may be reached through a symlink to a versioned binary.
    for entry in Path("/proc").glob("[0-9]*/exe"):
        try:
            name = Path(os.readlink(entry)).name
        except (FileNotFoundError, PermissionError, ProcessLookupError):
            continue
        if name == binary or name.startswith(binary + "-"):
            return True
    return False


def prepare_can():
    info = subprocess.run(["ip", "-details", "link", "show", "can0"], capture_output=True, text=True)
    if info.returncode:
        raise RuntimeError("Cannot inspect can0: " + info.stderr.strip())
    header = info.stdout.splitlines()[0]
    flags = header.partition("<")[2].partition(">")[0].split(",")
    if "UP" in flags:
        if "bitrate 1000000 " not in info.stdout or "BUS-OFF" in info.stdout:
            raise RuntimeError("can0 is up with an unexpected bitrate or BUS-OFF; check the CAN link")
        return
    args = ["ip", "link", "set", "can0", "up"]
    if "bitrate 1000000 " not in info.stdout:
        args.extend(["type", "can", "bitrate", "1000000"])
    res = subprocess.run(args, capture_output=True, text=True)
    if res.returncode:
        raise RuntimeError("Cannot bring up can0: " + res.stderr.strip())


def ensure_service(name, port, args, cwd, wait, report):
    if listening(port):
        return
    child = None
    if not service_exists(name):
        if name == "armd":
            prepare_can()
            if not (cwd / "assets/reBot-DevArm_gripper.urdf").is_file():
                raise OSError("Missing B601-DM kinematics in " + str(cwd))
        report("starting_board_service", service=name)
        # Route logs to the board's rotated syslog; never inherit the grasp start log.
        logger = subprocess.Popen(["logger", "-t", name + "-grasp"], stdin=subprocess.PIPE,
                                  stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
        try:
            child = subprocess.Popen(args, cwd=cwd, stdin=subprocess.DEVNULL, stdout=logger.stdin,
                                     stderr=subprocess.STDOUT, start_new_session=True)
        finally:
            logger.stdin.close()
    deadline = time.monotonic() + 10
    while not listening(port):
        if child and child.poll() is not None:
            raise RuntimeError(f"{name} exited during startup (status {child.returncode}); see logread")
        if time.monotonic() >= deadline:
            raise RuntimeError(f"{name} exists but port {port} did not become ready; see logread")
        wait(0.15)


def ensure_controller(wait, report):
    # Called only by the executing grasp process under its exclusive lock. Both daemons
    # outlive the grasp process so the independent panel still works after 'stop'.
    ensure_service("armd", 8765, [str(CONTROL / "armd"), "--follower", "rebot-dm",
                   "--follower-port", "can0", "--config", str(CONTROL / "encoder-profile.json"),
                   "--port", "8765", "--episodes-dir", "off", "--log-dir", "off",
                   "--blackbox-dir", "off"], CONTROL, wait, report)


def ensure_camera(wait, report):
    ensure_service("rebot-vision", 8001, [str(VIDEO), "--mode", "off", "--inference", "off",
                   "--stream-fps", "7", "--debug-port", "8001"], BASE, wait, report)
