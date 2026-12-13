#!/usr/bin/env python3
"""Fork check: run the conversation app on the simulated robot and record every network call it makes.

Starts the local-first daemon in mockup simulation, then the app with its
default settings (nothing set in the environment, as on a fresh robot) for
60 s under ``strace``. The app must stay on the local network: the robot's own
API, the local voice server address, its own settings page, mDNS. A DNS
lookup, an internet address or a proxy fails the check and is listed with
what the app logged.

Audio and video are off (``no_media``): CI machines have no WebRTC plugin. That
covers start-up, tool loading and the voice-backend connection, not a live
conversation.

    python fork/ci/app_check.py --out fork-ci-output
    python fork/ci/app_check.py --online      # self-test: Pollen's online behaviour must FAIL
"""

import os
import re
import sys
import time
import shutil
import signal
import socket
import argparse
import tempfile
import ipaddress
import subprocess
from pathlib import Path


DAEMON_PORT = 8000
APP_SECONDS = 60
SOCKADDR = re.compile(
    r"(?P<call>connect|sendto|sendmsg|sendmmsg|bind)\(.*?sa_family=AF_INET6?, "
    r"sin6?_port=htons\((?P<port>\d+)\),.*?(?:inet_addr\(\"(?P<v4>[^\"]+)\"\)|inet_pton\(AF_INET6, \"(?P<v6>[^\"]+)\"\))"
)
APP_RUNNER = """
import reachy_mini_conversation_app.main as m
m.ReachyMiniConversationApp.request_media_backend = "no_media"
m.ReachyMiniConversationApp().wrapped_run()
"""


def daemon_up() -> bool:
    """Return True once the daemon answers on its API port."""
    try:
        with socket.create_connection(("127.0.0.1", DAEMON_PORT), timeout=1):
            return True
    except OSError:
        return False


def analyse(trace: Path) -> tuple[list[str], list[str]]:
    """Return (problems, local traffic) from an strace log of the app."""
    bound: set[int] = set()
    calls: list[tuple[str, int, str]] = []
    for line in trace.read_text(errors="replace").splitlines():
        m = SOCKADDR.search(line)
        if not m:
            continue
        port, addr = int(m["port"]), m["v4"] or m["v6"]
        if m["call"] == "bind":
            bound.add(port)
        elif not (m["call"] in ("sendmsg", "sendmmsg") and "msg_name" not in line):
            calls.append((addr, port, m["call"]))
    local_ports = bound | {DAEMON_PORT, 8443, 8765}
    problems: dict[str, int] = {}
    seen: dict[str, int] = {}
    for addr, port, call in calls:
        ip = ipaddress.ip_address(addr)
        key = f"{addr}:{port}"
        if port == 53:
            problems[f"DNS lookup ({key})"] = problems.get(f"DNS lookup ({key})", 0) + 1
        elif ip.is_multicast or ip.is_unspecified:
            seen["local network discovery"] = seen.get("local network discovery", 0) + 1
        elif ip.is_loopback and port in local_ports:
            seen[f"robot-local {key}"] = seen.get(f"robot-local {key}", 0) + 1
        else:
            what = "a local port nobody on the robot opened (a proxy?)" if ip.is_loopback else call
            problems[f"{key}: {what}"] = problems.get(f"{key}: {what}", 0) + 1
    return [f"{k} x{v}" for k, v in sorted(problems.items())], [f"{k} x{v}" for k, v in sorted(seen.items())]


def stop(proc: subprocess.Popen[bytes]) -> None:
    """Stop a process group gracefully, then by force."""
    if proc.poll() is not None:
        return
    try:
        os.killpg(proc.pid, signal.SIGINT)
        proc.wait(timeout=20)
    except (subprocess.TimeoutExpired, ProcessLookupError):
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        proc.wait()


def summary(lines: list[str]) -> None:
    """Append Markdown to the GitHub job summary, when there is one."""
    target = os.environ.get("GITHUB_STEP_SUMMARY")
    if target:
        with open(target, "a", encoding="utf-8") as fh:
            fh.write("\n".join(lines) + "\n")


def main() -> int:
    """Run the daemon and the app, then judge the app's network calls."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out", default="fork-ci-output", help="folder for the logs and the trace")
    parser.add_argument("--seconds", type=float, default=APP_SECONDS, help="how long the app runs (default 60)")
    parser.add_argument("--online", action="store_true", help="offline mode OFF (Pollen's behaviour): must FAIL")
    args = parser.parse_args()
    if not shutil.which("strace"):
        print("strace is not installed", file=sys.stderr)
        return 2
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    home = Path(tempfile.mkdtemp(prefix="app-check-home-"))
    # A fresh robot: none of the settings the fork defaults, so the defaults themselves are what's tested.
    env = {k: v for k, v in os.environ.items() if not k.startswith(("HF_", "REACHY_MINI_")) and k != "TZ"}
    env.update(HOME=str(home), MUJOCO_GL="disable", PYTHONUNBUFFERED="1")
    if args.online:
        env["REACHY_MINI_OFFLINE"] = "0"
    daemon_bin = Path(sys.executable).with_name("reachy-mini-daemon")
    with open(out / "daemon.log", "w") as log:
        daemon = subprocess.Popen(
            [str(daemon_bin), "--mockup-sim", "--headless"],
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    try:
        end = time.monotonic() + 90
        while not daemon_up():
            if time.monotonic() > end or daemon.poll() is not None:
                print("The simulated robot didn't start; see daemon.log", file=sys.stderr)
                return 1
            time.sleep(1)
        trace = out / "app-network-trace.log"
        cmd = [
            "strace",
            "-f",
            "-qq",
            "-o",
            str(trace),
            "-s",
            "300",
            "-e",
            "trace=connect,sendto,sendmsg,sendmmsg,bind",
            sys.executable,
            "-u",
            "-c",
            APP_RUNNER,
        ]
        with open(out / "app.log", "w") as log:
            app = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        time.sleep(args.seconds)
        crashed = app.poll() is not None
        stop(app)
    finally:
        stop(daemon)

    problems, seen = analyse(trace)
    app_log = (out / "app.log").read_text(errors="replace")
    ok = not problems and not crashed
    print("Network calls of the conversation app (offline defaults):")
    print("  local: " + (", ".join(seen) or "none"))
    for problem in problems:
        print("  OUTSIDE: " + problem)
    if crashed:
        print("  The app exited before the end of the check; see app.log")
    md = ["### Conversation app on the simulated robot", ""]
    md.append("✅ No outside network traffic with the default settings." if ok else "❌ Problems:")
    md += [f"- `{p}`" for p in problems] + (["- the app exited early (see app.log)"] if crashed else [])
    md += ["", "Local traffic: " + (", ".join(seen) or "none")]
    summary(md)
    if not ok:
        print("--- last lines of app.log ---")
        print("\n".join(app_log.splitlines()[-30:]))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
