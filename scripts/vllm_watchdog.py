import argparse
import signal
import subprocess
import time
from urllib.error import HTTPError, URLError
from urllib.request import urlopen


STOP_REQUESTED = False


def _handle_signal(signum, frame):
    del signum, frame
    global STOP_REQUESTED
    STOP_REQUESTED = True


def _is_healthy(url: str, timeout: float):
    try:
        with urlopen(url, timeout=timeout) as response:
            status = getattr(response, "status", 200)
            return 200 <= status < 500
    except (URLError, HTTPError, ValueError):
        return False


def _terminate_process(proc: subprocess.Popen, timeout: float):
    if proc.poll() is not None:
        return
    proc.terminate()
    try:
        proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=timeout)


def _wait_for_health(proc: subprocess.Popen, health_url: str, startup_timeout: float, health_timeout: float):
    deadline = time.time() + startup_timeout
    while time.time() < deadline and not STOP_REQUESTED:
        if proc.poll() is not None:
            return False
        if _is_healthy(health_url, health_timeout):
            return True
        time.sleep(1.0)
    return False


def _parse_args():
    parser = argparse.ArgumentParser(description="Restart vLLM automatically when it exits or becomes unhealthy.")
    parser.add_argument("--health-host", default="127.0.0.1", help="Host used for health checks.")
    parser.add_argument("--port", type=int, default=8000, help="vLLM service port.")
    parser.add_argument("--health-path", default="/v1/models", help="Health-check path.")
    parser.add_argument("--startup-timeout", type=float, default=180.0, help="Seconds to wait for vLLM to become healthy after startup.")
    parser.add_argument("--health-timeout", type=float, default=3.0, help="Per-request timeout for health checks.")
    parser.add_argument("--health-interval", type=float, default=5.0, help="Seconds between health checks.")
    parser.add_argument("--restart-delay", type=float, default=5.0, help="Seconds to wait before restarting after a crash.")
    parser.add_argument("--max-health-failures", type=int, default=3, help="Consecutive failed health checks before restarting the service.")
    parser.add_argument("--shutdown-timeout", type=float, default=10.0, help="Seconds to wait before force-killing the child process.")
    parser.add_argument("command", nargs=argparse.REMAINDER, help="Command to run, for example: vllm serve ...")
    args = parser.parse_args()
    command = list(args.command)
    if command and command[0] == "--":
        command = command[1:]
    if not command:
        parser.error("You must provide the vLLM command after '--'.")
    args.command = command
    return args


def main():
    args = _parse_args()
    signal.signal(signal.SIGINT, _handle_signal)
    signal.signal(signal.SIGTERM, _handle_signal)

    health_url = f"http://{args.health_host}:{args.port}{args.health_path}"
    restart_count = 0

    while not STOP_REQUESTED:
        restart_count += 1
        print(f"[watchdog] starting vLLM (attempt {restart_count}): {' '.join(args.command)}", flush=True)
        proc = subprocess.Popen(args.command)

        healthy = _wait_for_health(proc, health_url, args.startup_timeout, args.health_timeout)
        if not healthy:
            if proc.poll() is None:
                print("[watchdog] vLLM failed to become healthy in time, restarting...", flush=True)
                _terminate_process(proc, args.shutdown_timeout)
            else:
                print(f"[watchdog] vLLM exited early with code {proc.returncode}, restarting...", flush=True)
            if STOP_REQUESTED:
                break
            time.sleep(args.restart_delay)
            continue

        print(f"[watchdog] health check passed at {health_url}", flush=True)
        health_failures = 0

        while not STOP_REQUESTED:
            retcode = proc.poll()
            if retcode is not None:
                print(f"[watchdog] vLLM exited with code {retcode}, restarting...", flush=True)
                break

            if _is_healthy(health_url, args.health_timeout):
                health_failures = 0
            else:
                health_failures += 1
                print(
                    f"[watchdog] health check failed ({health_failures}/{args.max_health_failures}) at {health_url}",
                    flush=True,
                )
                if health_failures >= args.max_health_failures:
                    print("[watchdog] health check failure threshold reached, restarting vLLM...", flush=True)
                    _terminate_process(proc, args.shutdown_timeout)
                    break

            time.sleep(args.health_interval)

        if STOP_REQUESTED:
            _terminate_process(proc, args.shutdown_timeout)
            break
        time.sleep(args.restart_delay)

    print("[watchdog] exiting", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
