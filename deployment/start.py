"""Run the public dashboard and private loopback API in one CPU container."""
import os
import signal
import subprocess
import sys
import time
from urllib.error import URLError
from urllib.request import urlopen

from deployment.artifacts import resolve_models


def main() -> None:
    started = time.monotonic()
    models = resolve_models()
    print(f"Frozen artifact verification completed in {time.monotonic() - started:.2f}s", flush=True)
    env = os.environ.copy()
    env.update({"SENTIMENT_PUBLIC_MODE": "1", "SENTIMENT_DEVICE": "cpu",
                "SENTIMENT_MODEL_DIR": str(models), "SENTIMENT_API_URL": "http://127.0.0.1:8000"})
    env.pop("SENTIMENT_DATABASE_URL", None)
    env.pop("HF_TOKEN", None)
    env.pop("HUGGING_FACE_HUB_TOKEN", None)
    api = subprocess.Popen([sys.executable, "-m", "uvicorn", "api.main:app", "--host", "127.0.0.1",
                            "--port", "8000", "--no-access-log"], env=env)
    dashboard = None

    def shutdown(_signum, _frame):
        raise SystemExit(0)

    signal.signal(signal.SIGTERM, shutdown)
    signal.signal(signal.SIGINT, shutdown)
    try:
        for _ in range(60):
            if api.poll() is not None:
                raise RuntimeError("API exited during startup")
            try:
                with urlopen("http://127.0.0.1:8000/health", timeout=1) as response:
                    if response.status == 200:
                        break
            except (OSError, URLError):
                time.sleep(0.5)
        else:
            raise RuntimeError("API did not become ready")
        print(f"Internal API ready in {time.monotonic() - started:.2f}s", flush=True)
        dashboard = subprocess.Popen([sys.executable, "-m", "streamlit", "run", "dashboard/app.py",
            "--server.address", "0.0.0.0", "--server.port", "7860", "--server.headless", "true"], env=env)
        while api.poll() is None and dashboard.poll() is None:
            time.sleep(0.5)
        raise RuntimeError("A demo process exited unexpectedly")
    finally:
        for process in (dashboard, api):
            if process is not None and process.poll() is None:
                process.terminate()
        for process in (dashboard, api):
            if process is not None:
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:  # noqa: BLE001 - keep startup failures out of public responses
        print(f"Demo startup failed ({type(exc).__name__}). Check artifact configuration and hashes.",
              file=sys.stderr, flush=True)
        raise SystemExit(1) from None
