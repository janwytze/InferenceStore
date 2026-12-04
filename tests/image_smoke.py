"""Start the built image offline and probe its V2 endpoints."""

import json
import subprocess
import sys
import time
from urllib.request import urlopen


def docker(*args):
    return subprocess.check_output(["docker", *args], text=True).strip()


def main(image):
    container = docker(
        "run", "-d", "--rm", "-e", "APP__MODE=serve", "-p", "127.0.0.1::8000", image
    )
    try:
        addr = docker("port", container, "8000/tcp")
        for _ in range(50):
            try:
                with urlopen(f"http://{addr}/v2/health/ready", timeout=1):
                    break
            except OSError:
                time.sleep(0.1)
        with urlopen(f"http://{addr}/v2", timeout=2) as response:
            metadata = json.load(response)
            assert metadata["name"] == "InferenceStore"
            assert "binary_tensor_data" in metadata["extensions"]
            print(metadata)
    finally:
        docker("stop", container)


if __name__ == "__main__":
    main(sys.argv[1])
