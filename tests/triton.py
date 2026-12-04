"""Run real-server interoperability with Docker and the official Python clients."""

import argparse
import contextlib
import os
import subprocess
import sys
import time
import uuid
from urllib.request import urlopen

from interop import ROOT, infer, np, tg, th


def docker(*args):
    return subprocess.check_output(["docker", *args], text=True).strip()


def model_signature(api, port):
    with api.InferenceServerClient(f"127.0.0.1:{port}") as client:
        meta = (
            client.get_model_metadata("simple", as_json=True)
            if api is tg
            else client.get_model_metadata("simple")
        )

        def tensors(items):
            return [
                (t["name"], t["datatype"], tuple(map(int, t["shape"]))) for t in items
            ]

        return (
            meta["name"],
            meta["platform"],
            sorted(meta["versions"]),
            tensors(meta["inputs"]),
            tensors(meta["outputs"]),
            meta.get("properties", {}),
        )


@contextlib.contextmanager
def container(network, grpc_port, ready_path, *args):
    container_id = docker(
        "run",
        "-d",
        "--network",
        network,
        "-p",
        "127.0.0.1::8000",
        "-p",
        f"127.0.0.1::{grpc_port}",
        *args,
    )
    try:
        ports = {
            api: int(docker("port", container_id, f"{port}/tcp").rsplit(":", 1)[1])
            for api, port in [(th, 8000), (tg, grpc_port)]
        }
        deadline = time.monotonic() + 120
        while True:
            try:
                with urlopen(f"http://127.0.0.1:{ports[th]}{ready_path}", timeout=2):
                    break
            except OSError:
                if (
                    docker("inspect", "-f", "{{.State.Running}}", container_id)
                    != "true"
                ):
                    raise RuntimeError("test container exited during startup")
                if time.monotonic() >= deadline:
                    raise TimeoutError(f"timed out waiting for {ready_path}")
                time.sleep(0.5)
        yield ports
    except Exception:
        subprocess.run(
            ["docker", "logs", "--tail", "100", container_id],
            check=False,
            stdout=sys.stderr,
        )
        raise
    finally:
        docker("rm", "-f", container_id)


def recorder(image, network, volume, transport, mode):
    upstream_port = 8001 if transport == "grpc" else 8000
    return container(
        network,
        50051,
        "/v2/health/ready",
        "-v",
        f"{volume}:/app/inferencestore",
        "-e",
        f"APP__MODE={mode}",
        "-e",
        f"APP__TARGET_SERVER__TRANSPORT={transport}",
        "-e",
        f"APP__TARGET_SERVER__HOST=http://triton:{upstream_port}",
        image,
    )


def main(image):
    network = "inferencestore-e2e-" + uuid.uuid4().hex[:12]
    with contextlib.ExitStack() as stack:
        docker("network", "create", network)
        stack.callback(docker, "network", "rm", network)
        volumes = {}
        for transport in ("grpc", "http"):
            volume = docker("volume", "create", f"{network}-{transport}")
            stack.callback(docker, "volume", "rm", volume)
            volumes[transport] = volume

        with container(
            network,
            8001,
            "/v2/models/simple/ready",
            "--network-alias",
            "triton",
            "-v",
            f"{ROOT}/models:/models:ro",
            os.environ.get("TRITON_IMAGE", "nvcr.io/nvidia/tritonserver:25.11-py3"),
            "tritonserver",
            "--model-repository=/models",
            "--model-control-mode=explicit",
            "--load-model=simple",
        ) as triton_ports:
            reference_metadata = model_signature(th, triton_ports[th])
            assert model_signature(tg, triton_ports[tg]) == reference_metadata
            expected = {
                value: infer(api, triton_ports, value, "reference")
                for value, api in enumerate([th, tg], 1)
            }
            for transport, volume in volumes.items():
                with recorder(image, network, volume, transport, "collect") as ports:
                    for value, api in enumerate([th, tg], 1):
                        np.testing.assert_array_equal(
                            infer(api, ports, value, "collect"), expected[value]
                        )

        # Triton and both collectors have been removed. Only the volumes persist.
        for transport, volume in volumes.items():
            with recorder(image, network, volume, transport, "serve") as ports:
                for api in [th, tg]:
                    assert model_signature(api, ports[api]) == reference_metadata
                    for value, reference in expected.items():
                        np.testing.assert_array_equal(
                            infer(api, ports, value, "offline"), reference
                        )
    print(f"{image} passed real Triton collection and offline HTTP/gRPC replay.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", help="locally built InferenceStore Docker image")
    main(parser.parse_args().image)
