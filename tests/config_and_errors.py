"""Exercise the shipped binary's configuration and error responses."""

import contextlib
import copy
import json
import os
import socket
import subprocess
import tempfile
from pathlib import Path
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import grpc
from grpc_health.v1 import health_pb2, health_pb2_grpc
from interop import ROOT, GrpcFixture, bindings, pb, recorder, tg, th, upstream


def http_infer(ports, request):
    req = Request(
        f"http://127.0.0.1:{ports[th]}/v2/models/simple/infer",
        data=json.dumps(request).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urlopen(req, timeout=12) as response:
        return json.load(response)


@contextlib.contextmanager
def http_failure(code, *messages):
    try:
        yield
    except HTTPError as error:
        assert error.code == code, error.code
        message = json.load(error)["error"]
        assert all(m in message for m in messages), message
    else:
        raise AssertionError(f"expected HTTP {code}")


def test_matching(directory):
    tensor = {
        "name": "input",
        "shape": [1, 2],
        "datatype": "FP32",
        "data": [1.0, 2.0],
        "parameters": {"scale": 1, "noise": 1},
    }
    request = {
        "id": "recorded",
        "inputs": [tensor],
        "parameters": {"backend": "A", "noise": 1},
    }
    settings = {
        "match_id": False,
        "match_pruned_output": True,
        "parameter_matching": "match_keys",
        "parameter_keys": ["overridden"],
        "input_parameter_matching": "ignore_keys",
        "input_parameter_keys": {"input": ["overridden"]},
        "output_parameter_matching": "match_keys",
        "output_parameter_keys": {"output": ["overridden"]},
    }
    (directory / "inferencestore.yaml").write_text(
        json.dumps({"request_matching": settings})
    )
    env = {
        "APP__REQUEST_MATCHING__MATCH_ID": "true",
        "APP__REQUEST_MATCHING__PARAMETER_KEYS": '["backend"]',
        "APP__REQUEST_MATCHING__INPUT_PARAMETER_KEYS": '{"input":["noise"]}',
        "APP__REQUEST_MATCHING__OUTPUT_PARAMETER_KEYS": '{"output":["classification"]}',
    }
    cache = str(directory / "saved")
    with (
        upstream("grpc") as port,
        recorder(cache, "collect", "grpc", port, cwd=directory, overrides=env) as ports,
    ):
        expected = http_infer(ports, request)
    with recorder(cache, "serve", "grpc", 0, cwd=directory, overrides=env) as ports:
        subset = copy.deepcopy(request)
        subset["outputs"] = [{"name": "output"}]
        subset["parameters"]["noise"] = 2
        subset["inputs"][0]["parameters"]["noise"] = 3
        assert http_infer(ports, subset) == expected
        for location, key, value in [
            ((), "id", "other"),
            (("parameters",), "backend", "B"),
            (("inputs", 0, "parameters"), "scale", 2),
            (("outputs", 0), "parameters", {"classification": 1}),
        ]:
            miss = copy.deepcopy(subset)
            container = miss
            for part in location:
                container = container[part]
            container[key] = value
            with http_failure(404, "simple", "Collect"):
                http_infer(ports, miss)


def test_unavailable(directory):
    # Reserve a port without listening, so every connection is refused.
    with socket.socket() as dead:
        dead.bind(("127.0.0.1", 0))
        port = dead.getsockname()[1]
        for transport in ("grpc", "http"):
            with recorder(str(directory), "collect", transport, port) as ports:
                hint = f"127.0.0.1:{port}"
                with http_failure(503, hint, "target_server.host"):
                    http_infer(ports, {"inputs": []})
                with grpc.insecure_channel(f"127.0.0.1:{ports[tg]}") as channel:
                    stub = bindings.GRPCInferenceServiceStub(channel)
                    health = health_pb2_grpc.HealthStub(channel)
                    for call, request in [
                        (stub.ModelMetadata, pb.ModelMetadataRequest(name="simple")),
                        (health.Check, health_pb2.HealthCheckRequest()),
                    ]:
                        try:
                            call(request, timeout=12)
                        except grpc.RpcError as e:
                            assert (
                                e.code() == grpc.StatusCode.UNAVAILABLE
                                and hint in e.details()
                            ), (e.code(), e.details())
                        else:
                            raise AssertionError(
                                "unreachable upstream returned success"
                            )
        with recorder(str(directory), "serve", "grpc", port) as ports:
            with grpc.insecure_channel(f"127.0.0.1:{ports[tg]}") as channel:
                health = health_pb2_grpc.HealthStub(channel)
                assert (
                    health.Check(health_pb2.HealthCheckRequest(), timeout=12).status
                    == health_pb2.HealthCheckResponse.SERVING
                )
            with http_failure(400, "datatype"):
                http_infer(
                    ports, {"inputs": [{"name": "bad", "shape": [1], "data": [1]}]}
                )


def test_health_not_serving(directory):
    with (
        patch.object(
            GrpcFixture, "ServerReady", return_value=pb.ServerReadyResponse(ready=False)
        ),
        upstream("grpc") as port,
        recorder(str(directory), "collect", "grpc", port) as ports,
        grpc.insecure_channel(f"127.0.0.1:{ports[tg]}") as channel,
    ):
        result = health_pb2_grpc.HealthStub(channel).Check(
            health_pb2.HealthCheckRequest(), timeout=4
        )
        assert result.status == health_pb2.HealthCheckResponse.NOT_SERVING


def test_startup_errors(directory):
    env = {
        **os.environ,
        "APP__MODE": "serve",
        "APP__SERVER__HOST": "127.0.0.1",
        "APP__SERVER__PORT": "0",
        "APP__SERVER__HTTP_PORT": "0",
        "APP__REQUEST_COLLECTION__PATH": str(directory),
    }

    def fails(overrides, *words):
        result = subprocess.run(
            [ROOT / "target/debug/inference-store"],
            cwd=directory,
            env={**env, **overrides},
            capture_output=True,
            text=True,
            timeout=12,
            check=False,
        )
        assert result.returncode and all(s in result.stderr for s in words), (
            result.stderr
        )

    fails(
        {"APP__REQUEST_MATCHING__PARAMETER_KEYS": "not JSON"},
        "settings",
        "parameter_keys",
    )
    file = directory / "regular-file"
    file.touch()
    fails(
        {"APP__REQUEST_COLLECTION__PATH": str(file)}, "recording directory", str(file)
    )
    with socket.socket() as busy:
        busy.bind(("127.0.0.1", 0))
        busy.listen()
        for key, protocol in [("PORT", "gRPC"), ("HTTP_PORT", "HTTP")]:
            port = str(busy.getsockname()[1])
            fails({f"APP__SERVER__{key}": port}, protocol, "listener", port)


if __name__ == "__main__":
    for test in (
        test_matching,
        test_unavailable,
        test_health_not_serving,
        test_startup_errors,
    ):
        with tempfile.TemporaryDirectory() as directory:
            test(Path(directory))
    print("Configuration, health RPC and client-visible failure scenarios passed.")
