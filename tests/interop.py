"""Run after cargo build with tritonclient[grpc,http] installed."""

import contextlib
import json
import os
import socket
import subprocess
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import grpc
import numpy as np
import tritonclient.grpc as tg
import tritonclient.http as th

pb = tg.service_pb2
bindings = tg.service_pb2_grpc
ROOT = Path(__file__).resolve().parents[1]


def free_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def metadata():
    tensor = {"name": "input", "shape": [-1, 2], "datatype": "FP32"}
    return {
        "name": "simple",
        "versions": ["1"],
        "platform": "onnxruntime_onnx",
        "inputs": [tensor],
        "outputs": [dict(tensor, name="output")],
    }


class GrpcFixture(bindings.GRPCInferenceServiceServicer):
    def ServerReady(self, request, context):
        return pb.ServerReadyResponse(ready=True)

    def ServerMetadata(self, request, context):
        return pb.ServerMetadataResponse(name="fixture", version="1")

    def ModelReady(self, request, context):
        return pb.ModelReadyResponse(
            ready=request.name == "simple" and request.version in ("", "1")
        )

    def ModelMetadata(self, request, context):
        return pb.ModelMetadataResponse(**metadata())

    def ModelInfer(self, request, context):
        assert request.model_name == "simple"
        values = np.frombuffer(request.raw_input_contents[0], dtype="<f4")
        return pb.ModelInferResponse(
            model_name="simple",
            model_version="1",
            id=request.id,
            outputs=[
                {
                    "name": "output",
                    "shape": [1, 2],
                    "datatype": "FP32",
                    "contents": {"fp32_contents": list(2 * values)},
                }
            ],
        )

    def ModelStreamInfer(self, requests, context):
        for req in requests:
            if req.model_name == "error":
                yield pb.ModelStreamInferResponse(error_message="fixture stream error")
                context.abort(
                    grpc.StatusCode.INVALID_ARGUMENT, "terminal fixture error"
                )
            for final in [False, True]:
                yield pb.ModelStreamInferResponse(
                    infer_response=pb.ModelInferResponse(
                        model_name=req.model_name,
                        model_version="1",
                        id=req.id,
                        parameters={
                            "triton_final_response": pb.InferParameter(bool_param=final)
                        },
                    )
                )


# Exercise every extension through each downstream and upstream adapter.
EXTENSIONS = [
    ("ModelConfig", {"name": "simple"}, "GET", "/models/simple/config", None, True),
    ("ModelStatistics", {}, "GET", "/models/stats", None, True),
    ("RepositoryIndex", {}, "POST", "/repository/index", {}, True),
    (
        "RepositoryModelLoad",
        {"model_name": "simple"},
        "POST",
        "/repository/models/simple/load",
        {},
        False,
    ),
    (
        "RepositoryModelUnload",
        {"model_name": "simple"},
        "POST",
        "/repository/models/simple/unload",
        {},
        False,
    ),
    ("TraceSetting", {}, "GET", "/trace/setting", None, True),
    ("LogSettings", {}, "GET", "/logging", None, True),
]
for prefix, path in [("System", "systemsharedmemory"), ("Cuda", "cudasharedmemory")]:
    for action in ["Status", "Register", "Unregister"]:
        args = {"name": "region"}
        body = {}
        if action == "Register":
            args["byte_size"] = body["byte_size"] = 16
            if prefix == "System":
                args["key"] = body["key"] = "/region"
            else:
                args["raw_handle"] = b"abc"
                body["raw_handle"] = {"b64": "YWJj"}
        EXTENSIONS.append(
            (
                prefix + "SharedMemory" + action,
                args,
                "GET" if action == "Status" else "POST",
                f"/{path}/region/region/{action.lower()}",
                body if action != "Status" else None,
                False,
            )
        )


def fixture_rpc(name):
    def call(self, request, context):
        out = getattr(pb, name + "Response")()
        if name == "ModelConfig":
            out.config.name = "simple"
        return out

    return call


for op, *_ in EXTENSIONS:
    setattr(GrpcFixture, op, fixture_rpc(op))


def check_extensions(ports, offline):
    with grpc.insecure_channel(f"127.0.0.1:{ports[tg]}") as channel:
        stub = bindings.GRPCInferenceServiceStub(channel)
        for op, args, method, path, body, replay in EXTENSIONS:
            try:
                getattr(stub, op)(getattr(pb, op + "Request")(**args), timeout=4)
                assert replay or not offline, op
            except grpc.RpcError as e:
                assert (
                    offline and not replay and e.code() == grpc.StatusCode.UNIMPLEMENTED
                ), (op, e)
            request = Request(
                f"http://127.0.0.1:{ports[th]}/v2" + path,
                method=method,
                data=None if body is None else json.dumps(body).encode(),
            )
            try:
                with urlopen(request, timeout=4) as response:
                    assert replay or not offline, op
                    json.load(response)
            except HTTPError as e:
                assert offline and not replay and e.code == 501, (op, e.read())


class HttpFixture(BaseHTTPRequestHandler):
    def reply(self, body):
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(json.dumps(body).encode())

    def extension(self):
        for op, _, method, path, _, _ in EXTENSIONS:
            if self.path == "/v2" + path and (
                self.command == method or op in ["TraceSetting", "LogSettings"]
            ):
                self.reply(
                    {"name": "simple"}
                    if op == "ModelConfig"
                    else []
                    if op.endswith("SharedMemoryStatus") or op == "RepositoryIndex"
                    else {}
                )
                return True
        return False

    def do_GET(self):
        if self.extension():
            return
        if self.path == "/v2/health/ready" or self.path == "/v2/models/simple/ready":
            self.reply({})
        elif self.path == "/v2":
            self.reply({"name": "fixture", "version": "1", "extensions": []})
        else:
            assert self.path.startswith("/v2/models/simple")
            self.reply(metadata())

    def do_POST(self):
        if self.extension():
            return
        assert self.path == "/v2/models/simple/infer"
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        data = body["inputs"][0]["data"]
        self.reply(
            {
                "model_name": "simple",
                "model_version": "1",
                "id": body["id"],
                "outputs": [
                    {
                        "name": "output",
                        "shape": [1, 2],
                        "datatype": "FP32",
                        "data": [v * 2 for v in data],
                    }
                ],
            }
        )


@contextlib.contextmanager
def upstream(transport):
    if transport == "grpc":
        server = grpc.server(ThreadPoolExecutor(max_workers=4))
        bindings.add_GRPCInferenceServiceServicer_to_server(GrpcFixture(), server)
        port = server.add_insecure_port("127.0.0.1:0")
        server.start()
        try:
            yield port
        finally:
            server.stop(0).wait()
    else:
        with ThreadingHTTPServer(("127.0.0.1", 0), HttpFixture) as server:
            thread = threading.Thread(target=server.serve_forever)
            thread.start()
            try:
                yield server.server_port
            finally:
                server.shutdown()
                thread.join()


@contextlib.contextmanager
def recorder(cache, mode, transport, port, *, cwd=None, overrides=None):
    http, rpc = free_port(), free_port()
    env = dict(
        os.environ,
        APP__MODE=mode,
        APP__SERVER__HOST="127.0.0.1",
        APP__SERVER__PORT=str(rpc),
        APP__SERVER__HTTP_PORT=str(http),
        APP__REQUEST_COLLECTION__PATH=cache,
        APP__TARGET_SERVER__TRANSPORT=transport,
        APP__TARGET_SERVER__HOST=f"http://127.0.0.1:{port}",
    )
    env.update(overrides or {})
    with subprocess.Popen(
        [ROOT / "target/debug/inference-store"], env=env, cwd=cwd
    ) as process:
        try:
            for _ in range(150):
                if process.poll() is not None:
                    raise RuntimeError("recorder exited")
                try:
                    with urlopen(f"http://127.0.0.1:{http}/v2/health/live", timeout=1):
                        break
                except OSError:
                    time.sleep(0.05)
            else:
                raise TimeoutError("recorder never became live")
            yield {th: http, tg: rpc}
        finally:
            process.terminate()


def infer(api, ports, value, request_id):
    values = np.array([[value, -value]], dtype=np.float32)
    with api.InferenceServerClient(f"127.0.0.1:{ports[api]}") as client:
        assert client.is_server_live() and client.is_server_ready()
        assert client.is_model_ready("simple")
        meta = client.get_server_metadata()
        assert (meta["name"] if api is th else meta.name) in (
            "fixture",
            "InferenceStore",
            "triton",
        )
        inp = api.InferInput("input", values.shape, "FP32")
        inp.set_data_from_numpy(values)
        result = client.infer("simple", [inp], request_id=request_id)
        response = result.get_response()
        assert (response["id"] if api is th else response.id) == request_id
        assert (
            response["model_version"] if api is th else response.model_version
        ) == "1"
        assert client.is_model_ready("simple")
        meta = client.get_model_metadata("simple")
        assert (meta["name"] if api is th else meta.name) == "simple"
        # Triton's NumPy convenience method supports raw numeric outputs.
        # Inspect the generated protobuf for the typed-numeric fixture.
        if api is tg and response.outputs[0].HasField("contents"):
            tensor = response.outputs[0]
            return np.array(tensor.contents.fp32_contents, dtype=np.float32).reshape(
                tensor.shape
            )
        return result.as_numpy("output").copy()


def check_stream(port, ids):
    requests = [pb.ModelInferRequest(model_name="simple", id=i) for i in ids]
    with grpc.insecure_channel(f"127.0.0.1:{port}") as channel:
        replies = bindings.GRPCInferenceServiceStub(channel).ModelStreamInfer(
            iter(requests), timeout=10
        )
        actual = [
            (
                r.infer_response.id,
                r.infer_response.parameters["triton_final_response"].bool_param,
            )
            for r in replies
        ]
        assert actual == [(i, f) for i in ids for f in [False, True]]


def check_stream_error(port):
    with grpc.insecure_channel(f"127.0.0.1:{port}") as channel:
        stub = bindings.GRPCInferenceServiceStub(channel)
        replies = stub.ModelStreamInfer(
            iter([pb.ModelInferRequest(model_name="error")]), timeout=4
        )
        assert next(replies).error_message == "fixture stream error"
        try:
            next(replies)
        except grpc.RpcError as e:
            assert e.code() == grpc.StatusCode.INVALID_ARGUMENT
            assert e.details() == "terminal fixture error"
        else:
            raise AssertionError("missing terminal stream error")


def matrix():
    for transport in ["grpc", "http"]:
        with tempfile.TemporaryDirectory() as cache:
            with (
                upstream(transport) as port,
                recorder(cache, "collect", transport, port) as ports,
            ):
                for value, api in enumerate([tg, th], 1):
                    np.testing.assert_array_equal(
                        infer(api, ports, value, "collect"), [[2 * value, -2 * value]]
                    )
                check_extensions(ports, False)
                if transport == "grpc":
                    check_stream(ports[tg], ["original"])
                    check_stream_error(ports[tg])
            with recorder(cache, "serve", transport, port) as ports:
                for value in [1, 2]:
                    for api in [tg, th]:
                        np.testing.assert_array_equal(
                            infer(api, ports, value, "offline"),
                            [[2 * value, -2 * value]],
                        )
                check_extensions(ports, True)
                if transport == "grpc":
                    check_stream(ports[tg], ["replayed", "next"])
                    check_stream_error(ports[tg])
    print("Both upstreams, both clients, offline replay, and decoupled stream passed.")


if __name__ == "__main__":
    matrix()
