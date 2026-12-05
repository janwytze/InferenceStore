# InferenceStore

InferenceStore records model responses for integration tests. Run it in `collect` mode with a gRPC or HTTP inference server, then run it in `serve` mode with the recording directory mounted. The same unary recording can answer a gRPC request, a JSON HTTP request, or a Triton binary HTTP request.

## Docker image

Docker selects a native Linux image for Apple Silicon (`arm64`) and Intel or AMD machines (`amd64`). To start the recorder offline with a directory of recordings:

```sh
docker run --rm -e APP__MODE=serve -p 8000:8000 -p 50051:50051 \
  -v "$PWD/inferencestore:/app/inferencestore" ghcr.io/janwytze/inferencestore:0.1.0
```

## Record and replay the example model

Install Docker Compose and Git LFS. From a checkout of this repository, initialize the pinned protobuf submodule and fetch the example ONNX model.

```sh
git submodule update --init
git lfs pull
docker compose --profile collect up --build -d
until curl -fsS http://localhost:8000/v2/models/simple/ready >/dev/null; do sleep 1; done

infer() {
  curl --fail-with-body -sS http://localhost:8000/v2/models/simple/infer \
    -H 'Content-Type: application/json' \
    -d '{"inputs":[{"name":"input","datatype":"FP32","shape":[1,2],"data":[1,-1]}]}'
}
infer
docker compose --profile collect down
APP__MODE=serve docker compose up -d inference_store
until curl -fsS http://localhost:8000/v2/health/ready >/dev/null; do sleep 1; done
infer
docker compose down
```

The second call reads from `./inferencestore/v2/`. For gRPC clients, use `localhost:50051`. The first run downloads Triton. Subsequent offline runs require only the recorder image and the recordings.

## Protocol coverage

| Client operation | Collect | Serve |
| --- | --- | --- |
| Server health and metadata | Local identity, recorder readiness, available extensions | Local identity, initialized store, available extensions |
| Model readiness and metadata | Check recordings or upstream, capture metadata during inference | Recorded model availability and metadata |
| Unary inference, optional model version | Match or record from either upstream | Replay through either client transport |
| HTTP JSON and Triton binary tensors | JSON, binary, mixed per-output encodings | Same encoding choices |
| Bidirectional gRPC inference | Replay or record a gRPC upstream stream | Replay recorded exchanges and final markers |
| Model configuration, statistics, repository index | Record reads | Replay snapshots |
| Trace and log settings | Record reads and forward writes | Replay recorded reads, reject writes |
| Repository load/unload, system/CUDA shared-memory operations | Forward to a capable upstream | Unsupported |
| Sequence and shared-memory inference | Forward live | Unsupported |

Shared-memory forwarding requires the client and upstream to share the IPC resources used by Triton. Stream recordings preserve the request/response order observed on a connection. The first request selects the recorded exchange. Replay sends each response once its preceding requests have arrived. Use separate recording directories for conversations that start identically and then branch. An HTTP upstream supports unary inference.

The standard gRPC probe `grpc.health.v1.Health/Check` reports the same readiness as `ServerReady`.

The service implements the six core Open Inference Protocol operations and the Triton extensions above. [KServe protocol](https://github.com/kserve/open-inference-protocol) · [Triton extension specifications](https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/protocol/README.html)

## Configuration and matching

Settings come from built-in defaults, `inferencestore.yaml` in the working directory, then `APP__...` environment overrides. Use `APP__TARGET_SERVER__TRANSPORT=http` and `APP__TARGET_SERVER__HOST=http://triton:8000` for an HTTP upstream. The default upstream is gRPC at `http://localhost:8001`. Set `APP__SERVER__PORT` or `APP__SERVER__HTTP_PORT` to change the listeners.

Inputs match on model, version, tensor names, shapes, datatypes and value bytes. Request IDs are ignored by default and the response echoes the caller's ID. Request, input, and requested-output parameters each support `disable`, `match_keys`, and `ignore_keys`. Configure matching for any application parameters that change the result. Enable `match_pruned_output` to answer a requested subset from a recording with more outputs.

For environment overrides, use JSON for lists and maps. For example, `APP__REQUEST_MATCHING__PARAMETER_KEYS='["backend"]'` selects the request keys in `match_keys` mode, and `APP__REQUEST_MATCHING__INPUT_PARAMETER_KEYS='{"IMAGE":["scale"]}'` supplies case-sensitive tensor names and parameter keys. YAML accepts native lists and maps.

Use a separate recording directory for each upstream, model revision, and matching configuration. The first matching result is retained. The recorder loads an index at startup and verifies payloads on read. Re-collect legacy `.inferstore` files into the new format.

## Build and test

Install the pinned Rust toolchain and `protoc`, then initialize the protobuf submodule as above.

```sh
cargo fmt --check
cargo clippy --locked --all-targets -- -D warnings
cargo test --locked
cargo build --locked
python -m pip install 'tritonclient[http,grpc]==2.75.0' 'grpcio-health-checking==1.81.2'
python tests/interop.py
python tests/config_and_errors.py
docker build -t inferencestore:test .
python tests/triton.py inferencestore:test
```

The fixture suite uses local ports and temporary recording directories. The real-model suite runs the built recorder image against a dedicated Triton container. It compares results with direct inference on `simple`, removes Triton and the collectors, then starts fresh recorder containers and checks offline replay from the saved volumes with both official clients. The Docker CI job runs this suite on pull requests.
