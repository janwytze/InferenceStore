FROM rust:1.100.1-trixie AS build
RUN apt-get update && apt-get install -y --no-install-recommends protobuf-compiler && rm -rf /var/lib/apt/lists/*
WORKDIR /src
COPY Cargo.toml Cargo.lock build.rs ./
COPY common/protobuf common/protobuf
COPY src src
RUN cargo build --locked --release && strip target/release/inference-store

FROM debian:trixie-slim
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY --from=build /src/target/release/inference-store /usr/local/bin/
EXPOSE 50051 8000
ENTRYPOINT ["inference-store"]
