mod extension;
mod http;
mod service;
mod settings;
mod store;
mod stream;
mod tensor;
mod wire;
pub mod proto {
    tonic::include_proto!("inference");
}
pub mod health {
    tonic::include_proto!("grpc.health.v1");
}
use anyhow::Context;
use proto::grpc_inference_service_server::GrpcInferenceServiceServer;
use std::path::Path;
const LIMIT: usize = 128 * 1024 * 1024;
#[tokio::main]
async fn main() -> anyhow::Result<()> {
    let settings = settings::Settings::new().context("Could not load InferenceStore settings from inferencestore.yaml or APP__ environment variables")?;
    env_logger::Builder::from_env(
        env_logger::Env::default().default_filter_or(if settings.debug { "debug" } else { "info" }),
    )
    .init();
    let grpc = tokio::net::TcpListener::bind((settings.server.host.as_str(), settings.server.port))
        .await
        .with_context(|| {
            format!(
                "Could not bind the gRPC listener on {}:{}",
                settings.server.host, settings.server.port
            )
        })?;
    let http =
        tokio::net::TcpListener::bind((settings.server.host.as_str(), settings.server.http_port))
            .await
            .with_context(|| {
                format!(
                    "Could not bind the HTTP listener on {}:{}",
                    settings.server.host, settings.server.http_port
                )
            })?;
    let store =
        store::Store::open(Path::new(&settings.request_collection.path)).with_context(|| {
            format!(
                "Could not open recording directory {}",
                settings.request_collection.path
            )
        })?;
    let service = service::Service::new(settings, store)?;
    log::info!(
        "gRPC on {}, HTTP on {}",
        grpc.local_addr()?,
        http.local_addr()?
    );
    let router = http::router(service.clone());
    let health_service = health::health_server::HealthServer::new(service.clone());
    let grpc_service = GrpcInferenceServiceServer::new(service)
        .max_decoding_message_size(LIMIT)
        .max_encoding_message_size(LIMIT);
    tokio::try_join!(
        async { axum::serve(http, router).await.map_err(anyhow::Error::from) },
        async {
            tonic::transport::Server::builder()
                .add_service(health_service)
                .add_service(grpc_service)
                .serve_with_incoming(tokio_stream::wrappers::TcpListenerStream::new(grpc))
                .await
                .map_err(anyhow::Error::from)
        }
    )?;
    Ok(())
}

#[cfg(test)]
mod tests;
