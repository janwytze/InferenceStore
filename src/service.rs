use crate::{
    LIMIT, extension, http,
    proto::*,
    settings::*,
    store::{Key, Record, Store},
    stream,
};
use anyhow::Context;
use grpc_inference_service_client::GrpcInferenceServiceClient as Client;
use grpc_inference_service_server::GrpcInferenceService;
use prost::Message;
use std::error::Error;
use std::sync::Arc;
use tonic::{
    Request, Response, Status,
    transport::{Channel, Endpoint},
};
pub const CONNECT_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(5);
pub type Rpc<T> = Result<T, Status>;
pub fn internal(e: impl std::fmt::Display) -> Status {
    Status::internal(format!("{e:#}"))
}
pub fn invalid(e: impl std::fmt::Display) -> Status {
    Status::invalid_argument(e.to_string())
}
pub fn connection_error(transport: &str, target: &str) -> Status {
    Status::unavailable(format!(
        "Could not reach the {transport} upstream at {target}. Check target_server.host and that the inference server is listening."
    ))
}
pub fn grpc_error(status: Status, target: &str) -> Status {
    if status.code() == tonic::Code::Unavailable && status.source().is_some() {
        connection_error("gRPC", target)
    } else {
        status
    }
}
#[derive(Clone)]
pub enum Upstream {
    Grpc(Client<Channel>, String),
    Http(http::Client),
    Offline,
}
#[derive(Clone)]
pub struct Service {
    pub upstream: Upstream,
    pub store: Store,
    pub matching: Arc<RequestMatching>,
}
impl Service {
    pub fn new(s: Settings, store: Store) -> anyhow::Result<Self> {
        let upstream = match (s.mode, s.target_server.transport) {
            (ServerMode::Serve, _) => Upstream::Offline,
            (_, Transport::Grpc) => {
                let endpoint = Endpoint::from_shared(s.target_server.host)
                    .context("Invalid gRPC target_server.host")?;
                let target = endpoint
                    .uri()
                    .authority()
                    .map(|a| a.as_str().rsplit('@').next().unwrap_or_default())
                    .context("gRPC target_server.host must include the host name")?
                    .to_owned();
                Upstream::Grpc(
                    Client::new(endpoint.connect_timeout(CONNECT_TIMEOUT).connect_lazy())
                        .max_decoding_message_size(LIMIT)
                        .max_encoding_message_size(LIMIT),
                    target,
                )
            }
            (_, Transport::Http) => Upstream::Http(
                http::Client::new(s.target_server.host)
                    .context("Invalid HTTP target_server.host")?,
            ),
        };
        Ok(Self {
            upstream,
            store,
            matching: Arc::new(s.request_matching),
        })
    }
    pub async fn infer(&self, req: Request<ModelInferRequest>) -> Rpc<ModelInferResponse> {
        let r = req.get_ref();
        let key = if live_only(r) {
            None
        } else {
            Some(Key::new(r, &self.matching).map_err(invalid)?)
        };
        if let Some(k) = &key
            && let Some(mut out) = self
                .store
                .infer(k, self.matching.match_pruned_output)
                .await
                .map_err(internal)?
        {
            log::debug!("Replaying inference for model {:?}", r.model_name);
            out.id = r.id.clone();
            return Ok(out);
        }
        let metadata = ModelMetadataRequest {
            name: r.model_name.clone(),
            version: r.model_version.clone(),
        };
        log::debug!("No replay available for model {:?}", r.model_name);
        let out = match &self.upstream {
            Upstream::Grpc(client, target) => client
                .clone()
                .model_infer(req)
                .await
                .map_err(|e| grpc_error(e, target))?
                .into_inner(),
            Upstream::Http(client) => client.infer(r).await?,
            Upstream::Offline if key.is_none() => {
                return Err(Status::unimplemented(
                    "stateful inference requires live upstream",
                ));
            }
            Upstream::Offline => {
                return Err(Status::not_found(format!(
                    "No matching inference recording for model {:?} (requested version {:?}). Collect this request before replaying it.",
                    r.model_name, r.model_version
                )));
            }
        };
        if let Some(key) = key {
            self.store
                .put(
                    Record::Infer {
                        key,
                        outputs: out.outputs.iter().map(|t| t.name.clone()).collect(),
                        resolved: out.model_version.clone(),
                    },
                    out.encode_to_vec(),
                )
                .await
                .map_err(internal)?;
            self.capture_metadata(metadata, &out.model_version).await;
        }
        Ok(out)
    }
    pub async fn capture_metadata(&self, req: ModelMetadataRequest, resolved: &str) {
        let response = self.model_metadata(Request::new(req.clone())).await;
        match response {
            Ok(r) if req.version != resolved && !resolved.is_empty() => {
                let alias = ModelMetadataRequest {
                    name: req.name,
                    version: resolved.into(),
                };
                if let Err(e) = self
                    .store
                    .put(
                        rpc_key("ModelMetadata", &alias),
                        r.into_inner().encode_to_vec(),
                    )
                    .await
                {
                    log::warn!("metadata recording: {e}")
                }
            }
            Err(e) => log::warn!("model metadata unavailable: {e}"),
            _ => {}
        }
    }
}
pub fn live_only(r: &ModelInferRequest) -> bool {
    r.parameters.keys().any(|k| {
        matches!(
            k.as_str(),
            "sequence_id" | "sequence_start" | "sequence_end"
        )
    }) || r
        .inputs
        .iter()
        .any(|t| t.parameters.contains_key("shared_memory_region"))
        || r.outputs
            .iter()
            .any(|t| t.parameters.contains_key("shared_memory_region"))
}
fn rpc_key(method: &str, r: &impl Message) -> Record {
    Record::Rpc {
        method: method.into(),
        request: hex::encode(r.encode_to_vec()),
    }
}
impl Service {
    async fn cached<M: Message + Default>(&self, record: &Record) -> Rpc<Option<M>> {
        let b = self
            .store
            .get(|candidate| candidate == record)
            .await
            .map_err(internal)?;
        b.map(|b| M::decode(b.as_slice()).map_err(internal))
            .transpose()
    }
}
// Preserve each RPC's tonic request metadata when forwarding on the same transport.
macro_rules! forward_rpc {
    ($service:expr, $request:expr, $method:ident, $name:literal, $cache:expr) => {{
        let cache = $cache;
        let record = rpc_key($name, $request.get_ref());
        if cache && let Some(out) = $service.cached(&record).await? {
            return Ok(Response::new(out));
        }
        let response = match &$service.upstream {
            Upstream::Grpc(client, target) => client
                .clone()
                .$method($request)
                .await
                .map_err(|e| grpc_error(e, target))?,
            Upstream::Http(client) => Response::new(client.rpc($name, $request.get_ref()).await?),
            Upstream::Offline if cache => {
                return Err(Status::not_found(concat!(
                    "No recorded ",
                    $name,
                    " response. Collect this request before replaying it."
                )));
            }
            Upstream::Offline => {
                return Err(Status::unimplemented("operation requires a live upstream"));
            }
        };
        if cache {
            $service
                .store
                .put(record, response.get_ref().encode_to_vec())
                .await
                .map_err(internal)?;
        }
        Ok(response)
    }};
}
#[tonic::async_trait]
impl GrpcInferenceService for Service {
    async fn server_live(
        &self,
        _: Request<ServerLiveRequest>,
    ) -> Rpc<Response<ServerLiveResponse>> {
        Ok(Response::new(ServerLiveResponse { live: true }))
    }
    async fn server_ready(
        &self,
        _: Request<ServerReadyRequest>,
    ) -> Rpc<Response<ServerReadyResponse>> {
        if matches!(self.upstream, Upstream::Offline) || self.store.has_inference().await {
            return Ok(Response::new(ServerReadyResponse { ready: true }));
        }
        let ready = match &self.upstream {
            Upstream::Grpc(c, target) => c
                .clone()
                .server_ready(ServerReadyRequest {})
                .await
                .map_err(|e| grpc_error(e, target))?
                .into_inner(),
            Upstream::Http(c) => c.rpc("ServerReady", &ServerReadyRequest {}).await?,
            Upstream::Offline => unreachable!(),
        };
        Ok(Response::new(ready))
    }
    async fn model_ready(
        &self,
        r: Request<ModelReadyRequest>,
    ) -> Rpc<Response<ModelReadyResponse>> {
        let req = r.get_ref();
        if self.store.ready(&req.name, &req.version).await {
            return Ok(Response::new(ModelReadyResponse { ready: true }));
        }
        match &self.upstream {
            Upstream::Grpc(c, target) => c
                .clone()
                .model_ready(r)
                .await
                .map_err(|e| grpc_error(e, target)),
            Upstream::Http(c) => Ok(Response::new(c.rpc("ModelReady", req).await?)),
            Upstream::Offline => Ok(Response::new(ModelReadyResponse { ready: false })),
        }
    }
    async fn server_metadata(
        &self,
        _: Request<ServerMetadataRequest>,
    ) -> Rpc<Response<ServerMetadataResponse>> {
        let mut ext = vec!["binary_tensor_data".to_owned()];
        let metadata = match &self.upstream {
            Upstream::Grpc(c, _) => c
                .clone()
                .server_metadata(ServerMetadataRequest {})
                .await
                .map(Response::into_inner),
            Upstream::Http(c) => c.rpc("ServerMetadata", &ServerMetadataRequest {}).await,
            Upstream::Offline => Err(Status::unavailable("offline")),
        };
        if let Ok(meta) = metadata {
            ext.extend(
                meta.extensions
                    .into_iter()
                    .filter(|s| extension::supported(s)),
            )
        } else {
            for (read, cap) in [
                ("ModelConfig", "model_configuration"),
                ("ModelStatistics", "statistics"),
            ] {
                if self.store.has_rpc(read).await {
                    ext.push(cap.into())
                }
            }
        }
        ext.sort();
        ext.dedup();
        Ok(Response::new(ServerMetadataResponse {
            name: "InferenceStore".into(),
            version: env!("CARGO_PKG_VERSION").into(),
            extensions: ext,
        }))
    }
    async fn model_infer(
        &self,
        r: Request<ModelInferRequest>,
    ) -> Rpc<Response<ModelInferResponse>> {
        self.infer(r).await.map(Response::new)
    }
    type ModelStreamInferStream = stream::Output;
    async fn model_stream_infer(
        &self,
        r: Request<tonic::Streaming<ModelInferRequest>>,
    ) -> Rpc<Response<Self::ModelStreamInferStream>> {
        stream::start(self.clone(), r).await.map(Response::new)
    }
    async fn model_metadata(
        &self,
        r: Request<ModelMetadataRequest>,
    ) -> Rpc<Response<ModelMetadataResponse>> {
        forward_rpc!(self, r, model_metadata, "ModelMetadata", true)
    }
    async fn model_config(
        &self,
        r: Request<ModelConfigRequest>,
    ) -> Rpc<Response<ModelConfigResponse>> {
        forward_rpc!(self, r, model_config, "ModelConfig", true)
    }
    async fn model_statistics(
        &self,
        r: Request<ModelStatisticsRequest>,
    ) -> Rpc<Response<ModelStatisticsResponse>> {
        forward_rpc!(self, r, model_statistics, "ModelStatistics", true)
    }
    async fn repository_index(
        &self,
        r: Request<RepositoryIndexRequest>,
    ) -> Rpc<Response<RepositoryIndexResponse>> {
        forward_rpc!(self, r, repository_index, "RepositoryIndex", true)
    }
    async fn repository_model_load(
        &self,
        r: Request<RepositoryModelLoadRequest>,
    ) -> Rpc<Response<RepositoryModelLoadResponse>> {
        forward_rpc!(self, r, repository_model_load, "RepositoryModelLoad", false)
    }
    async fn repository_model_unload(
        &self,
        r: Request<RepositoryModelUnloadRequest>,
    ) -> Rpc<Response<RepositoryModelUnloadResponse>> {
        forward_rpc!(
            self,
            r,
            repository_model_unload,
            "RepositoryModelUnload",
            false
        )
    }
    async fn system_shared_memory_status(
        &self,
        r: Request<SystemSharedMemoryStatusRequest>,
    ) -> Rpc<Response<SystemSharedMemoryStatusResponse>> {
        forward_rpc!(
            self,
            r,
            system_shared_memory_status,
            "SystemSharedMemoryStatus",
            false
        )
    }
    async fn system_shared_memory_register(
        &self,
        r: Request<SystemSharedMemoryRegisterRequest>,
    ) -> Rpc<Response<SystemSharedMemoryRegisterResponse>> {
        forward_rpc!(
            self,
            r,
            system_shared_memory_register,
            "SystemSharedMemoryRegister",
            false
        )
    }
    async fn system_shared_memory_unregister(
        &self,
        r: Request<SystemSharedMemoryUnregisterRequest>,
    ) -> Rpc<Response<SystemSharedMemoryUnregisterResponse>> {
        forward_rpc!(
            self,
            r,
            system_shared_memory_unregister,
            "SystemSharedMemoryUnregister",
            false
        )
    }
    async fn cuda_shared_memory_status(
        &self,
        r: Request<CudaSharedMemoryStatusRequest>,
    ) -> Rpc<Response<CudaSharedMemoryStatusResponse>> {
        forward_rpc!(
            self,
            r,
            cuda_shared_memory_status,
            "CudaSharedMemoryStatus",
            false
        )
    }
    async fn cuda_shared_memory_register(
        &self,
        r: Request<CudaSharedMemoryRegisterRequest>,
    ) -> Rpc<Response<CudaSharedMemoryRegisterResponse>> {
        forward_rpc!(
            self,
            r,
            cuda_shared_memory_register,
            "CudaSharedMemoryRegister",
            false
        )
    }
    async fn cuda_shared_memory_unregister(
        &self,
        r: Request<CudaSharedMemoryUnregisterRequest>,
    ) -> Rpc<Response<CudaSharedMemoryUnregisterResponse>> {
        forward_rpc!(
            self,
            r,
            cuda_shared_memory_unregister,
            "CudaSharedMemoryUnregister",
            false
        )
    }
    async fn trace_setting(
        &self,
        r: Request<TraceSettingRequest>,
    ) -> Rpc<Response<TraceSettingResponse>> {
        forward_rpc!(
            self,
            r,
            trace_setting,
            "TraceSetting",
            r.get_ref().settings.is_empty()
        )
    }
    async fn log_settings(
        &self,
        r: Request<LogSettingsRequest>,
    ) -> Rpc<Response<LogSettingsResponse>> {
        forward_rpc!(
            self,
            r,
            log_settings,
            "LogSettings",
            r.get_ref().settings.is_empty()
        )
    }
}

#[tonic::async_trait]
impl crate::health::health_server::Health for Service {
    async fn check(
        &self,
        _: Request<crate::health::HealthCheckRequest>,
    ) -> Rpc<Response<crate::health::HealthCheckResponse>> {
        use crate::health::health_check_response::ServingStatus;
        let ready = self
            .server_ready(Request::new(ServerReadyRequest {}))
            .await?
            .into_inner()
            .ready;
        let status = if ready {
            ServingStatus::Serving
        } else {
            ServingStatus::NotServing
        };
        Ok(Response::new(crate::health::HealthCheckResponse {
            status: status.into(),
        }))
    }
}
