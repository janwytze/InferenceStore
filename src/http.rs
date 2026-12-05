use crate::{
    LIMIT,
    extension::*,
    proto::*,
    service::{Rpc, Service, internal, invalid},
    tensor, wire,
};
use anyhow::{Context, Result, ensure};
use axum::{
    Json, Router,
    body::Bytes,
    extract::{DefaultBodyLimit, State},
    http::{HeaderMap, Method, StatusCode, Uri},
    response::{IntoResponse, Response},
};
use grpc_inference_service_server::GrpcInferenceService;
use prost::Message;
use serde_json::{Value, json};
use tonic::{Code, Request, Status};

const HEADER: &str = "inference-header-content-length";
fn length(h: &HeaderMap) -> Result<Option<usize>> {
    h.get(HEADER).map(|v| Ok(v.to_str()?.parse()?)).transpose()
}
pub struct Error(Status);
impl From<Status> for Error {
    fn from(s: Status) -> Self {
        Self(s)
    }
}
impl IntoResponse for Error {
    fn into_response(self) -> Response {
        let code = match self.0.code() {
            Code::NotFound => 404,
            Code::Unimplemented => 501,
            Code::InvalidArgument | Code::OutOfRange => 400,
            Code::Unavailable => 503,
            Code::DeadlineExceeded => 504,
            Code::ResourceExhausted => 429,
            Code::PermissionDenied => 403,
            Code::Unauthenticated => 401,
            _ => 500,
        };
        (
            StatusCode::from_u16(code).expect("constant status"),
            Json(json!({"error":self.0.message()})),
        )
            .into_response()
    }
}
pub fn router(service: Service) -> Router {
    Router::new()
        .fallback(handle)
        .layer(DefaultBodyLimit::max(LIMIT))
        .with_state(service)
}
struct Route {
    op: &'static str,
    post: bool,
    args: Value,
}
fn route(parts: &[&str]) -> Option<Route> {
    let empty = json!({});
    let get = |op, args| {
        Some(Route {
            op,
            post: false,
            args,
        })
    };
    let post = |op, args| {
        Some(Route {
            op,
            post: true,
            args,
        })
    };
    match parts {
        [] => get("ServerMetadata", empty),
        ["health", "live"] => get("ServerLive", empty),
        ["health", "ready"] => get("ServerReady", empty),
        ["logging"] => post("LogSettings", empty),
        ["trace", "setting"] => post("TraceSetting", empty),
        ["models", "stats"] => get("ModelStatistics", empty),
        ["models", name, rest @ ..] => {
            let (v, rest) = match rest {
                ["versions", v, tail @ ..] => (*v, tail),
                _ => ("", rest),
            };
            let args = json!({"name":name,"version":v});
            match rest {
                [] => get("ModelMetadata", args),
                ["ready"] => get("ModelReady", args),
                ["config"] => get("ModelConfig", args),
                ["stats"] => get("ModelStatistics", args),
                ["infer"] => post("ModelInfer", args),
                ["trace", "setting"] if v.is_empty() => {
                    post("TraceSetting", json!({"model_name":name}))
                }
                _ => None,
            }
        }
        ["repository", rest @ ..] => {
            let (repo, tail) = match rest {
                [name, tail @ ..] if *name != "index" && *name != "models" => (*name, tail),
                _ => ("", rest),
            };
            match tail {
                ["index"] => post("RepositoryIndex", json!({"repository_name":repo})),
                ["models", name, verb] => post(
                    match *verb {
                        "load" => "RepositoryModelLoad",
                        "unload" => "RepositoryModelUnload",
                        _ => return None,
                    },
                    json!({"repository_name":repo,"model_name":name}),
                ),
                _ => None,
            }
        }
        [kind, tail @ ..] if matches!(*kind, "systemsharedmemory" | "cudasharedmemory") => {
            let (name, op) = match tail {
                [op] => ("", *op),
                ["region", name, op] => (*name, *op),
                _ => return None,
            };
            let args = json!({"name":name});
            match (*kind, op) {
                ("systemsharedmemory", "status") => get("SystemSharedMemoryStatus", args),
                ("systemsharedmemory", "register") if !name.is_empty() => {
                    post("SystemSharedMemoryRegister", args)
                }
                ("systemsharedmemory", "unregister") => post("SystemSharedMemoryUnregister", args),
                ("cudasharedmemory", "status") => get("CudaSharedMemoryStatus", args),
                ("cudasharedmemory", "register") if !name.is_empty() => {
                    post("CudaSharedMemoryRegister", args)
                }
                ("cudasharedmemory", "unregister") => post("CudaSharedMemoryUnregister", args),
                _ => None,
            }
        }
        _ => None,
    }
}
async fn handle(
    State(s): State<Service>,
    method: Method,
    uri: Uri,
    h: HeaderMap,
    b: Bytes,
) -> Result<Response, Error> {
    let parts = uri
        .path()
        .trim_matches('/')
        .split('/')
        .map(urlencoding::decode)
        .collect::<Result<Vec<_>, _>>()
        .map_err(invalid)?;
    let names = parts.iter().map(|x| x.as_ref()).collect::<Vec<_>>();
    let rt = names
        .strip_prefix(&["v2"])
        .and_then(route)
        .ok_or_else(|| Status::not_found("unknown V2 endpoint"))?;
    if method != if rt.post { Method::POST } else { Method::GET }
        && !(method == Method::GET && matches!(rt.op, "TraceSetting" | "LogSettings"))
    {
        return Ok((
            StatusCode::METHOD_NOT_ALLOWED,
            Json(json!({"error":"unsupported HTTP method"})),
        )
            .into_response());
    }
    if rt.op == "ModelInfer" {
        let name = rt.args["name"].as_str().unwrap_or_default().to_owned();
        let version = rt.args["version"].as_str().unwrap_or_default().to_owned();
        let (h, b) = match length(&h).map_err(invalid)? {
            Some(0) => {
                let meta = s
                    .model_metadata(Request::new(ModelMetadataRequest {
                        name: name.clone(),
                        version: version.clone(),
                    }))
                    .await?
                    .into_inner();
                let batched = if meta
                    .inputs
                    .first()
                    .is_some_and(|t| t.shape.first() == Some(&-1))
                {
                    match s
                        .model_config(Request::new(ModelConfigRequest {
                            name: name.clone(),
                            version: version.clone(),
                        }))
                        .await
                    {
                        Ok(r) => r.into_inner().config.is_some_and(|c| c.max_batch_size > 0),
                        Err(e) if matches!(e.code(), Code::NotFound | Code::Unimplemented) => false,
                        Err(e) => return Err(e.into()),
                    }
                } else {
                    false
                };
                (
                    raw_header(meta, b.len(), batched).map_err(invalid)?,
                    b.as_ref(),
                )
            }
            len => wire::split(&b, len).map_err(invalid)?,
        };
        let (req, enc) = wire::request(name, version, h, b).map_err(invalid)?;
        let out = s.infer(Request::new(req)).await?;
        let (body, len) = wire::encode_response(&out, &enc).map_err(invalid)?;
        let mut response = body.into_response();
        if let Some(n) = len {
            response.headers_mut().insert(HEADER, n.into());
        }
        response.headers_mut().insert(
            "content-type",
            if len.is_some() {
                "application/octet-stream"
            } else {
                "application/json"
            }
            .parse()
            .expect("constant MIME"),
        );
        return Ok(response);
    }
    let body = if b.is_empty() {
        json!({})
    } else {
        serde_json::from_slice(&b).map_err(invalid)?
    };
    let args = bind_body(rt.op, rt.args, body).map_err(invalid)?;
    macro_rules! invoke {
        ($($operation:literal => $method:ident),*) => {
            match rt.op {
                $($operation => {
                    let request = from_json(concat!($operation, "Request"), args).map_err(invalid)?;
                    let response = s.$method(Request::new(request)).await?.into_inner();
                    proto_json(concat!($operation, "Response"), &response).map_err(internal)?
                },)*
                _ => return Err(Status::unimplemented("unsupported operation").into()),
            }
        };
    }
    let value = invoke!(
"ServerLive"=>server_live,
"ServerReady"=>server_ready,
"ModelReady"=>model_ready,
"ServerMetadata"=>server_metadata,
"ModelMetadata"=>model_metadata,
"ModelConfig"=>model_config,
"ModelStatistics"=>model_statistics,
"RepositoryIndex"=>repository_index,
"RepositoryModelLoad"=>repository_model_load,
"RepositoryModelUnload"=>repository_model_unload,
"SystemSharedMemoryStatus"=>system_shared_memory_status,
"SystemSharedMemoryRegister"=>system_shared_memory_register,
"SystemSharedMemoryUnregister"=>system_shared_memory_unregister,
"CudaSharedMemoryStatus"=>cuda_shared_memory_status,
"CudaSharedMemoryRegister"=>cuda_shared_memory_register,
"CudaSharedMemoryUnregister"=>cuda_shared_memory_unregister,
"TraceSetting"=>trace_setting,
"LogSettings"=>log_settings);
    if matches!(rt.op, "ServerLive" | "ServerReady" | "ModelReady") {
        let ok = value["live"] == true || value["ready"] == true;
        return Ok(if ok {
            StatusCode::OK
        } else {
            StatusCode::SERVICE_UNAVAILABLE
        }
        .into_response());
    }
    Ok(Json(to_http(rt.op, value)).into_response())
}
fn raw_header(meta: ModelMetadataResponse, n: usize, batched: bool) -> Result<wire::Header> {
    ensure!(
        meta.inputs.len() == 1,
        "raw requests require a single input"
    );
    let t = &meta.inputs[0];
    let mut shape = t.shape.clone();
    if batched {
        *shape.first_mut().context("missing batch dimension")? = 1;
    }
    let width = tensor::width(&t.datatype)?;
    if width == 0 {
        ensure!(
            shape[usize::from(batched)..] == [1],
            "raw BYTES requires shape [1]"
        )
    } else {
        let unknown = shape
            .iter()
            .enumerate()
            .filter(|(_, d)| **d == -1)
            .map(|(i, _)| i)
            .collect::<Vec<_>>();
        if let [i] = unknown[..] {
            shape[i] = 1;
            let unit = tensor::elements(&shape)?
                .checked_mul(width)
                .context("shape overflow")?;
            ensure!(unit > 0 && n.is_multiple_of(unit), "invalid byte length");
            shape[i] = i64::try_from(n / unit)?;
        } else {
            ensure!(unknown.is_empty(), "ambiguous shape")
        }
    }
    Ok(wire::Header {
        parameters: [("binary_data_output".into(), json!(true))].into(),
        inputs: vec![wire::Tensor {
            name: t.name.clone(),
            datatype: Some(t.datatype.clone()),
            shape: Some(shape),
            parameters: [("binary_data_size".into(), json!(n))].into(),
            data: None,
        }],
        ..Default::default()
    })
}
#[derive(Clone)]
pub struct Client {
    url: String,
    origin: String,
    client: reqwest::Client,
}
impl Client {
    pub fn new(url: String) -> Result<Self> {
        let parsed = reqwest::Url::parse(&url)?;
        ensure!(
            matches!(parsed.scheme(), "http" | "https") && parsed.host().is_some(),
            "expected an http or https URL with a host name"
        );
        Ok(Self {
            origin: parsed.origin().ascii_serialization(),
            url: url.trim_end_matches('/').to_owned(),
            client: reqwest::Client::builder()
                .connect_timeout(crate::service::CONNECT_TIMEOUT)
                .build()?,
        })
    }
    async fn send(
        &self,
        path: &str,
        body: Option<Vec<u8>>,
        len: Option<usize>,
    ) -> Rpc<(StatusCode, HeaderMap, Vec<u8>)> {
        let url = format!("{}{path}", self.url);
        let req = if let Some(b) = body {
            let mut req = self.client.post(url).body(b);
            if let Some(n) = len {
                req = req
                    .header(HEADER, n)
                    .header("content-type", "application/octet-stream")
            } else {
                req = req.header("content-type", "application/json")
            }
            req
        } else {
            self.client.get(url)
        };
        let mut res = req.send().await.map_err(|e| {
            if e.is_connect() {
                crate::service::connection_error("HTTP", &self.origin)
            } else {
                Status::unavailable(format!(
                    "HTTP upstream request to {} failed: {}",
                    self.origin,
                    e.without_url()
                ))
            }
        })?;
        let headers = res.headers().clone();
        let status = res.status();
        let mut b = Vec::new();
        while let Some(chunk) = res.chunk().await.map_err(internal)? {
            if chunk.len() > LIMIT - b.len() {
                return Err(Status::resource_exhausted("upstream body too large"));
            }
            b.extend(chunk)
        }
        Ok((status, headers, b))
    }
    pub async fn rpc<I: Message, O: Message + Default>(&self, op: &str, r: &I) -> Rpc<O> {
        let value = proto_json(&format!("{op}Request"), r).map_err(internal)?;
        let (path, body) = outbound(op, value).map_err(invalid)?;
        let (status, _, b) = self
            .send(&path, body.map(|v| v.to_string().into_bytes()), None)
            .await?;
        let value = if matches!(op, "ModelReady" | "ServerReady")
            && (status.is_success() || matches!(status.as_u16(), 404 | 503))
        {
            json!({"ready":status.is_success()})
        } else {
            checked(status, &b)?;
            let value = if b.is_empty() {
                json!({})
            } else {
                serde_json::from_slice(&b).map_err(internal)?
            };
            from_http(op, value).map_err(internal)?
        };
        from_json(&format!("{op}Response"), value).map_err(internal)
    }
    pub async fn infer(&self, r: &ModelInferRequest) -> Rpc<ModelInferResponse> {
        let meta: ServerMetadataResponse = self
            .rpc("ServerMetadata", &ServerMetadataRequest {})
            .await?;
        let (body, len) =
            wire::encode_request(r, meta.extensions.iter().any(|e| e == "binary_tensor_data"))
                .map_err(invalid)?;
        let (status, h, b) = self
            .send(
                &format!("{}/infer", model_path(&r.model_name, &r.model_version)),
                Some(body),
                len,
            )
            .await?;
        checked(status, &b)?;
        let (h, data) = wire::split(&b, length(&h).map_err(internal)?).map_err(internal)?;
        wire::response(h, data, &r.outputs).map_err(internal)
    }
}
fn checked(status: StatusCode, b: &[u8]) -> Rpc<()> {
    if status.is_success() {
        return Ok(());
    }
    let message = serde_json::from_slice::<Value>(b)
        .ok()
        .and_then(|v| v["error"].as_str().map(str::to_owned))
        .unwrap_or_else(|| status.to_string());
    Err(Status::new(
        match status.as_u16() {
            400 | 422 => Code::InvalidArgument,
            401 => Code::Unauthenticated,
            403 => Code::PermissionDenied,
            404 => Code::NotFound,
            429 => Code::ResourceExhausted,
            501 => Code::Unimplemented,
            503 => Code::Unavailable,
            504 => Code::DeadlineExceeded,
            _ => Code::Internal,
        },
        message,
    ))
}
