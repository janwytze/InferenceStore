//! Translate Triton's HTTP extension envelopes to their protobuf equivalents.
use anyhow::{Context, Result, bail};
use base64::{Engine, engine::general_purpose::STANDARD};
use prost::Message;
use prost_reflect::{DescriptorPool, DynamicMessage, SerializeOptions};
use serde_json::{Value, json};
use std::sync::LazyLock;
static POOL: LazyLock<DescriptorPool> = LazyLock::new(|| {
    DescriptorPool::decode(include_bytes!(concat!(env!("OUT_DIR"), "/protocol.bin")).as_slice())
        .expect("generated descriptors")
});
pub fn proto_json(name: &str, m: &impl Message) -> Result<Value> {
    let d = POOL
        .get_message_by_name(&format!("inference.{name}"))
        .context("unknown protobuf type")?;
    let m = DynamicMessage::decode(d, m.encode_to_vec().as_slice())?;
    Ok(m.serialize_with_options(
        serde_json::value::Serializer,
        &SerializeOptions::new()
            .skip_default_fields(false)
            .use_proto_field_name(true)
            .stringify_64_bit_integers(false),
    )?)
}
pub fn from_json<M: Message + Default>(name: &str, v: Value) -> Result<M> {
    let d = POOL
        .get_message_by_name(&format!("inference.{name}"))
        .context("unknown protobuf type")?;
    Ok(M::decode(
        DynamicMessage::deserialize(d, v)?
            .encode_to_vec()
            .as_slice(),
    )?)
}
pub fn supported(s: &str) -> bool {
    matches!(
        s,
        "classification"
            | "sequence"
            | "schedule_policy"
            | "model_configuration"
            | "model_repository"
            | "model_repository(unload_dependents)"
            | "statistics"
            | "trace"
            | "logging"
            | "system_shared_memory"
            | "cuda_shared_memory"
            | "parameters"
    )
}
pub fn model_path(name: &str, version: &str) -> String {
    let mut p = format!("/v2/models/{}", urlencoding::encode(name));
    if !version.is_empty() {
        p.push_str(&format!("/versions/{}", urlencoding::encode(version)))
    }
    p
}
fn route(k: &str, s: &str) -> String {
    if s.is_empty() {
        String::new()
    } else {
        format!("/{k}/{}", urlencoding::encode(s))
    }
}
fn string(v: &Value, k: &str) -> String {
    v[k].as_str().unwrap_or_default().into()
}
pub fn outbound(op: &str, mut v: Value) -> Result<(String, Option<Value>)> {
    let model = model_path(&string(&v, "name"), &string(&v, "version"));
    let name = string(&v, "name");
    let repo = string(&v, "repository_name");
    let model_name = string(&v, "model_name");
    let repository = if repo.is_empty() {
        "/v2/repository".into()
    } else {
        format!("/v2/repository/{}", urlencoding::encode(&repo))
    };
    Ok(match op {
        "ServerReady" => ("/v2/health/ready".into(), None),
        "ServerMetadata" => ("/v2".into(), None),
        "ModelMetadata" => (model, None),
        "ModelReady" => (format!("{model}/ready"), None),
        "ModelConfig" => (format!("{model}/config"), None),
        "ModelStatistics" => (
            if name.is_empty() {
                "/v2/models/stats".into()
            } else {
                format!("{model}/stats")
            },
            None,
        ),
        "RepositoryIndex" => (
            format!("{repository}/index"),
            Some(json!({"ready":v["ready"].as_bool().unwrap_or(false)})),
        ),
        "RepositoryModelLoad" | "RepositoryModelUnload" => {
            let mut params = json!({});
            if let Some(map) = v["parameters"].as_object() {
                for (k, val) in map {
                    params[k] = val
                        .as_object()
                        .and_then(|m| m.values().next())
                        .cloned()
                        .context("missing repository parameter")?
                }
            }
            (
                format!(
                    "{repository}/models/{}/{}",
                    urlencoding::encode(&model_name),
                    if op.ends_with("Unload") {
                        "unload"
                    } else {
                        "load"
                    }
                ),
                Some(json!({"parameters":params})),
            )
        }
        "LogSettings" | "TraceSetting" => {
            let body = settings_body(op, &v);
            let path = if op == "LogSettings" {
                "/v2/logging".into()
            } else if model_name.is_empty() {
                "/v2/trace/setting".into()
            } else {
                format!("{}/trace/setting", model_path(&model_name, ""))
            };
            (path, Some(body))
        }
        _ if op.contains("SharedMemory") => {
            let kind = if op.starts_with("Cuda") {
                "cudasharedmemory"
            } else {
                "systemsharedmemory"
            };
            let action = if op.ends_with("Status") {
                "status"
            } else if op.ends_with("Unregister") {
                "unregister"
            } else {
                "register"
            };
            if let Some(m) = v.as_object_mut() {
                m.remove("name");
                if let Some(raw) = m.remove("raw_handle") {
                    m.insert("raw_handle".into(), json!({"b64":raw}));
                }
            }
            (
                format!("/v2/{kind}{}/{action}", route("region", &name)),
                (action != "status").then_some(v),
            )
        }
        _ => bail!("unknown operation {op}"),
    })
}
pub fn bind_body(op: &str, mut args: Value, body: Value) -> Result<Value> {
    match op {
        "RepositoryIndex" => args["ready"] = json!(body["ready"].as_bool().unwrap_or(false)),
        "RepositoryModelLoad" | "RepositoryModelUnload" => {
            if let Some(params) = body["parameters"].as_object() {
                for (k, v) in params {
                    let field = if k.starts_with("file:") {
                        STANDARD.decode(v.as_str().context("invalid model file")?)?;
                        "bytes_param"
                    } else if v.is_boolean() {
                        "bool_param"
                    } else if v.is_number() {
                        "int64_param"
                    } else {
                        "string_param"
                    };
                    args["parameters"][k] = json!({(field):v});
                }
            }
        }
        "TraceSetting" | "LogSettings" => {
            if let Some(settings) = body.as_object() {
                for (k, v) in settings {
                    args["settings"][k] = setting(op, v)
                }
            }
        }
        _ if op.ends_with("Register") => {
            for (k, v) in body.as_object().context("expected registration object")? {
                if k != "name" {
                    args[k] = if k == "raw_handle" {
                        v["b64"].clone()
                    } else {
                        v.clone()
                    }
                }
            }
        }
        _ => {}
    }
    Ok(args)
}
fn setting(op: &str, v: &Value) -> Value {
    if op == "TraceSetting" {
        match v {
            Value::Null => json!({"value":[]}),
            Value::Array(_) => json!({"value":v}),
            _ => json!({"value":[v]}),
        }
    } else if v.is_boolean() {
        json!({"bool_param":v})
    } else if v.is_number() {
        json!({"uint32_param":v})
    } else {
        json!({"string_param":v})
    }
}
fn settings_body(op: &str, v: &Value) -> Value {
    let mut body = json!({});
    if let Some(map) = v["settings"].as_object() {
        for (k, val) in map {
            body[k] = if op == "TraceSetting" {
                let values = val["value"].as_array();
                match values {
                    Some(v) if !v.is_empty() && (k == "trace_level" || v.len() > 1) => {
                        Value::Array(v.clone())
                    }
                    Some(v) => v.first().cloned().unwrap_or(Value::Null),
                    None => Value::Null,
                }
            } else {
                val.as_object()
                    .and_then(|v| v.values().next())
                    .cloned()
                    .unwrap_or(Value::Null)
            };
        }
    }
    body
}
pub fn to_http(op: &str, v: Value) -> Value {
    match op {
        "ModelConfig" => v["config"].clone(),
        "RepositoryIndex" => v.get("models").cloned().unwrap_or(json!([])),
        "TraceSetting" | "LogSettings" => settings_body(op, &v),
        _ if op.ends_with("SharedMemoryStatus") => Value::Array(
            v["regions"]
                .as_object()
                .into_iter()
                .flat_map(|m| m.values().cloned())
                .collect(),
        ),
        _ => v,
    }
}
pub fn from_http(op: &str, v: Value) -> Result<Value> {
    Ok(match op {
        "ModelConfig" => json!({"config":v}),
        "RepositoryIndex" => json!({"models":v}),
        "TraceSetting" | "LogSettings" => bind_body(op, json!({}), v)?,
        _ if op.ends_with("SharedMemoryStatus") => {
            let mut regions = json!({});
            for item in v
                .as_array()
                .context("expected shared memory region array")?
            {
                regions[item["name"].as_str().context("missing region name")?] = item.clone()
            }
            json!({"regions":regions})
        }
        _ => v,
    })
}
