//! Triton JSON headers and their optional concatenated binary tensor payloads.
use crate::{proto::*, tensor};
use anyhow::{Context, Result, bail, ensure};
use infer_parameter::ParameterChoice as P;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::BTreeMap;

pub type Parameters = BTreeMap<String, InferParameter>;
#[derive(Default, Serialize, Deserialize)]
pub struct Header {
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub model_name: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub model_version: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub id: String,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub parameters: BTreeMap<String, Value>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub inputs: Vec<Tensor>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub outputs: Vec<Tensor>,
}
#[derive(Default, Serialize, Deserialize)]
pub struct Tensor {
    pub name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub datatype: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub shape: Option<Vec<i64>>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub parameters: BTreeMap<String, Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub data: Option<Value>,
}
fn unpack(map: BTreeMap<String, Value>) -> Result<Parameters> {
    map.into_iter()
        .map(|(k, v)| {
            let p = match v {
                Value::Bool(b) => P::BoolParam(b),
                Value::String(s) => P::StringParam(s),
                Value::Number(n) => {
                    if let Some(i) = n.as_i64() {
                        P::Int64Param(i)
                    } else if let Some(u) = n.as_u64() {
                        P::Uint64Param(u)
                    } else {
                        P::DoubleParam(n.as_f64().context("invalid number")?)
                    }
                }
                _ => bail!("invalid parameter {k}"),
            };
            Ok((
                k,
                InferParameter {
                    parameter_choice: Some(p),
                },
            ))
        })
        .collect()
}
fn pack(p: &Parameters) -> Result<BTreeMap<String, Value>> {
    p.iter()
        .map(|(k, v)| {
            Ok((
                k.clone(),
                match v.parameter_choice.as_ref().context("empty parameter")? {
                    P::BoolParam(x) => json!(x),
                    P::StringParam(x) => json!(x),
                    P::DoubleParam(x) => json!(x),
                    P::Int64Param(x) => json!(x),
                    P::Uint64Param(x) => json!(x),
                },
            ))
        })
        .collect()
}
#[derive(Default)]
pub struct Encoding {
    shared: std::collections::BTreeSet<String>,
    pub binary: bool,
    overrides: BTreeMap<String, bool>,
}
pub fn split(body: &[u8], len: Option<usize>) -> Result<(Header, &[u8])> {
    let (header, bytes) = body
        .split_at_checked(len.unwrap_or(body.len()))
        .context("invalid inference header length")?;
    Ok((serde_json::from_slice(header)?, bytes))
}
fn take_data(t: &mut Tensor, rest: &mut &[u8]) -> Result<Vec<u8>> {
    let dt = t.datatype.as_deref().context("missing datatype")?;
    let shape = t.shape.as_deref().context("missing shape")?;
    if let Some(len) = t.parameters.remove("binary_data_size") {
        ensure!(t.data.is_none(), "mixed tensor encodings");
        let n = usize::try_from(len.as_u64().context("invalid binary length")?)?;
        let (b, tail) = rest
            .split_at_checked(n)
            .context("truncated binary tensor")?;
        *rest = tail;
        tensor::validate(dt, shape, b)?;
        Ok(b.to_vec())
    } else if t.parameters.contains_key("shared_memory_region") {
        Ok(Vec::new())
    } else {
        tensor::from_json(dt, shape, &t.data.take().context("missing tensor data")?)
    }
}
pub fn request(
    name: String,
    version: String,
    mut h: Header,
    mut b: &[u8],
) -> Result<(ModelInferRequest, Encoding)> {
    let mut enc = Encoding::default();
    if let Some(v) = h.parameters.remove("binary_data_output") {
        enc.binary = v.as_bool().context("invalid binary_data_output")?
    }
    let mut r = ModelInferRequest {
        model_name: name,
        model_version: version,
        id: h.id,
        parameters: unpack(h.parameters)?,
        ..Default::default()
    };
    for mut t in h.inputs {
        let data = take_data(&mut t, &mut b)?;
        if !t.parameters.contains_key("shared_memory_region") {
            r.raw_input_contents.push(data);
        }
        r.inputs.push(model_infer_request::InferInputTensor {
            name: t.name,
            datatype: t.datatype.context("missing datatype")?,
            shape: t.shape.context("missing shape")?,
            parameters: unpack(t.parameters)?,
            contents: None,
        })
    }
    for mut t in h.outputs {
        if t.parameters.contains_key("shared_memory_region") {
            enc.shared.insert(t.name.clone());
        }
        if let Some(v) = t.parameters.remove("binary_data") {
            enc.overrides
                .insert(t.name.clone(), v.as_bool().context("invalid binary_data")?);
        }
        r.outputs
            .push(model_infer_request::InferRequestedOutputTensor {
                name: t.name,
                parameters: unpack(t.parameters)?,
            })
    }
    ensure!(b.is_empty(), "excess binary payload");
    Ok((r, enc))
}
pub fn response(
    h: Header,
    mut b: &[u8],
    requested: &[model_infer_request::InferRequestedOutputTensor],
) -> Result<ModelInferResponse> {
    let mut r = ModelInferResponse {
        model_name: h.model_name,
        model_version: h.model_version,
        id: h.id,
        parameters: unpack(h.parameters)?,
        ..Default::default()
    };
    for mut t in h.outputs {
        let shared = requested
            .iter()
            .any(|o| o.name == t.name && o.parameters.contains_key("shared_memory_region"));
        r.raw_output_contents.push(if shared {
            Vec::new()
        } else {
            take_data(&mut t, &mut b)?
        });
        r.outputs.push(model_infer_response::InferOutputTensor {
            name: t.name,
            datatype: t.datatype.context("missing datatype")?,
            shape: t.shape.context("missing shape")?,
            parameters: unpack(t.parameters)?,
            contents: None,
        })
    }
    ensure!(b.is_empty(), "excess binary payload");
    Ok(r)
}
struct Body {
    bytes: Vec<u8>,
    binary: bool,
}
impl Body {
    fn tensor(
        &mut self,
        mut t: Tensor,
        c: Option<&InferTensorContents>,
        raw: Option<&Vec<u8>>,
        binary: bool,
    ) -> Result<Tensor> {
        if t.parameters.contains_key("shared_memory_region") {
            return Ok(t);
        }
        let dt = t.datatype.as_deref().context("missing datatype")?;
        let shape = t.shape.as_deref().context("missing shape")?;
        let typed;
        let bytes = match (raw, c) {
            (Some(r), None) => r,
            (None, Some(c)) => {
                typed = tensor::typed(dt, c)?;
                &typed
            }
            _ => bail!("missing or mixed tensor content"),
        };
        tensor::validate(dt, shape, bytes)?;
        if binary {
            self.binary = true;
            t.parameters
                .insert("binary_data_size".into(), json!(bytes.len()));
            self.bytes.extend(bytes)
        } else {
            t.data = Some(tensor::to_json(dt, shape, bytes)?)
        }
        Ok(t)
    }
    fn finish(self, h: Header) -> Result<(Vec<u8>, Option<usize>)> {
        let mut b = serde_json::to_vec(&h)?;
        let n = b.len();
        b.extend(self.bytes);
        Ok((b, self.binary.then_some(n)))
    }
}
pub fn encode_response(r: &ModelInferResponse, enc: &Encoding) -> Result<(Vec<u8>, Option<usize>)> {
    let mut h = Header {
        model_name: r.model_name.clone(),
        model_version: r.model_version.clone(),
        id: r.id.clone(),
        parameters: pack(&r.parameters)?,
        ..Default::default()
    };
    let mut body = Body {
        bytes: vec![],
        binary: false,
    };
    for (i, t) in r.outputs.iter().enumerate() {
        let tensor = Tensor {
            name: t.name.clone(),
            shape: Some(t.shape.clone()),
            datatype: Some(t.datatype.clone()),
            parameters: pack(&t.parameters)?,
            data: None,
        };
        if enc.shared.contains(&t.name) {
            h.outputs.push(tensor);
            continue;
        }
        h.outputs.push(body.tensor(
            tensor,
            t.contents.as_ref(),
            r.raw_output_contents.get(i),
            *enc.overrides.get(&t.name).unwrap_or(&enc.binary),
        )?)
    }
    body.finish(h)
}
pub fn encode_request(r: &ModelInferRequest, binary: bool) -> Result<(Vec<u8>, Option<usize>)> {
    let mut h = Header {
        id: r.id.clone(),
        parameters: pack(&r.parameters)?,
        ..Default::default()
    };
    if binary {
        h.parameters
            .insert("binary_data_output".into(), json!(true));
    }
    let mut body = Body {
        bytes: vec![],
        binary: false,
    };
    let mut raw = r.raw_input_contents.iter();
    for t in &r.inputs {
        h.inputs.push(body.tensor(
            Tensor {
                name: t.name.clone(),
                shape: Some(t.shape.clone()),
                datatype: Some(t.datatype.clone()),
                parameters: pack(&t.parameters)?,
                data: None,
            },
            t.contents.as_ref(),
            if t.parameters.contains_key("shared_memory_region") || t.contents.is_some() {
                None
            } else {
                raw.next()
            },
            binary,
        )?)
    }
    ensure!(raw.next().is_none(), "extra raw input data");
    for t in &r.outputs {
        h.outputs.push(Tensor {
            name: t.name.clone(),
            parameters: pack(&t.parameters)?,
            ..Default::default()
        })
    }
    body.finish(h)
}
