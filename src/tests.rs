use crate::{
    proto::{infer_parameter::ParameterChoice, *},
    settings::{ParameterMatching, RequestMatching},
    store::{Key, Record, Store},
    tensor, wire,
};
use prost::Message;
use serde_json::json;
use std::collections::BTreeMap;

fn config() -> RequestMatching {
    RequestMatching {
        match_id: false,
        parameter_matching: ParameterMatching::Disable,
        parameter_keys: vec![],
        input_parameter_matching: ParameterMatching::Disable,
        input_parameter_keys: Default::default(),
        output_parameter_matching: ParameterMatching::Disable,
        output_parameter_keys: Default::default(),
        match_pruned_output: false,
    }
}
fn req(value: u32) -> ModelInferRequest {
    ModelInferRequest {
        model_name: "simple".into(),
        id: "first".into(),
        inputs: vec![model_infer_request::InferInputTensor {
            name: "input".into(),
            datatype: "UINT32".into(),
            shape: vec![1],
            contents: Some(InferTensorContents {
                uint_contents: vec![value],
                ..Default::default()
            }),
            ..Default::default()
        }],
        ..Default::default()
    }
}
#[test]
fn raw_and_typed_have_the_same_key_and_distinct_values_do_not() {
    let r = req(7);
    let key = Key::new(&r, &config()).unwrap();
    let mut raw = r.clone();
    raw.raw_input_contents.push(7u32.to_le_bytes().to_vec());
    assert!(Key::new(&raw, &config()).is_err());
    raw.inputs[0].contents = None;
    assert_eq!(Key::new(&raw, &config()).unwrap(), key);
    assert_ne!(Key::new(&req(8), &config()).unwrap(), key);
}
#[test]
fn data_is_bound_to_names_shapes_and_boundaries() {
    let mut r = req(1);
    r.inputs.push(r.inputs[0].clone());
    assert!(Key::new(&r, &config()).is_err());
    r.inputs[1].name = "second".into();
    r.inputs[1].contents = req(2).inputs.remove(0).contents;
    let key = Key::new(&r, &config()).unwrap();
    r.inputs.reverse();
    assert_eq!(Key::new(&r, &config()).unwrap(), key);
    r.inputs[0].name = "input".into();
    r.inputs[1].name = "second".into();
    assert_ne!(Key::new(&r, &config()).unwrap(), key);
    r.inputs[0].shape = vec![2];
    assert!(Key::new(&r, &config()).is_err());
}
#[test]
fn matching_filters_work_at_all_three_levels() {
    let a = req(1);
    let mut b = a.clone();
    let mut c = config();
    let v = InferParameter {
        parameter_choice: Some(ParameterChoice::Uint64Param(7)),
    };
    b.parameters.insert("p".into(), v.clone());
    assert_eq!(Key::new(&a, &c).unwrap(), Key::new(&b, &c).unwrap());
    c.parameter_matching = ParameterMatching::MatchKeys;
    c.parameter_keys = vec!["p".into()];
    assert_ne!(Key::new(&a, &c).unwrap(), Key::new(&b, &c).unwrap());
    c.parameter_matching = ParameterMatching::IgnoreKeys;
    assert_eq!(Key::new(&a, &c).unwrap(), Key::new(&b, &c).unwrap());
    b.inputs[0].parameters.insert("p".into(), v.clone());
    c.input_parameter_matching = ParameterMatching::MatchKeys;
    c.input_parameter_keys
        .insert("input".into(), vec!["p".into()]);
    assert_ne!(Key::new(&a, &c).unwrap(), Key::new(&b, &c).unwrap());
    let mut a = b.clone();
    let t = model_infer_request::InferRequestedOutputTensor {
        name: "output".into(),
        parameters: BTreeMap::new(),
    };
    a.outputs.push(t.clone());
    b.outputs.push(t);
    b.outputs[0].parameters.insert("p".into(), v);
    assert_eq!(Key::new(&a, &c).unwrap(), Key::new(&b, &c).unwrap());
    c.output_parameter_matching = ParameterMatching::IgnoreKeys;
    assert_ne!(Key::new(&a, &c).unwrap(), Key::new(&b, &c).unwrap());
}
#[tokio::test]
async fn atomic_recordings_survive_restart_and_prune_matching_payloads() {
    let dir = tempfile::tempdir().unwrap();
    let store = Store::open(dir.path()).unwrap();
    let key = Key::new(&req(9), &config()).unwrap();
    let outputs = ["a", "b"].map(|name| model_infer_response::InferOutputTensor {
        name: name.into(),
        shape: vec![1],
        datatype: "UINT8".into(),
        ..Default::default()
    });
    let out = ModelInferResponse {
        model_name: "simple".into(),
        model_version: "42".into(),
        outputs: outputs.to_vec(),
        raw_output_contents: vec![vec![3], vec![8]],
        ..Default::default()
    };
    let record = Record::Infer {
        key,
        outputs: vec!["a".into(), "b".into()],
        resolved: "42".into(),
    };
    let (a, b) = tokio::join!(
        store.put(record.clone(), out.encode_to_vec()),
        store.put(record, out.encode_to_vec())
    );
    a.unwrap();
    b.unwrap();
    let store = Store::open(dir.path()).unwrap();
    assert!(store.ready("simple", "42").await);
    assert!(!store.ready("simple", "41").await);
    let mut r = req(9);
    r.outputs
        .push(model_infer_request::InferRequestedOutputTensor {
            name: "b".into(),
            ..Default::default()
        });
    let key = Key::new(&r, &config()).unwrap();
    assert!(store.infer(&key, false).await.unwrap().is_none());
    let replay = store.infer(&key, true).await.unwrap().unwrap();
    assert_eq!(replay.outputs, vec![outputs[1].clone()]);
    assert_eq!(replay.raw_output_contents, vec![vec![8]]);
    assert_eq!(replay.model_version, "42");
    let files = std::fs::read_dir(dir.path().join("v2"))
        .unwrap()
        .collect::<Result<Vec<_>, _>>()
        .unwrap();
    assert_eq!(files.len(), 1);
    let path = files[0].path();
    let mut bytes = std::fs::read(&path).unwrap();
    *bytes.last_mut().unwrap() ^= 1;
    std::fs::write(&path, bytes).unwrap();
    assert!(
        store
            .infer(&key, true)
            .await
            .unwrap_err()
            .to_string()
            .contains(path.to_str().unwrap())
    );
}
#[test]
fn malformed_header_reports_its_path() {
    let dir = tempfile::tempdir().unwrap();
    Store::open(dir.path()).unwrap();
    let path = dir.path().join("v2/broken.rec");
    std::fs::write(&path, [0xff; 4]).unwrap();
    assert!(
        Store::open(dir.path())
            .err()
            .unwrap()
            .to_string()
            .contains(path.to_str().unwrap())
    );
}
#[test]
fn tensor_datatypes_roundtrip_json_and_binary() {
    for (dt, data) in [
        ("BOOL", json!([true])),
        ("INT8", json!([-2])),
        ("INT16", json!([-2])),
        ("INT32", json!([-2])),
        ("INT64", json!([i64::MIN])),
        ("UINT8", json!([255])),
        ("UINT16", json!([200])),
        ("UINT32", json!([500])),
        ("UINT64", json!([u64::MAX])),
        ("FP16", json!([1.5])),
        ("BF16", json!([1.5])),
        ("FP32", json!([1.5])),
        ("FP64", json!([1.5])),
        ("BYTES", json!(["hello"])),
    ] {
        let bytes = tensor::from_json(dt, &[1], &data).unwrap();
        assert_eq!(tensor::to_json(dt, &[1], &bytes).unwrap(), data);
    }
    assert!(tensor::validate("BYTES", &[1], &[7, 0, 0, 0, 1]).is_err());
    assert!(tensor::from_json("UINT8", &[1], &json!([256])).is_err());
}
#[test]
fn per_output_encoding_and_binary_length_validation() {
    let header=serde_json::from_value(json!({"parameters":{"binary_data_output":true},"inputs":[{"name":"in","datatype":"BOOL","shape":[1],"parameters":{"binary_data_size":1}}],"outputs":[{"name":"a","parameters":{"binary_data":false}},{"name":"b"}]})).unwrap();
    let (_, enc) = wire::request("x".into(), "".into(), header, &[1]).unwrap();
    let outputs = ["a", "b"].map(|n| model_infer_response::InferOutputTensor {
        name: n.into(),
        datatype: "BOOL".into(),
        shape: vec![1],
        ..Default::default()
    });
    let res = ModelInferResponse {
        outputs: outputs.to_vec(),
        raw_output_contents: vec![vec![1], vec![0]],
        ..Default::default()
    };
    let (encoded, len) = wire::encode_response(&res, &enc).unwrap();
    let (h, b) = wire::split(&encoded, len).unwrap();
    assert_eq!(h.outputs[0].data, Some(json!([true])));
    assert_eq!(b, &[0]);
    assert!(wire::response(h, &[], &[]).is_err());
    assert!(wire::split(&encoded, Some(encoded.len() + 1)).is_err());
}
#[test]
fn extension_http_envelopes_roundtrip() {
    use crate::extension::*;
    let reg = CudaSharedMemoryRegisterRequest {
        name: "region 1".into(),
        raw_handle: vec![0, 255],
        device_id: 0,
        byte_size: 16,
    };
    let (path, body) = outbound(
        "CudaSharedMemoryRegister",
        proto_json("CudaSharedMemoryRegisterRequest", &reg).unwrap(),
    )
    .unwrap();
    assert_eq!(path, "/v2/cudasharedmemory/region/region%201/register");
    let args = bind_body(
        "CudaSharedMemoryRegister",
        json!({"name":"region 1"}),
        body.unwrap(),
    )
    .unwrap();
    assert_eq!(
        reg,
        from_json("CudaSharedMemoryRegisterRequest", args).unwrap()
    );
    for (op, data) in [
        (
            "TraceSetting",
            json!({"trace_level":["TIMESTAMPS"],"trace_rate":"10","trace_file":null}),
        ),
        (
            "LogSettings",
            json!({"log_verbose_level":0,"log_info":false}),
        ),
        ("RepositoryIndex", json!([{"name":"m","state":"READY"}])),
        (
            "SystemSharedMemoryStatus",
            json!([{"name":"x","key":"/x","offset":0,"byte_size":2}]),
        ),
    ] {
        assert_eq!(to_http(op, from_http(op, data.clone()).unwrap()), data)
    }
}
#[test]
fn model_properties_and_parameter_types_survive_the_wire() {
    use crate::extension::*;
    let meta = ModelMetadataResponse {
        properties: [("example".into(), "value".into())].into(),
        ..Default::default()
    };
    assert_eq!(
        proto_json("ModelMetadataResponse", &meta).unwrap()["properties"],
        json!({"example":"value"})
    );
    let mut r = req(3);
    let mut c = config();
    c.parameter_matching = ParameterMatching::IgnoreKeys;
    let v = InferParameter {
        parameter_choice: Some(ParameterChoice::Int64Param(7)),
    };
    r.parameters.insert("p".into(), v);
    let signed = Key::new(&r, &c).unwrap();
    r.parameters.get_mut("p").unwrap().parameter_choice = Some(ParameterChoice::Uint64Param(7));
    assert_ne!(signed, Key::new(&r, &c).unwrap());
}
#[test]
fn shared_memory_tensors_preserve_inline_buffer_positions() {
    let hdr=serde_json::from_value(json!({"inputs":[
        {"name":"shm","datatype":"UINT8","shape":[2],"parameters":{"shared_memory_region":"r","shared_memory_byte_size":2}},
        {"name":"inline","datatype":"UINT8","shape":[1],"data":[9]}],
        "outputs":[{"name":"out","parameters":{"shared_memory_region":"r","shared_memory_byte_size":1}}]})).unwrap();
    let (r, enc) = wire::request("m".into(), "".into(), hdr, &[]).unwrap();
    assert!(crate::service::live_only(&r));
    assert_eq!(r.raw_input_contents, vec![vec![9]]);
    let (b, n) = wire::encode_request(&r, true).unwrap();
    let (h, raw) = wire::split(&b, n).unwrap();
    assert_eq!(h.inputs[0].parameters["shared_memory_region"], "r");
    assert_eq!(raw, &[9]);
    let hdr =
        serde_json::from_value(json!({"outputs":[{"name":"out","datatype":"UINT8","shape":[1]}]}))
            .unwrap();
    let out = wire::response(hdr, &[], &r.outputs).unwrap();
    let (b, n) = wire::encode_response(&out, &enc).unwrap();
    assert!(n.is_none());
    assert!(wire::split(&b, n).unwrap().0.outputs[0].data.is_none());
}
