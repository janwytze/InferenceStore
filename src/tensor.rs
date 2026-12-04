use crate::proto::InferTensorContents;
use anyhow::{Context, Result, bail, ensure};
use serde_json::{Value, json};

pub fn elements(shape: &[i64]) -> Result<usize> {
    shape.iter().try_fold(1usize, |n, &d| {
        n.checked_mul(usize::try_from(d).context("negative tensor dimension")?)
            .context("tensor shape overflow")
    })
}
pub fn width(dt: &str) -> Result<usize> {
    Ok(match dt {
        "BOOL" | "UINT8" | "INT8" => 1,
        "UINT16" | "INT16" | "FP16" | "BF16" => 2,
        "UINT32" | "INT32" | "FP32" => 4,
        "UINT64" | "INT64" | "FP64" => 8,
        "BYTES" => 0,
        _ => bail!("unsupported datatype {dt}"),
    })
}
pub fn validate(dt: &str, shape: &[i64], bytes: &[u8]) -> Result<()> {
    let count = elements(shape)?;
    let size = width(dt)?;
    if size == 0 {
        let mut rest = bytes;
        for _ in 0..count {
            let (_, tail) = byte_element(rest)?;
            rest = tail;
        }
        ensure!(rest.is_empty(), "excess BYTES payload");
    } else {
        ensure!(
            count.checked_mul(size) == Some(bytes.len()),
            "tensor size disagrees with shape and datatype"
        );
        ensure!(
            dt != "BOOL" || bytes.iter().all(|b| *b <= 1),
            "invalid BOOL"
        );
    }
    Ok(())
}
fn byte_element(bytes: &[u8]) -> Result<(&[u8], &[u8])> {
    let (len, data) = bytes.split_at_checked(4).context("missing BYTES length")?;
    data.split_at_checked(u32::from_le_bytes(len.try_into()?) as usize)
        .context("short BYTES element")
}
fn push_bytes(out: &mut Vec<u8>, b: &[u8]) -> Result<()> {
    out.extend(u32::try_from(b.len())?.to_le_bytes());
    out.extend(b);
    Ok(())
}
pub fn typed(dt: &str, c: &InferTensorContents) -> Result<Vec<u8>> {
    let mut out = Vec::new();
    macro_rules! copy {
        ($field:ident,$ty:ty) => {
            for &v in &c.$field {
                out.extend(<$ty>::try_from(v)?.to_le_bytes());
            }
        };
    }
    match dt {
        "BOOL" => out.extend(c.bool_contents.iter().map(|&x| u8::from(x))),
        "INT8" => copy!(int_contents, i8),
        "INT16" => copy!(int_contents, i16),
        "INT32" => copy!(int_contents, i32),
        "INT64" => copy!(int64_contents, i64),
        "UINT8" => copy!(uint_contents, u8),
        "UINT16" => copy!(uint_contents, u16),
        "UINT32" => copy!(uint_contents, u32),
        "UINT64" => copy!(uint64_contents, u64),
        "FP32" => {
            for x in &c.fp32_contents {
                out.extend(x.to_le_bytes())
            }
        }
        "FP64" => {
            for x in &c.fp64_contents {
                out.extend(x.to_le_bytes())
            }
        }
        "BYTES" => {
            for x in &c.bytes_contents {
                push_bytes(&mut out, x)?
            }
        }
        _ => bail!("{dt} requires raw contents"),
    }
    let counts = [
        c.bool_contents.len(),
        c.int_contents.len(),
        c.int64_contents.len(),
        c.uint_contents.len(),
        c.uint64_contents.len(),
        c.fp32_contents.len(),
        c.fp64_contents.len(),
        c.bytes_contents.len(),
    ];
    ensure!(
        counts.into_iter().filter(|n| *n > 0).count() <= 1
            && (!out.is_empty() || counts.iter().all(|n| *n == 0)),
        "wrong typed contents for {dt}"
    );
    Ok(out)
}
pub fn from_json(dt: &str, shape: &[i64], data: &Value) -> Result<Vec<u8>> {
    fn append(dt: &str, v: &Value, out: &mut Vec<u8>) -> Result<()> {
        if let Some(items) = v.as_array() {
            for item in items {
                append(dt, item, out)?
            }
            return Ok(());
        }
        macro_rules! int {
            ($ty:ty,$get:ident) => {
                out.extend(<$ty>::try_from(v.$get().context("expected integer")?)?.to_le_bytes())
            };
        }
        match dt {
            "BOOL" => out.push(v.as_bool().context("expected bool")?.into()),
            "INT8" => int!(i8, as_i64),
            "INT16" => int!(i16, as_i64),
            "INT32" => int!(i32, as_i64),
            "INT64" => int!(i64, as_i64),
            "UINT8" => int!(u8, as_u64),
            "UINT16" => int!(u16, as_u64),
            "UINT32" => int!(u32, as_u64),
            "UINT64" => int!(u64, as_u64),
            "FP16" => out
                .extend(half::f16::from_f64(v.as_f64().context("expected number")?).to_le_bytes()),
            "BF16" => out
                .extend(half::bf16::from_f64(v.as_f64().context("expected number")?).to_le_bytes()),
            "FP32" => out.extend((v.as_f64().context("expected number")? as f32).to_le_bytes()),
            "FP64" => out.extend(v.as_f64().context("expected number")?.to_le_bytes()),
            "BYTES" => push_bytes(out, v.as_str().context("expected string")?.as_bytes())?,
            _ => bail!("unsupported datatype {dt}"),
        }
        Ok(())
    }
    fn nested(value: &Value, dims: &[i64]) -> bool {
        match dims.split_first() {
            None => !value.is_array(),
            Some((&dim, rest)) => value.as_array().is_some_and(|items| {
                usize::try_from(dim) == Ok(items.len())
                    && items.iter().all(|item| nested(item, rest))
            }),
        }
    }
    let items = data.as_array().context("expected tensor data array")?;
    ensure!(
        !items.iter().any(Value::is_array) || nested(data, shape),
        "nested tensor dimensions disagree with shape"
    );
    let mut out = Vec::new();
    append(dt, data, &mut out)?;
    validate(dt, shape, &out)?;
    Ok(out)
}
pub fn to_json(dt: &str, shape: &[i64], mut data: &[u8]) -> Result<Value> {
    validate(dt, shape, data)?;
    let mut values = Vec::new();
    while !data.is_empty() {
        if dt == "BYTES" {
            let (item, tail) = byte_element(data)?;
            values.push(json!(std::str::from_utf8(item)?));
            data = tail;
            continue;
        }
        let (b, tail) = data.split_at(width(dt)?);
        data = tail;
        macro_rules! num {
            ($ty:ty) => {
                <$ty>::from_le_bytes(b.try_into()?)
            };
        }
        let value = match dt {
            "BOOL" => json!(b[0] != 0),
            "INT8" => json!(num!(i8)),
            "INT16" => json!(num!(i16)),
            "INT32" => json!(num!(i32)),
            "INT64" => json!(num!(i64)),
            "UINT8" => json!(b[0]),
            "UINT16" => json!(num!(u16)),
            "UINT32" => json!(num!(u32)),
            "UINT64" => json!(num!(u64)),
            "FP16" => json!(num!(half::f16).to_f32()),
            "BF16" => json!(num!(half::bf16).to_f32()),
            "FP32" => json!(num!(f32)),
            "FP64" => json!(num!(f64)),
            _ => unreachable!(),
        };
        ensure!(
            !value.is_null(),
            "non-finite float requires binary encoding"
        );
        values.push(value);
    }
    Ok(Value::Array(values))
}
