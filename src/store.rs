use crate::{
    proto::*,
    settings::{ParameterMatching, RequestMatching},
    tensor,
};
use anyhow::{Context, Result, ensure};
use blake2::{Blake2s256, Digest};
use prost::Message;
use serde::{Deserialize, Serialize};
use std::{
    collections::BTreeMap,
    io::{Cursor, Read, Seek, SeekFrom, Write},
    path::{Path, PathBuf},
    sync::Arc,
};
use tokio::sync::RwLock;

pub fn digest(b: &[u8]) -> String {
    hex::encode(Blake2s256::digest(b))
}
type Params = BTreeMap<String, String>;
fn params(
    p: &BTreeMap<String, InferParameter>,
    mode: &ParameterMatching,
    keys: &[String],
) -> Params {
    p.iter()
        .filter(|(k, _)| match mode {
            ParameterMatching::Disable => false,
            ParameterMatching::MatchKeys => keys.contains(k),
            ParameterMatching::IgnoreKeys => !keys.contains(k),
        })
        .map(|(k, v)| (k.clone(), hex::encode(v.encode_to_vec())))
        .collect()
}
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct Key {
    pub name: String,
    pub version: String,
    id: String,
    parameters: Params,
    inputs: BTreeMap<String, (String, Vec<i64>, String, Params)>,
    outputs: BTreeMap<String, Params>,
}
impl Key {
    pub fn new(r: &ModelInferRequest, c: &RequestMatching) -> Result<Self> {
        let mut inputs = BTreeMap::new();
        let mut outputs = BTreeMap::new();
        ensure!(
            r.raw_input_contents.is_empty() || r.inputs.len() == r.raw_input_contents.len(),
            "raw input count mismatch"
        );
        for (i, t) in r.inputs.iter().enumerate() {
            let typed;
            let data = match (r.raw_input_contents.get(i), &t.contents) {
                (Some(b), None) => b.as_slice(),
                (None, Some(v)) => {
                    typed = tensor::typed(&t.datatype, v)?;
                    &typed
                }
                (None, None) if tensor::elements(&t.shape)? == 0 => &[],
                _ => anyhow::bail!("supply exactly one encoding per input"),
            };
            tensor::validate(&t.datatype, &t.shape, data)?;
            let p = params(
                &t.parameters,
                &c.input_parameter_matching,
                c.input_parameter_keys
                    .get(&t.name)
                    .map(Vec::as_slice)
                    .unwrap_or_default(),
            );
            ensure!(
                inputs
                    .insert(
                        t.name.clone(),
                        (t.datatype.clone(), t.shape.clone(), digest(data), p)
                    )
                    .is_none(),
                "duplicate input name"
            );
        }
        for t in &r.outputs {
            let p = params(
                &t.parameters,
                &c.output_parameter_matching,
                c.output_parameter_keys
                    .get(&t.name)
                    .map(Vec::as_slice)
                    .unwrap_or_default(),
            );
            ensure!(
                outputs.insert(t.name.clone(), p).is_none(),
                "duplicate requested output"
            );
        }
        Ok(Self {
            name: r.model_name.clone(),
            version: r.model_version.clone(),
            id: if c.match_id {
                r.id.clone()
            } else {
                String::new()
            },
            parameters: params(&r.parameters, &c.parameter_matching, &c.parameter_keys),
            inputs,
            outputs,
        })
    }
    fn covers(&self, k: &Self, available: &[String]) -> bool {
        self.name == k.name
            && self.version == k.version
            && self.id == k.id
            && self.parameters == k.parameters
            && self.inputs == k.inputs
            && !k.outputs.is_empty()
            && k.outputs.iter().all(|(name, p)| {
                available.contains(name)
                    && self
                        .outputs
                        .get(name)
                        .map_or_else(|| self.outputs.is_empty() && p.is_empty(), |old| old == p)
            })
    }
}
#[derive(Clone, Serialize, Deserialize, PartialEq, Eq)]
pub enum Record {
    Infer {
        key: Key,
        outputs: Vec<String>,
        resolved: String,
    },
    Rpc {
        method: String,
        request: String,
    },
    Stream {
        key: Key,
    },
}
#[derive(Clone)]
pub struct Store {
    dir: PathBuf,
    index: Arc<RwLock<BTreeMap<String, Record>>>,
}
impl Store {
    pub fn open(root: &Path) -> Result<Self> {
        let dir = root.join("v2");
        std::fs::create_dir_all(&dir)?;
        let mut index = BTreeMap::new();
        for entry in std::fs::read_dir(&dir)? {
            let path = entry?.path();
            if path.extension().and_then(|v| v.to_str()) != Some("rec") {
                continue;
            }
            let (header, _) = read_header(&path)
                .with_context(|| format!("invalid recording {}", path.display()))?;
            let key = path
                .file_stem()
                .and_then(|v| v.to_str())
                .context("invalid filename")?
                .to_owned();
            index.insert(key, header.record);
        }
        Ok(Self {
            dir,
            index: Arc::new(RwLock::new(index)),
        })
    }
    pub async fn put(&self, r: Record, data: Vec<u8>) -> Result<()> {
        self.put_reader(r, Cursor::new(data)).await
    }
    pub async fn put_reader(
        &self,
        r: Record,
        mut data: impl Read + Seek + Send + 'static,
    ) -> Result<()> {
        let identity = match &r {
            Record::Infer { key, .. } => serde_json::to_vec(&("infer", key))?,
            _ => serde_json::to_vec(&r)?,
        };
        let key = digest(&identity);
        let dest = self.dir.join(format!("{key}.rec"));
        let dir = self.dir.clone();
        let installed = tokio::task::spawn_blocking(move || -> Result<Record> {
            data.rewind()?;
            let (length, checksum) = checksum(&mut data)?;
            data.rewind()?;
            let header = serde_json::to_vec(&Header {
                record: r.clone(),
                length,
                checksum,
            })?;
            ensure!(
                header.len() <= 16 * 1024 * 1024,
                "oversized recording header"
            );
            let mut f = tempfile::NamedTempFile::new_in(&dir)?;
            f.write_all(&u32::try_from(header.len())?.to_le_bytes())?;
            f.write_all(&header)?;
            std::io::copy(&mut data, &mut f)?;
            f.as_file().sync_all()?;
            match f.persist_noclobber(&dest) {
                Ok(_) => Ok(r),
                Err(e) if e.error.kind() == std::io::ErrorKind::AlreadyExists => {
                    Ok(read_header(&dest)?.0.record)
                }
                Err(e) => Err(e.error.into()),
            }
        })
        .await?
        .with_context(|| format!("Could not save recording in {}", self.dir.display()))?;
        self.index.write().await.insert(key, installed);
        Ok(())
    }
    pub async fn get(&self, predicate: impl Fn(&Record) -> bool) -> Result<Option<Vec<u8>>> {
        let Some(mut f) = self.open_payload(predicate).await? else {
            return Ok(None);
        };
        let mut bytes = Vec::new();
        tokio::io::AsyncReadExt::read_to_end(&mut f, &mut bytes).await?;
        Ok(Some(bytes))
    }
    pub async fn open_payload(
        &self,
        predicate: impl Fn(&Record) -> bool,
    ) -> Result<Option<tokio::fs::File>> {
        let key = self
            .index
            .read()
            .await
            .iter()
            .find(|(_, r)| predicate(r))
            .map(|(k, _)| k.clone());
        let Some(k) = key else { return Ok(None) };
        let path = self.dir.join(format!("{k}.rec"));
        Ok(Some(
            tokio::task::spawn_blocking(move || -> Result<_> {
                let (header, mut f) =
                    read_header(&path).with_context(|| path.display().to_string())?;
                let offset = f.stream_position()?;
                ensure!(
                    checksum(&mut f)
                        .with_context(|| path.display().to_string())?
                        .1
                        == header.checksum,
                    "corrupt payload in {}",
                    path.display()
                );
                f.seek(SeekFrom::Start(offset))?;
                Ok(tokio::fs::File::from_std(f))
            })
            .await??,
        ))
    }
    pub async fn ready(&self, name: &str, version: &str) -> bool {
        self.index.read().await.values().any(|r| match r {
            Record::Infer { key, resolved, .. } => {
                key.name == name
                    && (version.is_empty() || resolved == version || key.version == version)
            }
            Record::Stream { key } => {
                key.name == name && (version.is_empty() || key.version == version)
            }
            _ => false,
        })
    }
    pub async fn infer(&self, k: &Key, subset: bool) -> Result<Option<ModelInferResponse>> {
        let mut hit = self
            .get(|r| matches!(r,Record::Infer{key,..} if key==k))
            .await?;
        // An unversioned recording also identifies the version the upstream selected.
        if hit.is_none() && !k.version.is_empty() {
            let mut alias = k.clone();
            alias.version.clear();
            hit = self
                .get(|record| {
                    let Record::Infer {
                        key,
                        resolved,
                        outputs,
                    } = record
                    else {
                        return false;
                    };
                    resolved == &k.version
                        && (key == &alias || (subset && key.covers(&alias, outputs)))
                })
                .await?;
        }
        if hit.is_none() && subset {
            hit = self
                .get(|r| matches!(r,Record::Infer{key,outputs,..} if key.covers(k,outputs)))
                .await?;
        }
        let Some(b) = hit else { return Ok(None) };
        let mut r = ModelInferResponse::decode(b.as_slice())?;
        if !k.outputs.is_empty() {
            let mut raw = std::mem::take(&mut r.raw_output_contents);
            let mut outputs = Vec::new();
            for (i, t) in r.outputs.into_iter().enumerate() {
                if k.outputs.contains_key(&t.name) {
                    outputs.push(t);
                    if !raw.is_empty() {
                        r.raw_output_contents.push(std::mem::take(
                            raw.get_mut(i).context("missing recorded output")?,
                        ))
                    }
                }
            }
            r.outputs = outputs;
        }
        Ok(Some(r))
    }
}
#[derive(Serialize, Deserialize)]
struct Header {
    record: Record,
    length: u64,
    checksum: String,
}
fn read_header(path: &Path) -> Result<(Header, std::fs::File)> {
    let mut f = std::fs::File::open(path)?;
    let mut size = [0; 4];
    f.read_exact(&mut size)?;
    let size = u32::from_le_bytes(size) as usize;
    ensure!(size <= 16 * 1024 * 1024, "oversized recording header");
    let mut header = vec![0; size];
    f.read_exact(&mut header)?;
    let h: Header = serde_json::from_slice(&header)?;
    ensure!(
        f.metadata()?.len().checked_sub(4 + size as u64) == Some(h.length),
        "truncated or oversized recording"
    );
    Ok((h, f))
}
impl Store {
    pub async fn has_inference(&self) -> bool {
        self.index
            .read()
            .await
            .values()
            .any(|r| matches!(r, Record::Infer { .. } | Record::Stream { .. }))
    }
    pub async fn has_rpc(&self, method: &str) -> bool {
        self.index
            .read()
            .await
            .values()
            .any(|r| matches!(r,Record::Rpc{method:m,..} if m==method))
    }
}

fn checksum(r: &mut impl Read) -> Result<(u64, String)> {
    let mut hash = Blake2s256::new();
    let mut buf = [0; 65536];
    let mut len = 0;
    loop {
        let n = r.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hash.update(&buf[..n]);
        len += n as u64;
    }
    Ok((len, hex::encode(hash.finalize())))
}
