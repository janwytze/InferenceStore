//! A stream recording keeps the interleaving of client and server messages.
//! Responses can therefore precede the client's half-close during replay.
use crate::{
    proto::*,
    service::{Rpc, Service, Upstream, internal, invalid, live_only},
    store::{Key, Record},
};
use prost::Message;
use tokio::{
    fs::File,
    io::{AsyncReadExt, AsyncWriteExt},
    sync::mpsc,
};
use tokio_stream::wrappers::ReceiverStream;
use tonic::{Request, Status, Streaming};
pub type Output = ReceiverStream<Rpc<ModelStreamInferResponse>>;
type Sender = mpsc::Sender<Rpc<ModelStreamInferResponse>>;
enum Event {
    Input { key: Key, id: String },
    Output(Vec<u8>),
    Error(i32, String, Vec<u8>),
}
// Each frame is independently readable, so recording or replaying a long
// stream only holds the current message in memory.
impl Event {
    async fn write(self, file: &mut File) -> Rpc<()> {
        let (tag, data) = match self {
            Self::Input { key, id } => (1, serde_json::to_vec(&(key, id)).map_err(internal)?),
            Self::Output(b) => (2, b),
            Self::Error(code, msg, details) => (
                3,
                serde_json::to_vec(&(code, msg, details)).map_err(internal)?,
            ),
        };
        file.write_u8(tag).await.map_err(internal)?;
        file.write_u32_le(u32::try_from(data.len()).map_err(internal)?)
            .await
            .map_err(internal)?;
        file.write_all(&data).await.map_err(internal)
    }
    async fn read(file: &mut File) -> Rpc<Option<Self>> {
        let mut tag = [0];
        if file.read(&mut tag).await.map_err(internal)? == 0 {
            return Ok(None);
        }
        let len = file.read_u32_le().await.map_err(internal)? as usize;
        if len > crate::LIMIT {
            return Err(Status::data_loss("oversized stream frame"));
        }
        let mut data = vec![0; len];
        file.read_exact(&mut data).await.map_err(internal)?;
        Ok(Some(match tag[0] {
            1 => {
                let (key, id) = serde_json::from_slice(&data).map_err(internal)?;
                Self::Input { key, id }
            }
            2 => Self::Output(data),
            3 => {
                let (code, msg, details) = serde_json::from_slice(&data).map_err(internal)?;
                Self::Error(code, msg, details)
            }
            _ => return Err(Status::data_loss("invalid stream event")),
        }))
    }
}
pub async fn start(s: Service, r: Request<Streaming<ModelInferRequest>>) -> Rpc<Output> {
    if matches!(s.upstream, Upstream::Http(_)) {
        return Err(Status::unimplemented("streaming requires a gRPC upstream"));
    }
    let (headers, _, mut input) = r.into_parts();
    let (tx, rx) = mpsc::channel(8);
    tokio::spawn(async move {
        if let Err(e) = run(&s, &mut input, &tx, headers).await {
            let _ = tx.send(Err(e)).await;
        }
    });
    Ok(ReceiverStream::new(rx))
}
async fn emit(tx: &Sender, v: ModelStreamInferResponse) -> Rpc<()> {
    tx.send(Ok(v))
        .await
        .map_err(|_| Status::cancelled("stream client disconnected"))
}
async fn run(
    s: &Service,
    input: &mut Streaming<ModelInferRequest>,
    tx: &Sender,
    headers: tonic::metadata::MetadataMap,
) -> Rpc<()> {
    while let Some(first) = input.message().await? {
        let key = if live_only(&first) {
            None
        } else {
            Some(Key::new(&first, &s.matching).map_err(invalid)?)
        };
        if let Some(key) = &key
            && let Some(mut data) = s
                .store
                .open_payload(|r| matches!(r,Record::Stream{key:k} if k==key))
                .await
                .map_err(internal)?
        {
            let mut next = Some(first);
            let mut ids = std::collections::HashMap::new();
            while let Some(event) = Event::read(&mut data).await? {
                match event {
                    Event::Input { key, id } => {
                        let req = match next.take() {
                            Some(r) => r,
                            None => input.message().await?.ok_or_else(|| {
                                Status::failed_precondition("recorded stream expects another input")
                            })?,
                        };
                        if live_only(&req) || Key::new(&req, &s.matching).map_err(invalid)? != key {
                            return Err(Status::not_found("stream differs from recording"));
                        }
                        ids.insert(id, req.id);
                    }
                    Event::Output(b) => {
                        let mut msg =
                            ModelStreamInferResponse::decode(b.as_slice()).map_err(internal)?;
                        if let Some(r) = &mut msg.infer_response
                            && let Some(id) = ids.get(&r.id)
                        {
                            r.id.clone_from(id)
                        }
                        emit(tx, msg).await?
                    }
                    Event::Error(c, m, details) => {
                        return Err(Status::with_details(
                            tonic::Code::from_i32(c),
                            m,
                            details.into(),
                        ));
                    }
                }
            }
            continue;
        }
        let Upstream::Grpc(mut client, target) = s.upstream.clone() else {
            if key.is_none() {
                return Err(Status::unimplemented(
                    "stateful inference requires live upstream",
                ));
            }
            emit(
                tx,
                ModelStreamInferResponse {
                    error_message: "no matching stream recording".into(),
                    infer_response: None,
                },
            )
            .await?;
            continue;
        };
        let mut events = if let Some(k) = &key {
            let mut file = File::from_std(tempfile::tempfile().map_err(internal)?);
            Event::Input {
                key: k.clone(),
                id: first.id.clone(),
            }
            .write(&mut file)
            .await?;
            Some(file)
        } else {
            None
        };
        let (send, recv) = mpsc::channel(8);
        send.send(first).await.map_err(internal)?;
        let mut req = Request::new(ReceiverStream::new(recv));
        *req.metadata_mut() = headers.clone();
        let mut opening = Box::pin(client.model_stream_infer(req));
        let mut sender = Some(send);
        let opened = loop {
            tokio::select! {
                response = &mut opening => break response,
                request = next_request(input, &sender), if sender.is_some() => {
                    forward(request?, &mut sender, s, &mut events).await?;
                }
                _ = tx.closed() => return Ok(()),
            }
        };
        let terminal = match opened {
            Ok(response) => {
                let mut upstream = response.into_inner();
                loop {
                    tokio::select! {
                        request = next_request(input, &sender), if sender.is_some() => {
                            forward(request?, &mut sender, s, &mut events).await?;
                        }
                        response = upstream.message() => match response {
                            Ok(Some(frame)) => {
                                if let Some(file)=&mut events {
                                    Event::Output(frame.encode_to_vec()).write(file).await?;
                                }
                                emit(tx, frame).await?;
                            }
                            Ok(None) => break None,
                            Err(status) => break Some(status),
                        },
                        _ = tx.closed() => return Ok(()),
                    }
                }
            }
            Err(status) => {
                if std::error::Error::source(&status).is_some() {
                    return Err(crate::service::grpc_error(status, &target));
                }
                Some(status)
            }
        };
        if let (Some(k), Some(mut file)) = (key, events) {
            if let Some(status) = &terminal {
                Event::Error(
                    status.code() as i32,
                    status.message().into(),
                    status.details().into(),
                )
                .write(&mut file)
                .await?;
            }
            file.flush().await.map_err(internal)?;
            s.capture_metadata(
                ModelMetadataRequest {
                    name: k.name.clone(),
                    version: k.version.clone(),
                },
                "",
            )
            .await;
            s.store
                .put_reader(Record::Stream { key: k }, file.into_std().await)
                .await
                .map_err(internal)?;
        }
        return terminal.map_or(Ok(()), Err);
    }
    Ok(())
}
// Keep polling responses while upstream applies backpressure to its input.
async fn next_request(
    input: &mut Streaming<ModelInferRequest>,
    sender: &Option<mpsc::Sender<ModelInferRequest>>,
) -> Rpc<Option<ModelInferRequest>> {
    let Some(sender) = sender else {
        return Ok(None);
    };
    let Ok(_permit) = sender.reserve().await else {
        return Ok(None);
    };
    input.message().await
}
async fn forward(
    r: Option<ModelInferRequest>,
    sender: &mut Option<mpsc::Sender<ModelInferRequest>>,
    s: &Service,
    events: &mut Option<File>,
) -> Rpc<()> {
    let Some(r) = r else {
        sender.take();
        return Ok(());
    };
    if live_only(&r) {
        *events = None;
    } else if let Some(f) = events {
        Event::Input {
            key: Key::new(&r, &s.matching).map_err(invalid)?,
            id: r.id.clone(),
        }
        .write(f)
        .await?
    }
    if let Some(tx) = sender {
        tx.send(r)
            .await
            .map_err(|_| Status::cancelled("upstream stopped reading"))?
    }
    Ok(())
}
