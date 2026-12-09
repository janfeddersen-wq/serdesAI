#![cfg(feature = "openai")]

use std::{sync::mpsc, time::Duration};

use serdes_ai_core::{ModelRequest, ModelSettings};
use serdes_ai_models::{Model, ModelRequestParameters, openai::OpenAIChatModel};
use tokio::{
    io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader},
    net::{TcpListener, TcpStream},
    runtime::Builder,
    time::timeout,
};

async fn exchange(peer: &mut BufReader<TcpStream>, connection: &str) {
    let mut content_length = None;
    loop {
        let mut line = String::new();
        assert_ne!(peer.read_line(&mut line).await.unwrap(), 0);
        if line == "\r\n" {
            break;
        }
        if let Some((name, size)) = line.split_once(':') {
            if name.eq_ignore_ascii_case("content-length") {
                content_length = Some(size.trim().parse::<usize>().unwrap());
            }
        }
    }
    peer.read_exact(&mut vec![0; content_length.unwrap()])
        .await
        .unwrap();
    let body = r#"{"id":"chat-test","object":"chat.completion","created":1,"model":"local","choices":[{"index":0,"message":{"role":"assistant","content":"ok"},"finish_reason":"stop"}]}"#;
    peer.write_all(
        format!(
            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: {connection}\r\nKeep-Alive: timeout=2\r\n\r\n{body}",
            body.len()
        )
        .as_bytes(),
    )
    .await
    .unwrap();
}

fn two_requests(wait_for_close: bool) -> usize {
    let server = Builder::new_multi_thread()
        .worker_threads(1)
        .enable_all()
        .build()
        .unwrap();
    let listener = server.block_on(TcpListener::bind("127.0.0.1:0")).unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    let (closed, wait) = mpsc::sync_channel(1);
    let served = server.spawn(async move {
        let mut peer = BufReader::new(listener.accept().await.unwrap().0);
        exchange(&mut peer, "keep-alive").await;
        match timeout(Duration::from_secs(2), peer.fill_buf()).await {
            Ok(Ok(bytes)) if !bytes.is_empty() => {
                exchange(&mut peer, "close").await;
                return 1;
            }
            Ok(result) => assert!(result.unwrap().is_empty()),
            Err(_) => (),
        }
        // Send FIN without resetting the socket if a stale request writes to it.
        peer.shutdown().await.unwrap();
        closed.send(()).unwrap();
        exchange(
            &mut BufReader::new(listener.accept().await.unwrap().0),
            "close",
        )
        .await;
        2
    });

    let client = Builder::new_current_thread().enable_all().build().unwrap();
    let model = OpenAIChatModel::new("local", "test").with_base_url(url);
    let requests = [ModelRequest::new()];
    let settings = ModelSettings::new();
    let params = ModelRequestParameters::new();
    let request = || {
        client.block_on(async {
            timeout(
                Duration::from_secs(5),
                model.request(&requests, &settings, &params),
            )
            .await
            .unwrap()
        })
    };
    request().expect("first model request");
    if wait_for_close {
        // The client's runtime only runs during model requests, like a sync caller.
        wait.recv_timeout(Duration::from_secs(5)).unwrap();
    }
    request().expect("second model request");
    server.block_on(served).unwrap()
}

#[test]
fn model_reconnects_after_server_idle_close() {
    assert_eq!(two_requests(true), 2);
}

#[test]
fn model_reuses_connection_without_an_idle_gap() {
    assert_eq!(two_requests(false), 1);
}
