use crate::{State, Target, TargetKind};
use http_body_util::Full;
use hyper::{
    Method, Request, Response, StatusCode,
    body::{Bytes, Incoming},
    server::conn::http1,
    service::service_fn,
};
use hyper_util::rt::{TokioIo, TokioTimer};
use serde_json::json;
use std::{
    collections::HashMap,
    convert::Infallible,
    io,
    path::Path,
    process::{Command, Stdio},
    sync::{Arc, Mutex},
    time::Duration,
};

const DEFAULT_PORT: u16 = 8080;
const DASHBOARD_PAGE: &str = r#"<!doctype html>
<html lang="en">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Spirob GPIO monitor</title>
<link rel="stylesheet" href="/dashboard.css">
<div id="main"></div>
<script type="module">
  import("/dashboard-assets/dashboard.js").then(({ default: init }) => init()).catch(() => {
    document.getElementById("main").textContent = "Could not load the dashboard.";
  });
</script>
</html>"#;

type DashboardAssets = HashMap<String, (&'static str, Bytes)>;

fn load_dashboard_assets(
    dist: &Path,
    directory: &Path,
    assets: &mut DashboardAssets,
) -> io::Result<()> {
    for entry in std::fs::read_dir(directory)? {
        let entry = entry?;
        let file_type = entry.file_type()?;
        let path = entry.path();
        if file_type.is_dir() {
            load_dashboard_assets(dist, &path, assets)?;
        } else if file_type.is_file() {
            let content_type = match path.extension().and_then(|extension| extension.to_str()) {
                Some("js") => "text/javascript; charset=utf-8",
                Some("wasm") => "application/wasm",
                _ => continue,
            };
            let name = path.strip_prefix(dist).unwrap().to_string_lossy();
            assets.insert(
                format!("/dashboard-assets/{name}"),
                (content_type, std::fs::read(&path)?.into()),
            );
        }
    }
    Ok(())
}

fn response(
    status: StatusCode,
    content_type: &str,
    body: impl Into<Bytes>,
) -> Response<Full<Bytes>> {
    Response::builder()
        .status(status)
        .header("content-type", content_type)
        .header("cache-control", "no-store")
        .header("x-content-type-options", "nosniff")
        .body(Full::new(body.into()))
        .unwrap()
}

async fn bind_dashboard(port: u16) -> io::Result<tokio::net::TcpListener> {
    // On macOS a wildcard listener can coexist with a loopback-only listener
    // on the same port, but localhost traffic reaches the latter. Probe the
    // address we advertise before binding the LAN listener.
    drop(std::net::TcpListener::bind(("127.0.0.1", port))?);
    tokio::net::TcpListener::bind(("0.0.0.0", port)).await
}

fn handle(
    request: Request<Incoming>,
    host: &str,
    shared: &Mutex<State>,
    assets: &DashboardAssets,
    twin_port: Option<u16>,
) -> Response<Full<Bytes>> {
    let text = "text/plain; charset=utf-8";
    if request
        .headers()
        .get("host")
        .is_none_or(|header| header != host)
    {
        return response(
            StatusCode::FORBIDDEN,
            text,
            "Use the monitor machine's IP address and dashboard port.",
        );
    }

    match (request.method(), request.uri().path()) {
        (&Method::GET, "/") => response(StatusCode::OK, "text/html; charset=utf-8", DASHBOARD_PAGE),
        (&Method::GET, "/dashboard.css") => response(
            StatusCode::OK,
            "text/css; charset=utf-8",
            include_str!("../dashboard/src/dashboard.css"),
        ),
        (&Method::GET, path) if path.starts_with("/dashboard-assets/") => match assets.get(path) {
            Some((content_type, bytes)) => response(StatusCode::OK, content_type, bytes.clone()),
            None => response(StatusCode::NOT_FOUND, text, "Not found."),
        },
        (&Method::GET, "/api/state") => {
            let after = request
                .uri()
                .query()
                .and_then(|query| query.strip_prefix("after="))
                .and_then(|value| value.parse::<u64>().ok())
                .unwrap_or_default();
            let state = shared.lock().unwrap();
            let newest = state.next_id - 1;
            let reset = after > newest;
            let history: Vec<_> = state
                .history
                .iter()
                .filter(|point| reset || point.id > after)
                .collect();
            let levels = state.sample.as_ref().and_then(|sample| sample.levels);
            let channels: Vec<_> = state
                .channels
                .iter()
                .enumerate()
                .map(|(pin, channel)| {
                    json!({
                        "level": levels.map(|bits| bits & (1 << pin) != 0),
                        "ema": channel.average,
                        "alpha": channel.alpha,
                    })
                })
                .collect();
            let payload = json!({
                "target": state.target.label(),
                "target_kind": state.source.unwrap_or(state.target.kind).name(),
                "target_host": state.target.host,
                "target_port": state.target.port,
                "default_host": Target::default().host,
                "gpio_default_port": Target::default().port,
                "twin_default_port": twin_port,
                "generation": state.generation,
                "source_revision": state.source_revision,
                "status": state.status,
                "live": state.sample.is_some(),
                "rtt_ms": state.rtt.map(|rtt| rtt.as_secs_f64() * 1000.0),
                "channels": channels,
                "hx711_failed_readouts": state.sample.as_ref().and_then(|s| s.hx711_failed_readouts),
                "hx711_failed_polls": state.sample.as_ref().and_then(|s| s.hx711_failed_polls),
                "hx711_readout_hz": state.sample.as_ref().and_then(|sample| sample.hx711_readout_hz),
                "hx711_fail_hz": state.sample.as_ref().and_then(|sample| sample.hx711_fail_hz),
                "hx711_global_fail_hz": state.sample.as_ref().and_then(|sample| sample.hx711_global_fail_hz),
                "motor_rates": state.sample.as_ref().and_then(|sample| sample.motor_rates),
                "aux_rates": state.sample.as_ref().and_then(|s| s.aux_rates.as_ref()),
                "aux_loadcell": state.sample.as_ref().and_then(|s| s.aux_loadcell.as_ref()),
                "hx711": state.sample.as_ref().map(|sample| &sample.hx711),
                "history": history,
                "reset": reset,
            });
            response(StatusCode::OK, "application/json", payload.to_string())
        }
        (&Method::PUT, path) if path.starts_with("/api/target/") => {
            if request
                .headers()
                .get("x-gpio-monitor")
                .is_none_or(|value| value != "1")
            {
                return response(StatusCode::FORBIDDEN, text, "Missing dashboard header.");
            }
            let mut parts = path["/api/target/".len()..].split('/');
            if let (Some(kind), Some(host), Some(port), None) =
                (parts.next(), parts.next(), parts.next(), parts.next())
                && let Some(kind) = TargetKind::parse(kind)
                && let Ok(port) = port.parse::<u16>()
                && let Some(target) = Target::new(kind, host, port)
            {
                shared.lock().unwrap().set_target(target);
                return response(StatusCode::NO_CONTENT, text, "");
            }
            response(
                StatusCode::BAD_REQUEST,
                text,
                "Invalid source, host, or port.",
            )
        }
        (&Method::PUT, path) if path.starts_with("/api/alpha/") => {
            if request
                .headers()
                .get("x-gpio-monitor")
                .is_none_or(|value| value != "1")
            {
                return response(StatusCode::FORBIDDEN, text, "Missing dashboard header.");
            }
            if let Some((pin, alpha)) = path["/api/alpha/".len()..].split_once('/')
                && let (Ok(pin), Ok(alpha)) = (pin.parse::<usize>(), alpha.parse::<u8>())
                && (1..=100).contains(&alpha)
                && let Some(channel) = shared.lock().unwrap().channels.get_mut(pin)
            {
                channel.alpha = alpha;
                return response(StatusCode::NO_CONTENT, text, "");
            }
            response(StatusCode::BAD_REQUEST, text, "Invalid GPIO or alpha.")
        }
        _ => response(StatusCode::NOT_FOUND, text, "Not found."),
    }
}

pub async fn serve(shared: Arc<Mutex<State>>) -> io::Result<()> {
    let configured_port = std::env::var("SPIROB_DASHBOARD_PORT");
    let port = match &configured_port {
        Ok(value) => value.parse::<u16>().ok().filter(|&port| port != 0),
        Err(std::env::VarError::NotPresent) => Some(DEFAULT_PORT),
        Err(_) => None,
    }
    .ok_or_else(|| {
        io::Error::new(
            io::ErrorKind::InvalidInput,
            "SPIROB_DASHBOARD_PORT must be a port number from 1 to 65535",
        )
    })?;
    let mut assets = DashboardAssets::new();
    let dist = Path::new(env!("CARGO_MANIFEST_DIR")).join("dashboard/dist");
    load_dashboard_assets(&dist, &dist, &mut assets).map_err(|error| {
        io::Error::new(
            error.kind(),
            format!("Could not load dashboard assets. Run make dashboard: {error}"),
        )
    })?;
    if !assets.contains_key("/dashboard-assets/dashboard.js")
        || !assets.contains_key("/dashboard-assets/dashboard_bg.wasm")
    {
        return Err(io::Error::new(
            io::ErrorKind::NotFound,
            "Dashboard assets are missing. Run make dashboard.",
        ));
    }
    let assets = Arc::new(assets);
    let listener = match bind_dashboard(port).await {
        Ok(listener) => listener,
        Err(error) if error.kind() == io::ErrorKind::AddrInUse && configured_port.is_err() => {
            let mut available = None;
            for fallback in (DEFAULT_PORT + 1)..=(DEFAULT_PORT + 100) {
                match bind_dashboard(fallback).await {
                    Ok(listener) => {
                        available = Some(listener);
                        break;
                    }
                    Err(error) if error.kind() == io::ErrorKind::AddrInUse => continue,
                    Err(error) => return Err(error),
                }
            }
            available.ok_or(error)?
        }
        Err(error) => return Err(error),
    };
    let port = listener.local_addr()?.port();
    let repo = Path::new(env!("CARGO_MANIFEST_DIR")).join("..");
    let twin_port = [
        "data/digital-twin/.generated/settings.json",
        "digital-twin/settings.local.json",
        "digital-twin/settings.json",
    ]
    .iter()
    .find_map(|path| {
        std::fs::read_to_string(repo.join(path))
            .ok()
            .and_then(|text| serde_json::from_str::<serde_json::Value>(&text).ok())
            .and_then(|settings| settings["runtime"]["ports"]["monitor"].as_u64())
            .and_then(|port| u16::try_from(port).ok())
            .filter(|port| *port != 0)
    });
    let url = format!("http://127.0.0.1:{port}");
    println!("Spirob GPIO dashboard: {url}  (Ctrl+C to stop)");
    let opener = if cfg!(target_os = "macos") {
        "open"
    } else {
        "xdg-open"
    };
    if let Ok(mut child) = Command::new(opener)
        .arg(&url)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
    {
        std::thread::spawn(move || {
            let _ = child.wait();
        });
    }

    let shutdown = tokio::signal::ctrl_c();
    tokio::pin!(shutdown);
    let mut terminate = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())?;
    loop {
        tokio::select! {
            result = &mut shutdown => return result,
            _ = terminate.recv() => return Ok(()),
            incoming = listener.accept() => {
                let (stream, _) = incoming?;
                let shared = Arc::clone(&shared);
                let host = stream.local_addr()?.to_string();
                let assets = Arc::clone(&assets);
                tokio::spawn(async move {
                    let _ = http1::Builder::new()
                        .timer(TokioTimer::new())
                        .header_read_timeout(Duration::from_secs(5))
                        .serve_connection(TokioIo::new(stream), service_fn(move |request| {
                            std::future::ready(Ok::<_, Infallible>(handle(request, &host, &shared, &assets, twin_port)))
                        })).await;
                });
            }
        }
    }
}
