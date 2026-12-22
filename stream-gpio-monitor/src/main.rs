mod web;

use serde::{Deserialize, Serialize};
use std::{
    collections::VecDeque,
    error::Error,
    io::{self, ErrorKind, Read, Write},
    net::{SocketAddr, TcpListener, TcpStream, ToSocketAddrs},
    process::{Child, Command, Stdio},
    sync::{Arc, Mutex},
    thread,
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};
use tungstenite::{Message, client};

const TIMEOUT: Duration = Duration::from_secs(3);

#[derive(Deserialize, Serialize)]
struct AuxRates {
    readout_hz: f64,
    fail_hz: f64,
}

#[derive(Deserialize)]
struct Sample {
    unix_ms: u64,
    levels: Option<u32>,
    motor_rates: Option<[f64; 6]>,
    hx711_failed_readouts: Option<[u64; 6]>,
    hx711_failed_polls: Option<u64>,
    hx711_readout_hz: Option<[f64; 6]>,
    hx711_fail_hz: Option<[f64; 6]>,
    aux_rates: Option<AuxRates>,
    aux_loadcell: Option<Hx711Reading>,
    hx711_global_fail_hz: Option<f64>,
    #[serde(default)]
    hx711: [Option<Hx711Reading>; 6],
}

#[derive(Deserialize, Serialize)]
struct Hx711Reading {
    raw: Option<f64>,
    kg: f64,
}

#[derive(Clone, Copy)]
struct Channel {
    alpha: u8,
    average: Option<f64>,
}

impl Channel {
    fn update(&mut self, high: bool) {
        let value = f64::from(u8::from(high));
        let alpha = f64::from(self.alpha) / 100.0;
        self.average = Some(
            self.average
                .map_or(value, |old| old + alpha * (value - old)),
        );
    }
}

#[derive(Clone, Serialize)]
struct Point {
    id: u64,
    t: u64,
    levels: Option<u32>,
    ema: [Option<u8>; 28],
    kg: [Option<f64>; 7],
    kg_ema: [Option<f64>; 7],
}

struct State {
    target: Target,
    source: Option<TargetKind>,
    generation: u64,
    source_revision: u64,
    channels: [Channel; 28],
    sample: Option<Sample>,
    rtt: Option<Duration>,
    status: String,
    history: VecDeque<Point>,
    next_id: u64,
}

impl Default for State {
    fn default() -> Self {
        Self {
            target: Target::default(),
            source: None,
            generation: 0,
            source_revision: 0,
            channels: [Channel {
                alpha: 20,
                average: None,
            }; 28],
            sample: None,
            rtt: None,
            status: "Connecting".into(),
            history: VecDeque::new(),
            next_id: 1,
        }
    }
}

impl State {
    fn update(&mut self, sample: Sample) -> bool {
        if self
            .sample
            .as_ref()
            .is_some_and(|old| old.unix_ms == sample.unix_ms)
        {
            return false;
        }
        if let Some(levels) = sample.levels {
            for (pin, channel) in self.channels.iter_mut().enumerate() {
                channel.update(levels & (1 << pin) != 0);
            }
        }
        let t = sample.unix_ms;
        if self.history.back().is_some_and(|last| t < last.t) {
            self.history.clear();
        }
        while self.history.len() >= 400
            || self
                .history
                .front()
                .is_some_and(|first| t - first.t > 10_000)
        {
            self.history.pop_front();
        }
        let kg = std::array::from_fn(|index| {
            sample
                .hx711
                .get(index)
                .unwrap_or(&sample.aux_loadcell)
                .as_ref()
                .map(|reading| reading.kg)
        });
        let previous = self.history.back().filter(|point| t - point.t <= 250);
        let kg_ema = std::array::from_fn(|motor| {
            kg[motor].map(|value| {
                previous
                    .and_then(|point| point.kg_ema[motor])
                    .map_or(value, |old| old + 0.20 * (value - old))
            })
        });
        self.history.push_back(Point {
            id: self.next_id,
            t,
            levels: sample.levels,
            kg,
            kg_ema,
            ema: self
                .channels
                .map(|channel| channel.average.map(|value| (value * 100.0).round() as u8)),
        });
        self.next_id += 1;
        self.sample = Some(sample);
        self.status = "Live".into();
        true
    }

    fn disconnected(&mut self, error: &dyn Error) {
        self.status = format!("Reconnecting ({error})");
        self.sample = None;
        self.rtt = None;
        for channel in &mut self.channels {
            channel.average = None;
        }
    }

    fn set_target(&mut self, target: Target) {
        if self.target == target {
            return;
        }
        self.target = target;
        self.source = None;
        self.generation += 1;
        self.sample = None;
        self.rtt = None;
        self.status = "Connecting".into();
        self.history.clear();
        for channel in &mut self.channels {
            channel.average = None;
        }
    }

    fn set_source(&mut self, source: TargetKind) {
        if self.source.is_some_and(|previous| previous != source) {
            self.history.clear();
            self.sample = None;
            self.rtt = None;
            self.source_revision += 1;
            for channel in &mut self.channels {
                channel.average = None;
            }
        }
        self.source = Some(source);
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TargetKind {
    Auto,
    Ssh,
    WebSocket,
    Twin,
}

impl TargetKind {
    fn parse(value: &str) -> Option<Self> {
        match value {
            "auto" => Some(Self::Auto),
            "ssh" => Some(Self::Ssh),
            "twin" => Some(Self::Twin),
            _ => None,
        }
    }

    fn name(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Ssh => "ssh",
            Self::WebSocket => "websocket",
            Self::Twin => "twin",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct Target {
    kind: TargetKind,
    host: String,
    port: u16,
}

impl Default for Target {
    fn default() -> Self {
        Self {
            kind: TargetKind::Ssh,
            host: "spirob".into(),
            port: 5050,
        }
    }
}

impl Target {
    fn new(kind: TargetKind, host: &str, port: u16) -> Option<Self> {
        let host = host
            .strip_prefix('[')
            .and_then(|h| h.strip_suffix(']'))
            .unwrap_or(host);
        if port == 0
            || host.is_empty()
            || host.starts_with('-')
            || host.len() > 255
            || !host
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b".-_:@".contains(&b))
            || (matches!(kind, TargetKind::WebSocket | TargetKind::Twin) && host.contains('@'))
        {
            return None;
        }
        Some(Self {
            kind,
            host: host.into(),
            port,
        })
    }

    fn label(&self) -> String {
        let host = if self.host.contains(':') {
            format!("[{}]", self.host)
        } else {
            self.host.clone()
        };
        format!("{}:{}", host, self.port)
    }
}

fn changed(shared: &Mutex<State>, generation: u64) -> bool {
    shared.lock().unwrap().generation != generation
}

fn connect(host: &str, port: u16) -> io::Result<TcpStream> {
    let mut last_error = None;
    for address in (host, port).to_socket_addrs()? {
        match TcpStream::connect_timeout(&address, TIMEOUT) {
            Ok(tcp) => return Ok(tcp),
            Err(error) => last_error = Some(error),
        }
    }
    Err(last_error.unwrap_or_else(|| io::Error::new(ErrorKind::NotFound, "host has no addresses")))
}

fn receive(
    tcp: TcpStream,
    address: &str,
    shared: &Mutex<State>,
    generation: u64,
    source: TargetKind,
) -> Result<(), Box<dyn Error>> {
    tcp.set_read_timeout(Some(TIMEOUT))?;
    tcp.set_write_timeout(Some(TIMEOUT))?;
    let (mut socket, _) = client(format!("ws://{address}/"), tcp)?;
    {
        let mut state = shared.lock().unwrap();
        if state.generation != generation {
            return Ok(());
        }
        state.set_source(source);
    }
    socket
        .get_ref()
        .set_read_timeout(Some(Duration::from_millis(200)))?;

    let mut last_sample = Instant::now();
    let mut next_ping = Instant::now();
    let mut pending_ping = None;
    let mut nonce = 0_u64;
    loop {
        if changed(shared, generation) {
            return Ok(());
        }
        let now = Instant::now();
        if now.duration_since(last_sample) >= TIMEOUT {
            return Err(io::Error::new(ErrorKind::TimedOut, "no fresh GPIO samples").into());
        }
        if now >= next_ping {
            nonce = nonce.wrapping_add(1);
            socket.send(Message::Ping(nonce.to_be_bytes().to_vec().into()))?;
            if pending_ping.replace((nonce.to_be_bytes(), now)).is_some() {
                let mut state = shared.lock().unwrap();
                if state.generation == generation {
                    state.rtt = None;
                }
            }
            next_ping = now + Duration::from_secs(1);
        }

        match socket.read() {
            Ok(Message::Text(text)) => {
                let sample: Sample = serde_json::from_str(text.as_str())?;
                if sample.levels.is_none() {
                    return Err("GPIO stream omitted pin levels".into());
                }
                let mut state = shared.lock().unwrap();
                if state.generation == generation && state.update(sample) {
                    last_sample = Instant::now();
                }
            }
            Ok(Message::Pong(payload)) => {
                if let Some((expected, sent)) = pending_ping
                    && payload.as_ref() == expected
                {
                    let mut state = shared.lock().unwrap();
                    if state.generation == generation {
                        state.rtt = Some(sent.elapsed());
                    }
                    pending_ping = None;
                }
            }
            Ok(Message::Close(_)) => return Err("stream closed".into()),
            Ok(_) => (),
            Err(tungstenite::Error::Io(error))
                if matches!(error.kind(), ErrorKind::WouldBlock | ErrorKind::TimedOut) => {}
            Err(error) => return Err(error.into()),
        }
    }
}

#[derive(Deserialize)]
struct TwinStatus {
    measured_load_kgf: [Option<f64>; 6],
    rate_steps_s: [f64; 6],
    sensor_age_s: Option<f64>,
    realtime_factor: Option<f64>,
    fault: Option<String>,
}

fn twin_snapshot(target: &Target) -> Result<TwinStatus, Box<dyn Error>> {
    let mut tcp = connect(&target.host, target.port)?;
    tcp.set_read_timeout(Some(TIMEOUT))?;
    tcp.set_write_timeout(Some(TIMEOUT))?;
    write!(
        tcp,
        "GET /api/status HTTP/1.0\r\nHost: {}\r\nConnection: close\r\n\r\n",
        target.label()
    )?;
    let mut bytes = Vec::new();
    tcp.take(1_048_577).read_to_end(&mut bytes)?;
    if bytes.len() > 1_048_576 {
        return Err("digital twin response too large".into());
    }
    let body = bytes
        .windows(4)
        .position(|window| window == b"\r\n\r\n")
        .ok_or("invalid digital twin HTTP response")?;
    let headers = std::str::from_utf8(&bytes[..body])?;
    if !headers
        .lines()
        .next()
        .is_some_and(|line| line.starts_with("HTTP/1.0 200 ") || line.starts_with("HTTP/1.1 200 "))
    {
        return Err("digital twin status endpoint returned an error".into());
    }
    Ok(serde_json::from_slice(&bytes[body + 4..])?)
}

fn receive_twin(
    target: &Target,
    shared: &Mutex<State>,
    generation: u64,
    mut initial: Option<TwinStatus>,
) -> Result<(), Box<dyn Error>> {
    loop {
        if changed(shared, generation) {
            return Ok(());
        }
        let twin = match initial.take() {
            Some(twin) => twin,
            None => twin_snapshot(target)?,
        };
        let fresh = twin
            .sensor_age_s
            .is_some_and(|age| (0.0..=1.0).contains(&age));
        let sample = Sample {
            unix_ms: SystemTime::now().duration_since(UNIX_EPOCH)?.as_millis() as u64,
            levels: None,
            motor_rates: Some(twin.rate_steps_s),
            hx711_failed_readouts: None,
            hx711_failed_polls: None,
            hx711_readout_hz: None,
            hx711_fail_hz: None,
            aux_rates: None,
            aux_loadcell: None,
            hx711_global_fail_hz: None,
            hx711: twin.measured_load_kgf.map(|kg| {
                kg.filter(|_| fresh)
                    .map(|kg| Hx711Reading { raw: None, kg })
            }),
        };
        let mut state = shared.lock().unwrap();
        if state.generation != generation {
            return Ok(());
        }
        state.set_source(TargetKind::Twin);
        state.update(sample);
        state.status = if let Some(fault) = twin.fault {
            format!("Twin fault: {fault}")
        } else if !fresh {
            "Twin connected · waiting for fresh sensor data".into()
        } else if let Some(speed) = twin.realtime_factor {
            format!("Live · {speed:.2}× real time")
        } else {
            "Live".into()
        };
        drop(state);
        thread::sleep(Duration::from_millis(100));
    }
}

struct Tunnel {
    child: Child,
    host: String,
    forward: String,
}

impl Tunnel {
    fn connect(host: &str, port: u16) -> Result<(SocketAddr, Self), Box<dyn Error>> {
        let listener = TcpListener::bind(("127.0.0.1", 0))?;
        let address = listener.local_addr()?;
        drop(listener);

        let forward = format!("{address}:127.0.0.1:{port}");
        let child = Command::new("ssh")
            .args([
                "-T",
                "-o",
                "BatchMode=yes",
                "-o",
                "ExitOnForwardFailure=yes",
                "-L",
                &forward,
                "--",
                host,
                "cat",
            ])
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::piped())
            .spawn()?;
        let mut tunnel = Self {
            child,
            host: host.into(),
            forward,
        };
        // The open stdin keeps the SSH session alive even on a multiplexed connection.
        let deadline = Instant::now() + TIMEOUT;
        loop {
            if tunnel.child.try_wait()?.is_some() {
                let mut error = String::new();
                tunnel
                    .child
                    .stderr
                    .take()
                    .unwrap()
                    .read_to_string(&mut error)?;
                return Err(format!("SSH tunnel to {host} exited: {}", error.trim()).into());
            }
            if TcpStream::connect(address).is_ok() {
                return Ok((address, tunnel));
            }
            if Instant::now() >= deadline {
                return Err(format!("Timed out opening SSH tunnel to {host}").into());
            }
            thread::sleep(Duration::from_millis(50));
        }
    }
}

impl Drop for Tunnel {
    fn drop(&mut self) {
        // A multiplexed forward belongs to the SSH master and needs explicit cancellation.
        let _ = Command::new("ssh")
            .args(["-O", "cancel", "-L", &self.forward, "--", &self.host])
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status();
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

fn receive_ssh(
    target: &Target,
    shared: &Mutex<State>,
    generation: u64,
) -> Result<(), Box<dyn Error>> {
    let (address, _tunnel) = Tunnel::connect(&target.host, target.port)?;
    let forwarded = Target {
        kind: TargetKind::Twin,
        host: address.ip().to_string(),
        port: address.port(),
    };
    if let Ok(snapshot) = twin_snapshot(&forwarded) {
        return receive_twin(&forwarded, shared, generation, Some(snapshot));
    }
    let tcp = TcpStream::connect_timeout(&address, TIMEOUT)?;
    receive(
        tcp,
        &address.to_string(),
        shared,
        generation,
        TargetKind::Ssh,
    )
}

fn receive_auto(
    target: &Target,
    shared: &Mutex<State>,
    generation: u64,
) -> Result<(), Box<dyn Error>> {
    if target.host.contains('@') {
        return receive_ssh(target, shared, generation);
    }
    match twin_snapshot(target) {
        Ok(twin) => receive_twin(target, shared, generation, Some(twin)),
        Err(twin_error) => {
            if changed(shared, generation) {
                return Ok(());
            }
            receive_ssh(target, shared, generation)
                .map_err(|ssh_error| format!("Twin: {twin_error}; SSH: {ssh_error}").into())
        }
    }
}

#[tokio::main(flavor = "current_thread")]
async fn main() -> Result<(), Box<dyn Error>> {
    let mut args = std::env::args().skip(1);
    let argument = args.next();
    if argument.as_deref() == Some("--help") {
        println!("Usage: stream-gpio-monitor [SSH_HOST:PORT | IP:PORT]");
        return Ok(());
    }
    if args.next().is_some() {
        return Err("Usage: stream-gpio-monitor [SSH_HOST:PORT | IP:PORT]".into());
    }
    let target = if let Some(target) = argument {
        if let Ok(address) = target.parse::<SocketAddr>() {
            Target::new(
                TargetKind::WebSocket,
                &address.ip().to_string(),
                address.port(),
            )
            .ok_or("Invalid IP:PORT")?
        } else {
            let (host, port) = target.rsplit_once(':').ok_or("Expected SSH_HOST:PORT")?;
            Target::new(TargetKind::Ssh, host, port.parse::<u16>()?)
                .ok_or("Expected an SSH host and a nonzero port")?
        }
    } else {
        Target::default()
    };
    let shared = Arc::new(Mutex::new(State {
        target,
        ..State::default()
    }));
    let worker = Arc::clone(&shared);
    thread::spawn(move || {
        loop {
            let (target, generation) = {
                let state = worker.lock().unwrap();
                (state.target.clone(), state.generation)
            };
            let result = match target.kind {
                TargetKind::Auto => receive_auto(&target, &worker, generation),
                TargetKind::Ssh => receive_ssh(&target, &worker, generation),
                TargetKind::WebSocket => connect(&target.host, target.port)
                    .map_err(|error| Box::new(error) as Box<dyn Error>)
                    .and_then(|tcp| {
                        receive(
                            tcp,
                            &target.label(),
                            &worker,
                            generation,
                            TargetKind::WebSocket,
                        )
                    }),
                TargetKind::Twin => receive_twin(&target, &worker, generation, None),
            };
            if let Err(error) = result {
                let mut state = worker.lock().unwrap();
                if state.generation == generation {
                    state.disconnected(error.as_ref());
                }
            }
            for _ in 0..10 {
                if changed(&worker, generation) {
                    break;
                }
                thread::sleep(Duration::from_millis(100));
            }
        }
    });

    web::serve(shared).await?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn smooths_hx711_load_and_resets_after_missing_reading() {
        let mut state = State::default();
        for (unix_ms, kg) in [
            (1, Some(-1.0)),
            (51, Some(4.0)),
            (101, None),
            (151, Some(2.0)),
        ] {
            let mut hx711 = std::array::from_fn(|_| None);
            hx711[0] = kg.map(|kg| Hx711Reading { raw: Some(0.0), kg });
            state.update(Sample {
                unix_ms,
                levels: Some(0),
                motor_rates: None,
                hx711_failed_readouts: None,
                hx711_failed_polls: None,
                hx711_readout_hz: None,
                hx711_fail_hz: None,
                aux_rates: None,
                aux_loadcell: kg.map(|kg| Hx711Reading {
                    raw: None,
                    kg: kg + 2.0,
                }),
                hx711_global_fail_hz: None,
                hx711,
            });
        }
        assert_eq!(state.history[1].kg_ema[6], Some(2.0));
        assert_eq!(state.history[2].kg_ema[6], None);
        assert_eq!(state.history[3].kg_ema[6], Some(4.0));
        assert_eq!(state.history[1].kg[0], Some(4.0));
        assert_eq!(state.history[1].kg_ema[0], Some(0.0));
        assert_eq!(state.history[1].kg_ema[1], None);
        assert_eq!(state.history[2].kg_ema[0], None);
        assert_eq!(state.history[3].kg_ema[0], Some(2.0));
    }

    #[test]
    fn accepts_hx711_readings_and_older_gpio_frames() {
        let old: Sample = serde_json::from_str(r#"{"unix_ms":1,"levels":0}"#).unwrap();
        assert!(old.motor_rates.is_none());
        assert!(old.hx711_failed_readouts.is_none());
        assert!(old.hx711_failed_polls.is_none());
        assert!(old.hx711.iter().all(Option::is_none));
        let sample: Sample = serde_json::from_str(
            r#"{"unix_ms":2,"aux_loadcell":{"raw":33000,"kg":1},"levels":0,"hx711_failed_readouts":[2,1,0,0,0,0],"hx711_failed_polls":2,"hx711_readout_hz":[79.5,0,0,0,0,0],"hx711_fail_hz":[0.001,0,0,0,0,0],"hx711_global_fail_hz":0.001,"motor_rates":[-42,0,5,0,0,0],"hx711":[null,{"raw":-285116.4,"kg":0.125},null,null,null,null]}"#,
        )
        .unwrap();
        assert_eq!(sample.motor_rates.unwrap()[0], -42.0);
        assert_eq!(sample.hx711_failed_readouts.unwrap(), [2, 1, 0, 0, 0, 0]);
        assert_eq!(sample.hx711_failed_polls, Some(2));
        assert_eq!(sample.hx711_failed_readouts, Some([2, 1, 0, 0, 0, 0]));
        assert_eq!(sample.hx711_failed_polls, Some(2));
        assert_eq!(sample.hx711_readout_hz.unwrap()[0], 79.5);
        assert_eq!(sample.hx711_fail_hz.unwrap()[0], 0.001);
        assert_eq!(sample.aux_loadcell.unwrap().kg, 1.0);
        assert_eq!(sample.hx711_global_fail_hz, Some(0.001));
        let reading = sample.hx711[1].as_ref().unwrap();
        assert_eq!(reading.raw, Some(-285116.4));
        assert_eq!(reading.kg, 0.125);
    }

    #[test]
    fn smooths_each_pin_once_per_sample() {
        let mut state = State::default();
        state.channels[2].alpha = 50;
        assert!(state.update(Sample {
            unix_ms: 1,
            levels: Some(0),
            motor_rates: None,
            hx711_failed_readouts: None,
            hx711_failed_polls: None,
            hx711_readout_hz: None,
            hx711_fail_hz: None,
            aux_rates: None,
            aux_loadcell: None,
            hx711_global_fail_hz: None,
            hx711: Default::default(),
        }));
        assert!(state.update(Sample {
            unix_ms: 2,
            levels: Some((1 << 2) | (1 << 3)),
            motor_rates: None,
            hx711_failed_readouts: None,
            hx711_failed_polls: None,
            hx711_readout_hz: None,
            hx711_fail_hz: None,
            aux_rates: None,
            aux_loadcell: None,
            hx711_global_fail_hz: None,
            hx711: Default::default(),
        }));
        assert!(!state.update(Sample {
            unix_ms: 2,
            levels: Some(0),
            motor_rates: None,
            hx711_failed_readouts: None,
            hx711_failed_polls: None,
            hx711_readout_hz: None,
            hx711_fail_hz: None,
            aux_rates: None,
            aux_loadcell: None,
            hx711_global_fail_hz: None,
            hx711: Default::default(),
        }));
        assert_eq!(state.channels[2].average, Some(0.5));
        assert_eq!(state.channels[3].average, Some(0.2));
        assert_eq!(state.channels[4].average, Some(0.0));
        assert_eq!(state.history.len(), 2);
        assert_eq!(state.history[1].ema[2], Some(50));
        state.update(Sample {
            unix_ms: 10_003,
            levels: Some(0),
            motor_rates: None,
            hx711_failed_readouts: None,
            hx711_failed_polls: None,
            hx711_readout_hz: None,
            hx711_fail_hz: None,
            aux_rates: None,
            aux_loadcell: None,
            hx711_global_fail_hz: None,
            hx711: Default::default(),
        });
        assert_eq!(state.history.len(), 1);
        assert_eq!(state.history[0].id, 3);
    }

    #[test]
    fn switching_target_clears_history_and_rejects_invalid_addresses() {
        let mut state = State::default();
        state.channels[2].average = Some(0.5);
        let target = Target::new(TargetKind::Twin, "127.0.0.1", 8020).unwrap();
        state.set_target(target.clone());
        assert_eq!(state.generation, 1);
        assert_eq!(state.target, target);
        assert_eq!(state.channels[2].average, None);
        state.set_target(target);
        assert_eq!(state.generation, 1);
        assert!(Target::new(TargetKind::Twin, "host/path", 8020).is_none());
        assert!(Target::new(TargetKind::Ssh, "-option", 5050).is_none());
        assert!(Target::new(TargetKind::Twin, "127.0.0.1", 0).is_none());
        assert_eq!(TargetKind::parse("websocket"), None);
        assert_eq!(TargetKind::parse("auto"), Some(TargetKind::Auto));
        assert!(Target::new(TargetKind::Auto, "user@spirob", 5050).is_some());
        state.set_source(TargetKind::Twin);
        state.channels[2].average = Some(0.5);
        state.set_source(TargetKind::Ssh);
        assert_eq!(state.source_revision, 1);
        assert_eq!(state.channels[2].average, None);
    }
}
