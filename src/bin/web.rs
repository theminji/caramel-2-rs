use anyhow::{Result, ensure};
use caramel_2::{CaramelEngine, Options};
use clap::Parser;
use percent_encoding::percent_decode_str;
use serde::Deserialize;
use serde_json::json;
use std::{
    fs,
    path::{Path, PathBuf},
};
use tiny_http::{Header, Method, Request, Response, Server};

#[derive(Parser)]
struct Args {
    #[arg(long, default_value_t = 7860)]
    port: u16,
}
#[derive(Deserialize)]
struct Prompt {
    text: String,
    #[serde(flatten)]
    options: Options,
}
fn wav(name: &str) -> Option<PathBuf> {
    let name = percent_decode_str(name).decode_utf8().ok()?;
    let path = Path::new("generations").join(name.as_ref());
    (path.file_name()?.to_str()? == name
        && name.ends_with(".wav")
        && path.symlink_metadata().ok()?.is_file())
    .then_some(path)
}
fn list() -> Result<serde_json::Value> {
    let mut entries = Vec::new();
    for entry in fs::read_dir("generations")? {
        let entry = entry?;
        if !entry.file_type()?.is_file() {
            continue;
        }
        let path = entry.path();
        if path.extension().is_none_or(|s| s != "wav") {
            continue;
        }
        if let Ok(reader) = hound::WavReader::open(&path) {
            let duration = reader.duration() as f64 / reader.spec().sample_rate as f64;
            entries.push((
                entry.metadata()?.modified()?,
                json!({"name":entry.file_name().to_string_lossy(),"duration":duration}),
            ));
        }
    }
    entries.sort_by_key(|x| std::cmp::Reverse(x.0));
    Ok(json!({"items":entries.into_iter().map(|x|x.1).collect::<Vec<_>>()}))
}
fn local(req: &Request, port: u16) -> bool {
    let header = |name: &'static str| {
        req.headers()
            .iter()
            .find(|h| h.field.equiv(name))
            .map(|h| h.value.as_str())
    };
    let host = header("Host").unwrap_or("");
    (host == format!("127.0.0.1:{port}") || host == format!("localhost:{port}"))
        && header("Origin").is_none_or(|s| s == format!("http://{host}"))
        && (req.method() != &Method::Post
            || header("Content-Type").is_some_and(|s| {
                s.split(';')
                    .next()
                    .unwrap()
                    .trim()
                    .eq_ignore_ascii_case("application/json")
            }))
}
type Reply = (u16, &'static str, Vec<u8>);
fn route(req: &mut Request, engine: &CaramelEngine) -> Result<Reply> {
    let data = match (req.method(), req.url()) {
        (&Method::Get, "/") => {
            return Ok((
                200,
                "text/html; charset=utf-8",
                include_bytes!("../index.html").to_vec(),
            ));
        }
        (&Method::Get, "/api/list") => list()?,
        (&Method::Get, url) if let Some(path) = url.strip_prefix("/generations/").and_then(wav) => {
            return Ok((200, "audio/wav", fs::read(path)?));
        }
        (&Method::Post, "/api/generate") => {
            ensure!(
                matches!(req.body_length(), Some(1..=1_000_000)),
                "empty or oversized request"
            );
            let p: Prompt = serde_json::from_reader(req.as_reader())?;
            let r = engine.generate(p.text.trim(), &p.options, None)?;
            json!({"name":r.path.file_name().unwrap().to_string_lossy(),"duration":r.duration,"elapsed":r.elapsed})
        }
        _ => {
            return Ok((
                404,
                "application/json",
                br#"{"error":"Not found"}"#.to_vec(),
            ));
        }
    };
    Ok((200, "application/json", serde_json::to_vec(&data)?))
}
fn main() -> Result<()> {
    let port = Args::parse().port;
    let server = Server::http(("127.0.0.1", port)).map_err(anyhow::Error::from_boxed)?;
    fs::create_dir_all("generations")?;
    let engine = CaramelEngine::new()?;
    println!("Open http://127.0.0.1:{port}");
    for mut req in server.incoming_requests() {
        let (code, mime, data) = if local(&req, port) {
            route(&mut req, &engine).unwrap_or_else(|e| {
                (
                    400,
                    "application/json",
                    json!({"error":e.to_string()}).to_string().into_bytes(),
                )
            })
        } else {
            (
                403,
                "application/json",
                br#"{"error":"Use the local page."}"#.to_vec(),
            )
        };
        let mut reply = Response::from_data(data).with_status_code(code);
        for (key, value) in [
            ("Content-Type", mime),
            ("Cache-Control", "no-store"),
            ("X-Frame-Options", "DENY"),
            ("X-Content-Type-Options", "nosniff"),
        ] {
            reply.add_header(Header::from_bytes(key, value).unwrap());
        }
        if let Err(err) = req.respond(reply) {
            eprintln!("{err}")
        }
    }
    Ok(())
}

#[test]
fn partial_prompt_uses_defaults() {
    let p: Prompt = serde_json::from_str(r#"{"text":"Hi","best_of":1}"#).unwrap();
    assert_eq!(p.options.steps, 16);
    assert_eq!(p.options.best_of, 1);
}

#[test]
fn restrict_generation_to_local_json() {
    let request = |host: &str, origin: &str, mime: &str| {
        tiny_http::TestRequest::new()
            .with_method(Method::Post)
            .with_header(Header::from_bytes("Host", host).unwrap())
            .with_header(Header::from_bytes("Origin", origin).unwrap())
            .with_header(Header::from_bytes("Content-Type", mime).unwrap())
            .into()
    };
    let host = "127.0.0.1:7860";
    let origin = "http://127.0.0.1:7860";
    let json = "application/json";
    assert!(local(&request(host, origin, json), 7860));
    assert!(!local(&request(host, "https://example.org", json), 7860));
    assert!(!local(&request(host, origin, "text/plain"), 7860));
    assert!(!local(
        &request("example.org", "http://example.org", json),
        7860
    ));
}
