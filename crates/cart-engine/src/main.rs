use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use anyhow::{Context, Result};
use cart_engine::bitnet::{BitNetEngine, DevicePreference};
use cart_engine::kernels::probe_cuda_driver;
use cart_engine::multiplane::{verify_real_layer_fixture, CudaMultiPlaneEngine};
use cart_engine::qwen2_v2::{load_tbase2, run_qwen2_v2_prompt, Qwen2V2Session};
use cart_engine::tbase::{default_nano_tbase_path, load_tbase};
use clap::{Parser, Subcommand};

#[derive(Parser)]
#[command(
    name = "cart-engine",
    version = "0.2.0",
    about = "From-scratch 100% Pure-Rust zero-multiply LLM engine (TBASE01/TBASE02) & zero-restart .cart hot-swap daemon"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Run a local HTTP/1.1 daemon holding the frozen 1.58-bit base warm with <10ms zero-restart .cart hot-swap
    Serve {
        #[arg(long)]
        model: Option<PathBuf>,
        #[arg(long, default_value = "127.0.0.1:8097")]
        listen: String,
        #[arg(long, default_value_t = 1024)]
        max_seq: usize,
        #[arg(long, env = "CART_DEVICE", default_value = "auto")]
        device: String,
    },
    /// Run a single greedy 1.58-bit prompt generation directly from terminal
    Prompt {
        prompt: String,
        #[arg(long)]
        model: Option<PathBuf>,
        #[arg(long)]
        cart_file: Option<PathBuf>,
        #[arg(long, default_value_t = 32)]
        max_tokens: usize,
        #[arg(long, env = "CART_DEVICE", default_value = "auto")]
        device: String,
    },
    /// Run real-GPU PTX 7.5 micro-benchmarks for Online H_128 + 2-Plane 3:1 + 4-Plane Core kernels
    BenchV2,
    /// Verify standalone CPU AVX2 + GPU PTX 7.5 parity on a real-weight CV2F0001 layer fixture
    VerifyFixture {
        /// Path to CV2F0001 binary fixture exported from real model weights
        fixture: PathBuf,
    },
    /// Run full-model zero-multiply Qwen2V2 (4P Core + 2P 3:1 + Online H_128) inference from .tbase2
    PromptV2 {
        prompt: String,
        #[arg(long)]
        model: PathBuf,
        #[arg(long, default_value_t = 96)]
        max_tokens: usize,
        #[arg(long, default_value_t = 512)]
        max_seq: usize,
        #[arg(long)]
        raw: bool,
        #[arg(long)]
        check_logits: Option<PathBuf>,
    },
    /// Run persistent zero-multiply Qwen2V2 OpenAI-compatible HTTP/1.1 daemon (.tbase2) with hardware GPU VRAM amnesia & .cart hot-swap
    ServeV2 {
        #[arg(long)]
        model: PathBuf,
        #[arg(long, default_value = "127.0.0.1:8097")]
        listen: String,
        #[arg(long, default_value_t = 2048)]
        max_seq: usize,
        #[arg(long, env = "CART_DEVICE", default_value = "auto")]
        device: String,
    },
}

fn write_http_json(stream: &mut TcpStream, status: &str, body: &serde_json::Value) -> Result<()> {
    let payload = serde_json::to_vec(body)?;
    let resp = format!(
        "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\nX-Engine: cart-engine-rust/0.2.0\r\n\r\n",
        payload.len()
    );
    stream.write_all(resp.as_bytes())?;
    stream.write_all(&payload)?;
    stream.flush()?;
    Ok(())
}

fn handle_client(mut stream: TcpStream, engine: Arc<Mutex<BitNetEngine>>) -> Result<()> {
    let mut reader = BufReader::new(stream.try_clone()?);
    let mut req_line = String::new();
    if reader.read_line(&mut req_line)? == 0 {
        return Ok(());
    }
    let parts: Vec<&str> = req_line.split_whitespace().collect();
    if parts.len() < 2 {
        return write_http_json(
            &mut stream,
            "400 Bad Request",
            &serde_json::json!({"error":"bad request"}),
        );
    }
    let method = parts[0];
    let path = parts[1];

    let mut content_len = 0usize;
    loop {
        let mut hline = String::new();
        let n = reader.read_line(&mut hline)?;
        if n == 0 || hline == "\r\n" || hline == "\n" {
            break;
        }
        if let Some((k, v)) = hline.split_once(':') {
            if k.eq_ignore_ascii_case("content-length") {
                content_len = v.trim().parse().unwrap_or(0);
            }
        }
    }
    let mut body = vec![0u8; content_len.min(32 * 1024 * 1024)];
    if !body.is_empty() {
        reader.read_exact(&mut body)?;
    }

    match (method, path) {
        ("GET", "/health") => {
            let eng = engine.lock().unwrap();
            write_http_json(
                &mut stream,
                "200 OK",
                &serde_json::json!({
                    "ok": true,
                    "engine": "cart-engine-rust/0.2.0",
                    "backend": eng.active_backend_name(),
                    "cuda_active": eng.is_cuda_active(),
                    "cuda_probe": probe_cuda_driver(),
                    "model_id": eng.model.manifest.model_id,
                    "base_sha256": eng.model.base_sha256,
                    "mounted_cartridge_id": eng.mounted.as_ref().map(|m| &m.cartridge_id),
                    "mounted_version": eng.mounted.as_ref().map(|m| &m.version),
                }),
            )
        }
        ("POST", "/v1/cart/mount") => {
            let mut eng = engine.lock().unwrap();
            let raw_cart = if body.starts_with(b"CART01\0\0") {
                body
            } else {
                let req: serde_json::Value = serde_json::from_slice(&body)?;
                let cart_path = req["cart_path"]
                    .as_str()
                    .context("provide raw CART01 body or {\"cart_path\":\"...\"}")?;
                fs::read(cart_path)?
            };
            match eng.mount_cartridge(&raw_cart, None) {
                Ok((id, ver, ms)) => write_http_json(
                    &mut stream,
                    "200 OK",
                    &serde_json::json!({
                        "ok": true,
                        "cartridge_id": id,
                        "version": ver,
                        "hot_swap_ms": (ms * 100.0).round() / 100.0,
                        "zero_restart": true,
                    }),
                ),
                Err(e) => write_http_json(
                    &mut stream,
                    "400 Bad Request",
                    &serde_json::json!({ "error": e.to_string() }),
                ),
            }
        }
        ("POST", "/v1/cart/evict") => {
            let mut eng = engine.lock().unwrap();
            let receipt = eng.evict_cartridge();
            write_http_json(&mut stream, "200 OK", &serde_json::to_value(receipt)?)
        }
        ("POST", "/v1/cart/audit") => {
            let req: serde_json::Value = serde_json::from_slice(&body)?;
            let diff = req["diff"].as_str().unwrap_or("");
            let max_tokens = req["max_tokens"].as_u64().unwrap_or(24) as usize;
            let eng = engine.lock().unwrap();
            match eng.audit_diff_neural(diff, max_tokens) {
                Ok(v) => write_http_json(&mut stream, "200 OK", &serde_json::to_value(v)?),
                Err(e) => write_http_json(
                    &mut stream,
                    "500 Internal Server Error",
                    &serde_json::json!({ "error": e.to_string() }),
                ),
            }
        }
        ("POST", "/v1/chat/completions") => {
            let req: serde_json::Value = serde_json::from_slice(&body)?;
            let max_tokens = req["max_tokens"].as_u64().unwrap_or(32) as usize;
            let mut prompt = String::from("<|begin_of_text|>");
            if let Some(msgs) = req["messages"].as_array() {
                for m in msgs {
                    let role = m["role"].as_str().unwrap_or("user");
                    let cap = match role {
                        "system" => "System",
                        "assistant" => "Assistant",
                        _ => "User",
                    };
                    let content = m["content"].as_str().unwrap_or("");
                    prompt.push_str(&format!("{cap}: {content}<|eot_id|>"));
                }
                prompt.push_str("Assistant: ");
            } else if let Some(p) = req["prompt"].as_str() {
                prompt = p.to_string();
            }
            let eng = engine.lock().unwrap();
            match eng.generate_greedy(&prompt, max_tokens) {
                Ok(rec) => write_http_json(
                    &mut stream,
                    "200 OK",
                    &serde_json::json!({
                        "id": "cart-cmpl-1",
                        "object": "chat.completion",
                        "model": eng.model.manifest.model_id,
                        "choices": [{
                            "index": 0,
                            "message": { "role": "assistant", "content": rec.text },
                            "finish_reason": "stop"
                        }],
                        "cart_telemetry": {
                            "first_token_entropy_h1": rec.first_token_entropy_h1,
                            "top1_top2_margin": rec.top1_top2_margin,
                            "gear_used": rec.gear_used,
                            "decode_tok_per_sec": rec.decode_tok_per_sec,
                            "backend": rec.backend,
                        }
                    }),
                ),
                Err(e) => write_http_json(
                    &mut stream,
                    "500 Internal Server Error",
                    &serde_json::json!({ "error": e.to_string() }),
                ),
            }
        }
        _ => write_http_json(
            &mut stream,
            "404 Not Found",
            &serde_json::json!({"error":"not_found"}),
        ),
    }
}

fn handle_client_v2(mut stream: TcpStream, session: Arc<Mutex<Qwen2V2Session>>) -> Result<()> {
    let mut reader = BufReader::new(stream.try_clone()?);
    let mut req_line = String::new();
    if reader.read_line(&mut req_line)? == 0 {
        return Ok(());
    }
    let parts: Vec<&str> = req_line.split_whitespace().collect();
    if parts.len() < 2 {
        return write_http_json(
            &mut stream,
            "400 Bad Request",
            &serde_json::json!({"error":"bad request"}),
        );
    }
    let method = parts[0];
    let path = parts[1];

    let mut content_len = 0usize;
    loop {
        let mut hline = String::new();
        let n = reader.read_line(&mut hline)?;
        if n == 0 || hline == "\r\n" || hline == "\n" {
            break;
        }
        if let Some((k, v)) = hline.split_once(':') {
            if k.eq_ignore_ascii_case("content-length") {
                content_len = v.trim().parse().unwrap_or(0);
            }
        }
    }
    let mut body = vec![0u8; content_len.min(32 * 1024 * 1024)];
    if !body.is_empty() {
        reader.read_exact(&mut body)?;
    }

    match (method, path) {
        ("GET", "/health") => {
            let sess = session.lock().unwrap();
            write_http_json(
                &mut stream,
                "200 OK",
                &serde_json::json!({
                    "ok": true,
                    "engine": "cart-engine-rust/0.2.0",
                    "mode": "serve-v2-tbase02",
                    "zero_multiply": true,
                    "backend": sess.active_backend_name(),
                    "cuda_active": sess.is_cuda_active(),
                    "cuda_probe": probe_cuda_driver(),
                    "model_id": sess.model.manifest.model_id,
                    "effective_bpw": sess.model.manifest.effective_bpw,
                    "max_seq": sess.max_seq,
                    "base_sha256": sess.model.sha256,
                    "mounted_cartridge_id": sess.mounted.as_ref().map(|m| &m.cartridge_id),
                    "mounted_version": sess.mounted.as_ref().map(|m| &m.version),
                    "total_requests": sess.total_requests,
                    "last_gpu_vram_wiped_bytes": sess.last_gpu_vram_wiped_bytes,
                    "last_gpu_residual_or": sess.last_gpu_residual_or,
                }),
            )
        }
        ("GET", "/v1/models") => {
            let sess = session.lock().unwrap();
            write_http_json(
                &mut stream,
                "200 OK",
                &serde_json::json!({
                    "object": "list",
                    "data": [{
                        "id": sess.model.manifest.model_id,
                        "object": "model",
                        "owned_by": "laplace-cart-engine-v2",
                        "zero_multiply": true,
                        "effective_bpw": sess.model.manifest.effective_bpw,
                    }]
                }),
            )
        }
        ("POST", "/v1/cart/mount") => {
            let mut sess = session.lock().unwrap();
            let raw_cart = if body.starts_with(b"CART01\0\0") {
                body
            } else {
                let req: serde_json::Value = serde_json::from_slice(&body)?;
                let cart_path = req["cart_path"]
                    .as_str()
                    .context("provide raw CART01 body or {\"cart_path\":\"...\"}")?;
                fs::read(cart_path)?
            };
            match sess.mount_cartridge(&raw_cart) {
                Ok((id, ver, sha, ms, dsl_bytes, mlock_protected)) => write_http_json(
                    &mut stream,
                    "200 OK",
                    &serde_json::json!({
                        "ok": true,
                        "cartridge_id": id,
                        "version": ver,
                        "cart_sha256": sha,
                        "hot_swap_ms": (ms * 100.0).round() / 100.0,
                        "dsl_bytes": dsl_bytes,
                        "mlock_protected": mlock_protected,
                        "zero_restart": true,
                    }),
                ),
                Err(e) => write_http_json(
                    &mut stream,
                    "400 Bad Request",
                    &serde_json::json!({ "error": e.to_string() }),
                ),
            }
        }
        ("POST", "/v1/cart/evict") => {
            let mut sess = session.lock().unwrap();
            let receipt = sess.evict_cartridge();
            write_http_json(&mut stream, "200 OK", &serde_json::to_value(receipt)?)
        }
        ("POST", "/v1/chat/completions") => {
            let req: serde_json::Value = serde_json::from_slice(&body)?;
            let max_tokens = req["max_tokens"].as_u64().unwrap_or(256) as usize;
            let wipe_after = req["wipe_after"].as_bool().unwrap_or(true);
            let use_cartridge_context = req["use_cartridge_context"].as_bool().unwrap_or(false);

            let mut messages: Vec<(String, String)> = Vec::new();
            if let Some(msgs) = req["messages"].as_array() {
                for m in msgs {
                    let role = m["role"].as_str().unwrap_or("user").to_string();
                    let content = m["content"].as_str().unwrap_or("").to_string();
                    messages.push((role, content));
                }
            } else if let Some(p) = req["prompt"].as_str() {
                messages.push(("user".to_string(), p.to_string()));
            }
            if messages.is_empty() {
                return write_http_json(
                    &mut stream,
                    "400 Bad Request",
                    &serde_json::json!({"error": "missing messages or prompt"}),
                );
            }

            let mut sess = session.lock().unwrap();
            let model_id = sess.model.manifest.model_id.clone();
            match sess.chat_completions(&messages, max_tokens, wipe_after, use_cartridge_context) {
                Ok(res) => {
                    let req_id = sess.total_requests;
                    write_http_json(
                        &mut stream,
                        "200 OK",
                        &serde_json::json!({
                            "id": format!("cart-v2-cmpl-{req_id}"),
                            "object": "chat.completion",
                            "model": model_id,
                            "choices": [{
                                "index": 0,
                                "message": {
                                    "role": "assistant",
                                    "content": res.receipt.text,
                                },
                                "finish_reason": "stop",
                            }],
                            "usage": {
                                "prompt_tokens": res.receipt.prompt_tokens,
                                "completion_tokens": res.receipt.generated_tokens,
                                "total_tokens": res.receipt.prompt_tokens + res.receipt.generated_tokens,
                            },
                            "cart_telemetry": {
                                "engine": "cart-engine-rust/0.2.0",
                                "model": model_id,
                                "backend": res.receipt.backend,
                                "zero_multiply": true,
                                "prefill_ms": res.receipt.prefill_ms,
                                "decode_ms": res.receipt.decode_ms,
                                "decode_tok_per_sec": res.receipt.decode_tok_per_sec,
                                "prompt_tokens": res.receipt.prompt_tokens,
                                "generated_tokens": res.receipt.generated_tokens,
                                "gpu_vram_wiped_bytes": res.gpu_vram_wiped_bytes,
                                "gpu_residual_or": res.gpu_residual_or,
                                "vram_wipe_verified": res.vram_wipe_verified,
                                "mounted_cartridge_id": res.mounted_cartridge_id,
                            },
                        }),
                    )
                }
                Err(e) => write_http_json(
                    &mut stream,
                    "500 Internal Server Error",
                    &serde_json::json!({ "error": e.to_string() }),
                ),
            }
        }
        _ => write_http_json(
            &mut stream,
            "404 Not Found",
            &serde_json::json!({"error":"not_found"}),
        ),
    }
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.command {
        Commands::Serve {
            model,
            listen,
            max_seq,
            device,
        } => {
            let model_path = model.unwrap_or_else(default_nano_tbase_path);
            eprintln!(
                "[cart-engine] loading TBASE01 from {} ...",
                model_path.display()
            );
            let loaded = load_tbase(&model_path)?;
            let pref = DevicePreference::from_str_opt(&device);
            let eng = BitNetEngine::new_with_device(loaded, max_seq, pref)?;
            eprintln!(
                "[cart-engine] loaded {} (sha256={}..., backend={}) on http://{}",
                eng.model.manifest.model_id,
                &eng.model.base_sha256[..16],
                eng.active_backend_name(),
                listen
            );
            let engine = Arc::new(Mutex::new(eng));
            let listener =
                TcpListener::bind(&listen).with_context(|| format!("failed to bind {listen}"))?;
            for s in listener.incoming().flatten() {
                let eng = Arc::clone(&engine);
                let _ = handle_client(s, eng);
            }
            Ok(())
        }
        Commands::Prompt {
            prompt,
            model,
            cart_file,
            max_tokens,
            device,
        } => {
            let model_path = model.unwrap_or_else(default_nano_tbase_path);
            let loaded = load_tbase(&model_path)?;
            let pref = DevicePreference::from_str_opt(&device);
            let mut engine = BitNetEngine::new_with_device(loaded, 1024, pref)?;
            if let Some(cp) = cart_file {
                let raw = fs::read(&cp)?;
                let (id, ver, ms) = engine.mount_cartridge(&raw, None)?;
                eprintln!("[cart-engine] mounted {id} (v{ver}) in {ms:.2} ms");
            }
            let chat = if prompt.starts_with("<|begin_of_text|>") {
                prompt
            } else {
                format!("<|begin_of_text|>System: You are a helpful AI.<|eot_id|>User: {prompt}<|eot_id|>Assistant: ")
            };
            let rec = engine.generate_greedy(&chat, max_tokens)?;
            println!("{}", rec.text);
            eprintln!(
                "[cart-engine] {} tok | {:.1} tok/s | prefill {:.1} ms | H1={:.3} ({}) | backend={}",
                rec.generated_tokens,
                rec.decode_tok_per_sec,
                rec.prefill_ms,
                rec.first_token_entropy_h1,
                rec.gear_used,
                rec.backend
            );
            if engine.mounted.is_some() {
                let amn = engine.evict_cartridge();
                eprintln!(
                    "[cart-engine] evicted in {:.3} ms (residual_trit_sum={})",
                    amn.wipe_ms, amn.residual_trit_sum
                );
            }
            Ok(())
        }
        Commands::BenchV2 => {
            let eng = CudaMultiPlaneEngine::try_new()?
                .context("CUDA driver (libcuda.so.1) unavailable for bench-v2")?;
            let res = eng.bench_v2_kernels()?;
            println!("{}", serde_json::to_string_pretty(&res)?);
            Ok(())
        }
        Commands::VerifyFixture { fixture } => {
            let res = verify_real_layer_fixture(&fixture)?;
            println!("{}", serde_json::to_string_pretty(&res)?);
            Ok(())
        }
        Commands::PromptV2 {
            prompt,
            model,
            max_tokens,
            max_seq,
            raw,
            check_logits,
        } => {
            let loaded = load_tbase2(&model)?;
            let (rec, parity) = run_qwen2_v2_prompt(
                &loaded,
                &prompt,
                max_tokens,
                max_seq,
                raw,
                check_logits.as_deref(),
            )?;
            let out = serde_json::json!({
                "model_id": loaded.manifest.model_id,
                "effective_bpw": loaded.manifest.effective_bpw,
                "receipt": rec,
                "parity": parity,
            });
            println!("{}", serde_json::to_string_pretty(&out)?);
            Ok(())
        }
        Commands::ServeV2 {
            model,
            listen,
            max_seq,
            device,
        } => {
            eprintln!(
                "[cart-engine v0.2.0] loading TBASE02 from {} ...",
                model.display()
            );
            let loaded = load_tbase2(&model)?;
            let pref = DevicePreference::from_str_opt(&device);
            let sess = Qwen2V2Session::new(loaded, max_seq, pref)?;
            eprintln!(
                "[cart-engine v0.2.0] ready: {} ({:.3} bpw, max_seq={}, backend={}) on http://{}",
                sess.model.manifest.model_id,
                sess.model.manifest.effective_bpw,
                sess.max_seq,
                sess.active_backend_name(),
                listen
            );
            let session = Arc::new(Mutex::new(sess));
            let listener =
                TcpListener::bind(&listen).with_context(|| format!("failed to bind {listen}"))?;
            for s in listener.incoming().flatten() {
                let sess_ref = Arc::clone(&session);
                let _ = handle_client_v2(s, sess_ref);
            }
            Ok(())
        }
    }
}
