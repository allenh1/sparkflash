// Copyright (c) 2026 Hunter L. Allen
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

//! The base's parity gate for checkpoints no release names (doc 11 C3b, D206), and for the tiny
//! checkpoints of releases the base learns from a shipped layout (doc 12 L3: Laguna's).
//!
//! Every synthetic fixture of `support/dense_fixtures.rs`, and each [DESCRIBED] tiny in its
//! layout's own spelling (`write_described_checkpoint`), is written to disk as a checkpoint
//! with a word-level tokenizer and served on the base by the binary as a group of one. The host
//! answers too: the binary's host reference (`SPARKFLASH_DENSE_DEVICE=0`) for a derived fixture,
//! and the host engine in this process for a released family's tiny, whose layout the serve's
//! host reference does not open (only the reference release's does: [host_answers]). The two
//! answer the same prompt ids greedily, and their tokens must agree at every step. They may part
//! only where the host's token is among the base's own top [CANDIDATES] candidates within
//! [MARGIN] of the base's choice: the base keeps its key/value cache in BF16 where the reference
//! keeps f32, so a near tie (of two candidates or more, as a flat step of a small vocabulary has)
//! may break either way, and nothing after the first parting is compared.
//!
//! The base's lanes are gated on the same fixtures: two prompts sent at once answer each its own
//! tokens and log-probabilities to the bit, as each did alone.
//!
//! The KV pool is gated on them too, since every serve on the base keeps its states there: the
//! base records the longest prompt in the pool named by [POOL_ENV], a fresh process resumes it
//! (`--kv-pool-resume always`, under a namespace of this run's own) and answers as the first did,
//! parting from it only at a near tie as above. [POOL_ENV]`=off` skips this leg by name;
//! unset, the gate refuses rather than pass a checkpoint the pool was never shown. On a described
//! release, the same process then answers that prompt and [SUFFIX] ids more, resumed from its
//! prefix, and a base that keeps no state answers it whole: the two agree to the bit (D250).
//!
//! The gate needs a CUDA device and the base's cubins (`SPARKFLASH_CUBINS`), so it is ignored by
//! default and run by a window: `SPARKFLASH_CUBINS=<dir> SPARKFLASH_GATE_KV_POOL=<host:port>
//! cargo test -p sparkflash-cli --test base_parity -- --ignored`. Without the cubins it refuses
//! by name rather than passing.

#[path = "support/chatml.rs"]
mod chatml;
#[path = "support/dense_fixtures.rs"]
mod fixtures;

use std::collections::BTreeMap;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, Mutex, mpsc};
use std::time::{Duration, Instant};

use serde_json::{Value, json};
use sparkflash_model::Architecture;

use fixtures::{Fixture, derived_fixtures, write_fixture};

/// The widest gap, in nats, between two of the base's candidates at which the base and the host
/// reference may choose differently: the BF16 cache's rounding carried through a fixture's layers
/// moves a logit by about 2e-2 (the bound the retired dense arm's per-layer gate held).
const MARGIN: f64 = 0.05;

/// How many of the base's candidates a step reports, to find the host's token among them.
const CANDIDATES: usize = 5;

/// The pool the gate's pool leg uses, as `host:port`, or `off`.
const POOL_ENV: &str = "SPARKFLASH_GATE_KV_POOL";

/// The file holding that pool's secret, when it asks for one.
const POOL_SECRET_ENV: &str = "SPARKFLASH_GATE_KV_POOL_SECRET";

/// How long a recorded state may take to leave the base's write queue.
const POOL_FLUSH: Duration = Duration::from_secs(120);

/// Where the pool leg's states go: the pool's address, its secret file and this run's namespace.
struct PoolLeg {
    addr: String,
    secret: Option<PathBuf>,
    run: String,
}

impl PoolLeg {
    /// The leg [POOL_ENV] asks for: `None` for `off`.
    ///
    /// # Panics
    /// When [POOL_ENV] is unset: a gate that never showed the pool a checkpoint does not pass.
    fn from_env() -> Option<Self> {
        let addr = std::env::var(POOL_ENV).unwrap_or_else(|_| {
            panic!(
                "{POOL_ENV} names the KV pool (host:port) the gate records to and resumes from, \
                 as every serve on the base can; {POOL_ENV}=off skips the pool leg by name"
            )
        });
        if addr == "off" {
            eprintln!("conformance: base parity: the KV pool leg is off ({POOL_ENV}=off)");
            return None;
        }
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |elapsed| elapsed.as_nanos());
        Some(Self {
            addr,
            secret: std::env::var_os(POOL_SECRET_ENV).map(PathBuf::from),
            run: format!("base-parity-{}-{stamp}", std::process::id()),
        })
    }
}

/// Decode steps after each prompt's first token.
const STEPS: usize = 3;

/// `(prompt length, salt)` of each prompt: two chunks of the bulk tile's rows, a short prompt,
/// and one of decode rows only.
const PROMPTS: [(usize, usize); 3] = [(300, 1), (40, 2), (6, 3)];

/// The ids the partial-resume leg adds to the longest prompt: fewer than the bulk prefill's
/// shortest prompt, so the resumed suffix runs as exact steps while the whole prompt is a chunk.
const SUFFIX: (usize, usize) = (20, 4);

fn binary() -> Command {
    Command::new(env!("CARGO_BIN_EXE_sparkflash"))
}

/// A prompt of ordinary words: its ids stay below the fixtures' [SPECIALS] (every fixture's
/// vocabulary is 256).
fn prompt_of(length: usize, salt: usize) -> Vec<u32> {
    (0..length)
        .map(|index| ((index * 31 + salt * 7 + 3) % 241) as u32)
        .collect()
}

/// The ChatML spellings the fixtures' tokenizer carries, at the vocabulary's top ids in this
/// order, for [chatml::TEMPLATE]'s turns and the end ids. The prompts' ids stay below them.
const SPECIALS: [&str; 6] = [
    "<|vision_start|>",
    "<|vision_end|>",
    "<|image_pad|>",
    "<|im_start|>",
    "<|im_end|>",
    "<|endoftext|>",
];

/// A word-level tokenizer over the fixture's whole vocabulary: id `n` is the word `wn`, except
/// the top ids, which are [SPECIALS].
fn tokenizer(vocab: usize) -> Value {
    let first_special = vocab - SPECIALS.len();
    let spelling = |id: usize| match id.checked_sub(first_special) {
        Some(index) => SPECIALS[index].to_owned(),
        None => format!("w{id}"),
    };
    let words: BTreeMap<String, Value> = (0..vocab).map(|id| (spelling(id), json!(id))).collect();
    let added: Vec<Value> = (first_special..vocab)
        .map(|id| {
            json!({
                "id": id,
                "content": spelling(id),
                "single_word": false,
                "lstrip": false,
                "rstrip": false,
                "normalized": false,
                "special": true,
            })
        })
        .collect();
    json!({
        "version": "1.0",
        "truncation": null,
        "padding": null,
        "added_tokens": added,
        "normalizer": null,
        "pre_tokenizer": {"type": "Whitespace"},
        "post_processor": null,
        "decoder": null,
        "model": {"type": "WordLevel", "vocab": words, "unk_token": "w0"},
    })
}

/// `fixture` as a checkpoint under `root/<family>`, with its tokenizer, [chatml::TEMPLATE] and a
/// generation config whose end ids are `<|im_end|>` and `<|endoftext|>`, the vocabulary's last two.
/// The tiny checkpoints of shipped layouts the gate serves beside the derived fixtures: each
/// config at the widths the device's dense bodies take (the derived fixtures' hidden 256; the
/// host's tiny is 64 wide, which no device body serves), written with the described writer's
/// values at [DESCRIBED_SEED].
const DESCRIBED: [(&str, &[(&str, u64)]); 1] = [(
    include_str!("../../sparkflash-engine/tests/fixtures/laguna-tiny/config.json"),
    &[
        ("hidden_size", 256),
        ("intermediate_size", 512),
        ("moe_intermediate_size", 64),
        ("shared_expert_intermediate_size", 64),
        ("head_dim", 64),
    ],
)];

/// The described writer's seed (the host reference's Laguna fixture's).
const DESCRIBED_SEED: u64 = 7;

fn checkpoint(fixture: &Fixture, root: &Path) -> (String, PathBuf) {
    let architecture =
        Architecture::from_json(&fixture.config.to_string()).expect("the fixture parses");
    let directory = root.join(&architecture.family);
    write_fixture(fixture, &directory);
    let vocab = fixture.value("vocab_size");
    serving_files(&architecture.family, &directory, vocab);
    (architecture.family, directory)
}

/// A [DESCRIBED] config at its widths, written as a checkpoint in its layout's own spelling under
/// `root`, its template reading the thinking switch the layout names.
fn described_checkpoint(
    (config, widths): (&str, &[(&str, u64)]),
    root: &Path,
) -> (String, PathBuf) {
    let mut value: Value = serde_json::from_str(config).expect("the config is JSON");
    for (key, width) in widths {
        value[*key] = json!(width);
    }
    let config = serde_json::to_string_pretty(&value).expect("the config renders");
    let architecture = Architecture::from_json(&config).expect("the config parses");
    let directory = root.join(&architecture.family);
    std::fs::create_dir_all(&directory).expect("the fixture directory");
    std::fs::write(directory.join("config.json"), &config).expect("the config writes");
    let described =
        Architecture::from_checkpoint_dir(&directory).expect("the shipped layout describes it");
    sparkflash_engine::checkpoint::write_described_checkpoint(
        &directory,
        &described,
        DESCRIBED_SEED,
        1,
    )
    .expect("the checkpoint writes");
    let vocab = value["vocab_size"].as_u64().expect("a vocabulary") as usize;
    serving_files(&architecture.family, &directory, vocab);
    let switch = sparkflash_model::layout::matching(&described)
        .expect("the shipped layouts load")
        .and_then(|layout| layout.prompt)
        .and_then(|prompt| prompt.thinking);
    chatml::write_reading(&directory, switch.as_deref());
    (architecture.family, directory)
}

/// The host engine's greedy answers to `prompts` over the checkpoint at `directory`, as the
/// serve's host reference would give them: `STEPS + 1` tokens each, ending early at a stop id the
/// serve reads from the same checkpoint. The serve's host
/// reference opens only the reference release's layout, so a released family's tiny is answered
/// here, by the same engine.
fn host_answers(directory: &Path, prompts: &[Vec<u32>]) -> Vec<Answer> {
    use sparkflash_engine::forward::{InferenceEngine, SequenceState};
    let config = sparkflash_engine::described::host_config_dir(directory)
        .unwrap_or_else(|error| panic!("the host opens {}: {error}", directory.display()));
    let source = sparkflash_model::layout::open_checkpoint(
        directory,
        &directory.join("model.safetensors.index.json"),
    )
    .expect("the checkpoint opens");
    let tokens = Architecture::from_checkpoint_dir(directory)
        .expect("the checkpoint describes itself")
        .tokens;
    let stops = tokens.turn_ends(tokens.end_of_sequence().expect("an end of sequence"));
    let engine = InferenceEngine::new(
        config,
        Box::new(source),
        sparkflash_weights::linalg::REFERENCE_TENSOR_LIMIT,
    )
    .expect("the host engine opens");
    prompts
        .iter()
        .map(|prompt| {
            let mut state = SequenceState::new(engine.config());
            let mut step = engine
                .prefill(&mut state, prompt)
                .expect("the host prefills");
            let mut ids = Vec::new();
            loop {
                let id = step.next_token.expect("the host chose a token");
                ids.push(id);
                if ids.len() == STEPS + 1 || stops.contains(&id) {
                    break;
                }
                step = engine.decode(&mut state, id).expect("the host decodes");
            }
            Answer {
                ids,
                top: Vec::new(),
            }
        })
        .collect()
}

/// The tokenizer, generation config and chat template a served fixture reads.
fn serving_files(family: &str, directory: &Path, vocab: usize) {
    assert!(
        vocab >= 241 + SPECIALS.len(),
        "{family}: the prompts' words and the specials need a vocabulary of 247"
    );
    std::fs::write(
        directory.join("tokenizer.json"),
        tokenizer(vocab).to_string(),
    )
    .expect("the tokenizer writes");
    std::fs::write(
        directory.join("generation_config.json"),
        json!({"eos_token_id": [vocab - 2, vocab - 1]}).to_string(),
    )
    .expect("the generation config writes");
    chatml::write(directory);
}

fn free_port() -> u16 {
    TcpListener::bind("127.0.0.1:0")
        .and_then(|listener| listener.local_addr())
        .expect("a free port")
        .port()
}

/// One greedy answer: each step's id, and the base's top [CANDIDATES] `(id, logprob)` where asked.
#[derive(Debug, PartialEq)]
struct Answer {
    ids: Vec<u32>,
    top: Vec<Vec<(u32, f64)>>,
}

struct Server {
    child: Child,
    base: String,
    log: Arc<Mutex<Vec<String>>>,
    model: String,
}

impl Server {
    /// The checkpoint on the base, as a group of one on this device, keeping its states in
    /// `pool` under the namespace `family` takes in this run when one is given.
    fn base(directory: &Path, cubins: &Path, pool: Option<(&PoolLeg, &str)>) -> Self {
        let mut command = binary();
        command
            .arg("serve")
            .arg("--checkpoint")
            .arg(directory)
            .args([
                "--tp4-world-size",
                "1",
                "--tp4-rank",
                "0",
                "--tp4-peers",
                "127.0.0.1",
            ])
            .arg("--tp4-base-port")
            .arg(free_port().to_string())
            .arg("--tp4-control-port")
            .arg(free_port().to_string())
            .arg("--tp4-device")
            .arg(cubins)
            .args(["--bind", "127.0.0.1:0"])
            .env("SPARKFLASH_CUBINS", cubins)
            .env("SPARK_COMM_PEERS", "127.0.0.1")
            .env("SPARKFLASH_DENSE_DEVICE", "1")
            .env("SPARKFLASH_DRAFT", "0")
            .env("SPARKFLASH_PREFIX_CACHE", "0");
        if let Some((pool, family)) = pool {
            command
                .arg("--kv-pool")
                .arg(&pool.addr)
                .arg("--kv-pool-namespace")
                .arg(format!("{}-{family}", pool.run))
                .args(["--kv-pool-resume", "always"]);
            if let Some(secret) = &pool.secret {
                command.arg("--kv-pool-secret-file").arg(secret);
            }
        }
        Self::spawn(command, "the base")
    }

    /// The checkpoint on the host reference.
    fn host(directory: &Path) -> Self {
        let mut command = binary();
        command
            .arg("serve")
            .arg("--checkpoint")
            .arg(directory)
            .args(["--bind", "127.0.0.1:0"])
            .env("SPARKFLASH_DENSE_DEVICE", "0");
        Self::spawn(command, "the host reference")
    }

    fn spawn(mut command: Command, what: &str) -> Self {
        let mut child = command
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("serve starts");
        let log = Arc::new(Mutex::new(Vec::new()));
        let (tx, rx) = mpsc::channel();
        let pipes: [Option<Box<dyn Read + Send>>; 2] = [
            child.stdout.take().map(|pipe| Box::new(pipe) as _),
            child.stderr.take().map(|pipe| Box::new(pipe) as _),
        ];
        for pipe in pipes.into_iter().flatten() {
            let (log, tx) = (Arc::clone(&log), tx.clone());
            std::thread::spawn(move || {
                for line in BufReader::new(pipe).lines().map_while(Result::ok) {
                    let _ = tx.send(line.clone());
                    log.lock().expect("log").push(line);
                }
            });
        }
        drop(tx);
        let deadline = Instant::now() + Duration::from_secs(600);
        let mut base = None;
        while Instant::now() < deadline {
            match rx.recv_timeout(Duration::from_millis(200)) {
                Ok(line) => {
                    if let Some(rest) = line.split("listening on ").nth(1) {
                        base = Some(rest.trim().to_owned());
                        break;
                    }
                }
                Err(mpsc::RecvTimeoutError::Timeout) => {
                    if child.try_wait().ok().flatten().is_some() {
                        break;
                    }
                }
                Err(mpsc::RecvTimeoutError::Disconnected) => break,
            }
        }
        let Some(base) = base else {
            let _ = child.kill();
            let _ = child.wait();
            panic!(
                "{what} did not report its address; log:\n{}",
                log.lock().expect("log").join("\n")
            );
        };
        let models = exchange(&base, "GET", "/v1/models", None);
        let listed: Value = serde_json::from_str(&models.1).expect("models JSON");
        let model = listed["data"][0]["id"]
            .as_str()
            .unwrap_or_else(|| panic!("{what} lists no model: {}", models.1))
            .to_owned();
        Self {
            child,
            base,
            log,
            model,
        }
    }

    /// `prompt`'s greedy answer of `STEPS + 1` tokens, with the top [CANDIDATES]
    /// log-probabilities of each step where `top` asks for them.
    fn answer(&self, prompt: &[u32], top: bool) -> Answer {
        let mut body = json!({
            "model": self.model,
            "prompt": prompt,
            "max_tokens": STEPS + 1,
            "temperature": 0.0,
            "return_token_ids": true,
        });
        if top {
            body["logprobs"] = json!(CANDIDATES);
            body["return_tokens_as_token_ids"] = json!(true);
        }
        let (status, text) = exchange(
            &self.base,
            "POST",
            "/v1/completions",
            Some(&body.to_string()),
        );
        assert_eq!(status, 200, "{text}\nlog:\n{}", self.log_text());
        let reply: Value = serde_json::from_str(&text).expect("completion JSON");
        let choice = &reply["choices"][0];
        let ids = choice["token_ids"]
            .as_array()
            .unwrap_or_else(|| panic!("no token ids: {text}"))
            .iter()
            .map(|id| id.as_u64().expect("an id") as u32)
            .collect();
        let top = if top {
            choice["logprobs"]["top_logprobs"]
                .as_array()
                .unwrap_or_else(|| panic!("no top log-probabilities: {text}"))
                .iter()
                .map(|step| {
                    let mut pairs: Vec<(u32, f64)> = step
                        .as_object()
                        .expect("a step's candidates")
                        .iter()
                        .map(|(token, logprob)| {
                            let id = token
                                .strip_prefix("token_id:")
                                .and_then(|id| id.parse().ok())
                                .unwrap_or_else(|| panic!("a token id key: {token}"));
                            (id, logprob.as_f64().expect("a log-probability"))
                        })
                        .collect();
                    pairs.sort_by(|a, b| b.1.total_cmp(&a.1));
                    pairs
                })
                .collect()
        } else {
            Vec::new()
        };
        Answer { ids, top }
    }

    /// Whether a log line containing `needle` arrives within `limit`.
    fn awaits(&self, needle: &str, limit: Duration) -> bool {
        let deadline = Instant::now() + limit;
        while Instant::now() < deadline {
            if self
                .log
                .lock()
                .expect("log")
                .iter()
                .any(|line| line.contains(needle))
            {
                return true;
            }
            std::thread::sleep(Duration::from_millis(100));
        }
        false
    }

    /// Whether `count` log lines containing `needle` have arrived within `limit`.
    fn awaits_count(&self, needle: &str, count: usize, limit: Duration) -> bool {
        let deadline = Instant::now() + limit;
        while Instant::now() < deadline {
            let seen = (self.log.lock().expect("log").iter())
                .filter(|line| line.contains(needle))
                .count();
            if seen >= count {
                return true;
            }
            std::thread::sleep(Duration::from_millis(100));
        }
        false
    }

    fn log_text(&self) -> String {
        self.log.lock().expect("log").join("\n")
    }
}

impl Drop for Server {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

/// `(status, body)` of one request.
fn exchange(base: &str, method: &str, path: &str, body: Option<&str>) -> (u16, String) {
    let address = base.trim_start_matches("http://");
    let mut stream = TcpStream::connect(address).expect("connect");
    stream
        .set_read_timeout(Some(Duration::from_secs(600)))
        .expect("timeout");
    let body = body.unwrap_or("");
    let request = format!(
        "{method} {path} HTTP/1.1\r\nHost: {address}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    stream.write_all(request.as_bytes()).expect("write");
    let mut raw = Vec::new();
    stream.read_to_end(&mut raw).expect("read");
    let text = String::from_utf8_lossy(&raw).into_owned();
    let (head, body) = text.split_once("\r\n\r\n").expect("HTTP head");
    let status = head
        .lines()
        .next()
        .and_then(|line| line.split_whitespace().nth(1))
        .and_then(|code| code.parse().ok())
        .expect("status");
    let body = if head
        .to_ascii_lowercase()
        .contains("transfer-encoding: chunked")
    {
        dechunk(body)
    } else {
        body.to_owned()
    };
    (status, body)
}

fn dechunk(body: &str) -> String {
    let (mut rest, mut out) = (body, String::new());
    while let Some((size, tail)) = rest.split_once("\r\n") {
        let Ok(size) = usize::from_str_radix(size.trim(), 16) else {
            break;
        };
        if size == 0 || tail.len() < size {
            break;
        }
        out.push_str(&tail[..size]);
        rest = tail[size..].strip_prefix("\r\n").unwrap_or("");
    }
    out
}

/// Where `base` and `host` part, if they do outside a near tie: the reason, or `None`.
fn parting(base: &Answer, host: &Answer) -> Option<String> {
    for (step, (ours, theirs)) in base.ids.iter().zip(&host.ids).enumerate() {
        if ours == theirs {
            continue;
        }
        let candidates = &base.top[step];
        let chosen = candidates.iter().find(|(id, _)| id == ours);
        let other = candidates.iter().find(|(id, _)| id == theirs);
        let tie = match (chosen, other) {
            (Some((_, a)), Some((_, b))) => (a - b).abs() <= MARGIN,
            _ => false,
        };
        return (!tie).then(|| {
            format!("step {step}: the base chose {ours}, the host {theirs}; the base's top {CANDIDATES} {candidates:?}")
        });
    }
    (base.ids.len() != host.ids.len()).then(|| {
        format!(
            "the base answered {} tokens, the host {}",
            base.ids.len(),
            host.ids.len()
        )
    })
}

#[test]
#[ignore = "needs a CUDA device and the base's cubins (SPARKFLASH_CUBINS)"]
fn every_derived_fixture_serves_on_the_base_as_the_host_reference_answers() {
    let cubins = PathBuf::from(std::env::var("SPARKFLASH_CUBINS").expect(
        "SPARKFLASH_CUBINS names the base's cubin directory: the gate runs where the base can",
    ));
    let pool = PoolLeg::from_env();
    let root = tempfile::tempdir().expect("a temporary directory");
    let mut failures = Vec::new();
    let checkpoints: Vec<(String, PathBuf, bool)> = derived_fixtures()
        .iter()
        .map(|fixture| {
            let (family, directory) = checkpoint(fixture, root.path());
            (family, directory, false)
        })
        .chain(DESCRIBED.iter().map(|&described| {
            let (family, directory) = described_checkpoint(described, root.path());
            (family, directory, true)
        }))
        .collect();
    for (family, directory, described) in checkpoints {
        let before = failures.len();
        // A fixture that cannot boot or answer is recorded and the gate goes on, so one window
        // names every fixture's state, not the first refusal's.
        let ran = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let prompts: Vec<Vec<u32>> = PROMPTS
                .iter()
                .map(|&(length, salt)| prompt_of(length, salt))
                .collect();
            let host: Vec<Answer> = if described {
                host_answers(&directory, &prompts)
            } else {
                let server = Server::host(&directory);
                prompts
                    .iter()
                    .map(|prompt| server.answer(prompt, false))
                    .collect()
            };
            let server = Server::base(
                &directory,
                &cubins,
                pool.as_ref().map(|pool| (pool, family.as_str())),
            );
            let alone: Vec<Answer> = prompts
                .iter()
                .map(|prompt| server.answer(prompt, true))
                .collect();
            for ((&(length, _), base), host) in PROMPTS.iter().zip(&alone).zip(&host) {
                if let Some(reason) = parting(base, host) {
                    failures.push(format!("{family}, a {length}-id prompt: {reason}"));
                }
            }
            // Lanes: the prompts at once answer as each did alone, to the bit.
            let lanes = &server;
            let together: Vec<Answer> = std::thread::scope(|scope| {
                let handles: Vec<_> = prompts
                    .iter()
                    .map(|prompt| scope.spawn(move || lanes.answer(prompt, true)))
                    .collect();
                handles
                    .into_iter()
                    .map(|handle| handle.join().expect("a lane's request"))
                    .collect()
            });
            for ((&(length, _), alone), together) in PROMPTS.iter().zip(&alone).zip(&together) {
                if alone != together {
                    failures.push(format!(
                    "{family}, a {length}-id prompt beside the others: {together:?}, alone {alone:?}"
                ));
                }
            }
            // The pool: the longest prompt's state, recorded by this process, is resumed by a
            // fresh one, which answers as this one did.
            if let Some(pool) = &pool {
                let flushed = server.awaits("the write queue is empty", POOL_FLUSH);
                let recorded = server.log_text();
                drop(server);
                if !flushed {
                    failures.push(format!(
                        "{family}: the base recorded no state in the pool within {}s; log:\n{recorded}",
                        POOL_FLUSH.as_secs()
                    ));
                    return;
                }
                let (length, _) = PROMPTS[0];
                let fresh = Server::base(&directory, &cubins, Some((pool, family.as_str())));
                let resumed = fresh.answer(&prompts[0], true);
                if !fresh.awaits("sparkflash pool: resumed", Duration::from_secs(5)) {
                    failures.push(format!(
                        "{family}, a {length}-id prompt: a fresh base did not resume it from the pool; log:\n{}",
                        fresh.log_text()
                    ));
                    return;
                } else if let Some(reason) = parting(
                    &resumed,
                    &Answer {
                        ids: alone[0].ids.clone(),
                        top: Vec::new(),
                    },
                ) {
                    failures.push(format!(
                        "{family}, a {length}-id prompt resumed from the pool: {reason}"
                    ));
                }
                // A kept prefix and a fresh suffix (NUMERICS §1 item 2): the longest prompt and a
                // few ids more, resumed from its state, answer as the same ids prefilled whole by
                // a base that keeps none, to the bit (ids and top candidates). The suffix runs as
                // exact steps and the whole prompt as a bulk chunk, so this is where a chunk's
                // arithmetic would part from a step's. A described release's profile keeps its
                // chunks row-invariant (D250); a derived fixture's walk has no such form yet, so
                // the leg is named and skipped for it.
                if !described {
                    eprintln!(
                        "conformance: base parity {family}: the partial-resume bit leg runs on \
                         row-invariant walks only (D250); skipped"
                    );
                    return;
                }
                let (suffix, salt) = SUFFIX;
                let extended: Vec<u32> = (prompts[0].iter().copied())
                    .chain(prompt_of(suffix, salt))
                    .collect();
                let part = fresh.answer(&extended, true);
                if !fresh.awaits_count("sparkflash pool: resumed", 2, Duration::from_secs(5)) {
                    failures.push(format!(
                        "{family}, a {}-id prompt: a fresh base did not resume its {length}-id \
                         prefix from the pool; log:\n{}",
                        extended.len(),
                        fresh.log_text()
                    ));
                    return;
                }
                drop(fresh);
                let whole = Server::base(&directory, &cubins, None).answer(&extended, true);
                if part != whole {
                    failures.push(format!(
                        "{family}, a {}-id prompt resumed from its {length}-id prefix: {part:?}, \
                         prefilled whole {whole:?}",
                        extended.len()
                    ));
                }
            }
        }));
        if let Err(payload) = ran {
            let text = payload
                .downcast_ref::<String>()
                .cloned()
                .or_else(|| {
                    payload
                        .downcast_ref::<&str>()
                        .map(|text| (*text).to_owned())
                })
                .unwrap_or_default();
            // The panic carries the server's whole log: its refusals and errors name the cause.
            let cause: Vec<&str> = text
                .lines()
                .filter(|line| {
                    line.contains("refus")
                        || line.contains("rror")
                        || line.contains("panicked")
                        || line.contains("cannot")
                })
                .take(4)
                .collect();
            let head = text.lines().next().unwrap_or("");
            failures.push(format!("{family}: {head} | {}", cause.join(" | ")));
        }
        let verdict = if failures.len() == before {
            "PASS"
        } else {
            "FAIL"
        };
        eprintln!("conformance: base parity {family}: {verdict}");
    }
    assert!(
        failures.is_empty(),
        "the base parts from the host reference:\n{}",
        failures.join("\n")
    );
}
