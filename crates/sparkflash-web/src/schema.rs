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

//! What the console shows for every value of [`SparkConfig`].
//!
//! The console draws the cluster's settings from this table and holds no form of its own. A
//! field added to the configuration and not described here fails this module's test by name,
//! so no setting reaches a release without a control, a tooltip and a recommendation.
//!
//! The engine's switches are environment variables in `network.env`. The ones listed here are
//! the documented ones the launcher hands to every rank (or that rank 0 alone reads); any other
//! variable is still set through the map itself.

use crate::config::SparkConfig;
use sparkflash_settings::{Applies, Choice, Cond, Fact, Kind, Schema, Section, Setting, Variable};

const SECTIONS: &[Section] = &[
    Section {
        id: "model",
        title: "Model",
        blurb: "Which checkpoint the cluster serves and where its files are.",
    },
    Section {
        id: "runtime",
        title: "Runtime",
        blurb: "How much context and how many requests at once the engine is started for.",
    },
    Section {
        id: "cache",
        title: "Prompt cache and KV pool",
        blurb: "How a prompt that continues an earlier one avoids being processed again.",
    },
    Section {
        id: "prefill",
        title: "Prompt processing",
        blurb: "Switches of the pass that reads a prompt before the first token is written.",
    },
    Section {
        id: "decode",
        title: "Generation",
        blurb: "Switches of the steps that write tokens.",
    },
    Section {
        id: "cluster",
        title: "Cluster",
        blurb: "The nodes, in rank order, and how the lead reaches them.",
    },
    Section {
        id: "network",
        title: "Network",
        blurb: "The fast links the ranks exchange activations over.",
    },
    Section {
        id: "paths",
        title: "Paths",
        blurb: "Where the checkout, the binary and the logs are on every node.",
    },
    Section {
        id: "web",
        title: "Lead agent",
        blurb: "The lead node's control listener, which the console calls.",
    },
    Section {
        id: "stats",
        title: "Lead telemetry",
        blurb: "The lead's own short history of the serving node.",
    },
    Section {
        id: "advanced",
        title: "Other variables",
        blurb: "Environment variables with no control of their own.",
    },
];

const FACTS: &[Fact] = &[
    Fact {
        name: "lane_group",
        meaning: "the selected model runs as a lane group",
    },
    Fact {
        name: "solo",
        meaning: "the selected model runs as one process on the lead",
    },
    Fact {
        name: "deepseek",
        meaning: "the selected model is DeepSeek-V4.1-Flash",
    },
    Fact {
        name: "rank0_local",
        meaning: "rank 0 runs on the lead node itself",
    },
    Fact {
        name: "stored_window",
        meaning: "a model picked on the Models page stored its context window",
    },
];

/// The facts that hold for `config`, by [`Fact::name`].
#[must_use]
pub fn facts(config: &SparkConfig) -> Vec<&'static str> {
    let mut facts = Vec::new();
    if config.is_lane_group() {
        facts.push("lane_group");
    }
    if config.is_solo() {
        facts.push("solo");
    }
    if config
        .serving()
        .is_some_and(|serving| serving.model_type == "deepseek_v41")
    {
        facts.push("deepseek");
    }
    if config.cluster.nodes.first().is_some_and(|node| node.local) {
        facts.push("rank0_local");
    }
    if config.model.context_tokens.is_some() {
        facts.push("stored_window");
    }
    facts
}

const ALWAYS: &[Cond] = &[];
const GROUP: &[Cond] = &[Cond::NoFact { name: "solo" }];
const LANES: &[Cond] = &[Cond::Fact { name: "lane_group" }];
const DEVICE: &[Cond] = &[Cond::On {
    path: "engine.device",
}];
const NO_CHECKPOINT: &[Cond] = &[Cond::Off {
    path: "model.checkpoint",
}];
const STORED_WINDOW: &[Cond] = &[Cond::Fact {
    name: "stored_window",
}];
const DEEPSEEK: &[Cond] = &[
    Cond::Fact { name: "deepseek" },
    Cond::On {
        path: "engine.device",
    },
];
const RANK0: &[Cond] = &[
    Cond::Fact {
        name: "rank0_local",
    },
    Cond::On {
        path: "engine.device",
    },
];
const POOL: &[Cond] = &[
    Cond::Fact {
        name: "rank0_local",
    },
    Cond::On {
        path: "engine.device",
    },
    Cond::On {
        path: "network.env.SPARKFLASH_POOL",
    },
];
const TUNED_COST: &[Cond] = &[
    Cond::Fact { name: "deepseek" },
    Cond::On {
        path: "engine.device",
    },
    Cond::On {
        path: "network.env.SPARKFLASH_SPEC_BATCH_COST",
    },
];

const fn text(placeholder: &'static str) -> Kind {
    Kind::Text { placeholder }
}

const fn path(placeholder: &'static str) -> Kind {
    Kind::Path { placeholder }
}

const fn whole(min: i64, max: Option<i64>, unit: &'static str) -> Kind {
    Kind::Integer {
        min: Some(min),
        max,
        unit,
    }
}

#[allow(clippy::too_many_arguments)]
const fn field(
    path: &'static str,
    section: &'static str,
    label: &'static str,
    kind: Kind,
    applies: Applies,
    when: &'static [Cond],
    help: &'static str,
    advice: &'static str,
) -> Setting {
    Setting {
        path,
        section,
        label,
        kind,
        help,
        advice,
        when,
        applies,
        optional: false,
        variable: None,
    }
}

/// A value that may be left unset, in which case the engine picks it.
#[allow(clippy::too_many_arguments)]
const fn optional(
    path: &'static str,
    section: &'static str,
    label: &'static str,
    kind: Kind,
    applies: Applies,
    when: &'static [Cond],
    help: &'static str,
    advice: &'static str,
) -> Setting {
    let mut setting = field(path, section, label, kind, applies, when, help, advice);
    setting.optional = true;
    setting
}

/// A switch kept in `network.env`. `unset` is what the engine does without the variable;
/// `on` and `off` are the texts stored for each state. Putting a switch back to its unset
/// state removes the variable.
#[allow(clippy::too_many_arguments)]
const fn switch(
    path: &'static str,
    section: &'static str,
    label: &'static str,
    unset: &'static str,
    on: &'static str,
    off: &'static str,
    when: &'static [Cond],
    help: &'static str,
    advice: &'static str,
) -> Setting {
    let mut setting = field(
        path,
        section,
        label,
        Kind::Toggle,
        Applies::Launch,
        when,
        help,
        advice,
    );
    setting.optional = true;
    setting.variable = Some(Variable { unset, on, off });
    setting
}

/// A value kept in `network.env`; `unset` is what the engine uses without the variable.
#[allow(clippy::too_many_arguments)]
const fn variable(
    path: &'static str,
    section: &'static str,
    label: &'static str,
    kind: Kind,
    unset: &'static str,
    when: &'static [Cond],
    help: &'static str,
    advice: &'static str,
) -> Setting {
    let mut setting = field(
        path,
        section,
        label,
        kind,
        Applies::Launch,
        when,
        help,
        advice,
    );
    setting.optional = true;
    setting.variable = Some(Variable {
        unset,
        on: "",
        off: "",
    });
    setting
}

const DRAFTING: &[Choice] = &[
    Choice {
        value: "default",
        label: "Model default",
        help: "What the model's own profile says: the models that ship a drafter draft.",
    },
    Choice {
        value: "on",
        label: "On",
        help: "Always draft with the model's drafter. A model without one refuses to start.",
    },
    Choice {
        value: "off",
        label: "Off",
        help: "Never draft: every token is one full step. Slower, with the same text.",
    },
];

const POOL_RESUME: &[Choice] = &[
    Choice {
        value: "faster",
        label: "When faster",
        help: "Fetch a state only when fetching is estimated to take less time than processing those tokens again.",
    },
    Choice {
        value: "always",
        label: "Always",
        help: "Fetch every state the pool holds, even over a slow link.",
    },
];

const SETTINGS: &[Setting] = &[
    // ---- model ----
    field(
        "model.id",
        "model",
        "Model",
        text("organization/model"),
        Applies::Launch,
        ALWAYS,
        "The checkpoint's Hugging Face id. It names the weights to look up and is the model name the API answers as.",
        "Pick a model on the Models page rather than typing one: that page checks the weights fit and are on every node.",
    ),
    field(
        "model.checkpoint",
        "model",
        "Checkpoint directory",
        path("/path/to/snapshot"),
        Applies::Launch,
        ALWAYS,
        "The directory holding the checkpoint's files, the same path on every node. Empty looks the model up in the Hugging Face cache.",
        "Leave empty unless the weights live outside the Hugging Face cache. Never point it at a network mount: serving reads weights from local disks only.",
    ),
    field(
        "model.hub_cache",
        "model",
        "Hugging Face cache",
        path("~/.cache/huggingface/hub"),
        Applies::Launch,
        NO_CHECKPOINT,
        "The Hugging Face cache the model id is looked up in. Empty is the standard place: HF_HUB_CACHE, then $HF_HOME/hub, then ~/.cache/huggingface/hub.",
        "Leave empty unless the nodes keep their cache somewhere else.",
    ),
    field(
        "model.tokenizer",
        "model",
        "Tokenizer file",
        path("<checkpoint>/tokenizer.json"),
        Applies::Launch,
        ALWAYS,
        "The tokenizer.json the server reads. Empty uses the one inside the checkpoint directory.",
        "Leave empty. Set it only to test a replacement tokenizer; a tokenizer that does not match the weights produces nonsense.",
    ),
    field(
        "model.converted_dir",
        "model",
        "Converted weights",
        path("~/.cache/sparkflash/converted"),
        Applies::Launch,
        ALWAYS,
        "Where each rank's converted weight files are kept, the same path on every node. The console adds a folder per checkpoint below it.",
        "Keep the default. It must be a local disk with room for the model on every node.",
    ),
    field(
        "model.cubins",
        "model",
        "Kernel directory",
        path("target/cubins"),
        Applies::Launch,
        DEVICE,
        "The directory of compiled GPU kernels (built by scripts/build-cubins.sh) that the DeepSeek device path loads at start.",
        "Keep the default. It must hold the kernels built from the same commit as the binary, or the ranks refuse to start.",
    ),
    optional(
        "model.context_tokens",
        "model",
        "Checkpoint's own window",
        whole(1, None, "tokens"),
        Applies::Launch,
        STORED_WINDOW,
        "The context window the selected checkpoint declares, stored when a model is picked on the Models page. It caps the context length below.",
        "Do not edit: it is filled in from the checkpoint. Clear it only if it is stale after replacing the checkpoint by hand.",
    ),
    field(
        "engine.device",
        "runtime",
        "Run on the GPU",
        Kind::Toggle,
        Applies::Launch,
        ALWAYS,
        "On runs the model on each node's GPU. Off runs the slow CPU reference path, which exists to smoke-test a machine without a GPU.",
        "Keep on. Off is hundreds of times slower and only useful for a functional check.",
    ),
    // ---- runtime ----
    field(
        "runtime.max_context_tokens",
        "runtime",
        "Context length",
        whole(1, None, "tokens"),
        Applies::Launch,
        ALWAYS,
        "The longest prompt plus answer one request may use. Every rank reserves cache memory for it, so a larger window leaves room for fewer simultaneous long requests.",
        "The model's full window unless memory is tight. Lower it if long requests wait for memory while others run.",
    ),
    field(
        "runtime.max_concurrency",
        "runtime",
        "Concurrent requests",
        whole(1, Some(32), "requests"),
        Applies::Launch,
        ALWAYS,
        "How many requests the engine runs at the same time. More raise total throughput and slow each single request; requests past the limit wait in a queue.",
        "32 for a shared server. 1 gives a lone user the fastest single stream.",
    ),
    optional(
        "runtime.drafting",
        "runtime",
        "Drafting",
        Kind::Choice { options: DRAFTING },
        Applies::Launch,
        LANES,
        "Whether a small drafter model guesses several tokens ahead for the main model to check in one step. Accepted guesses are free speed; the text is the same either way.",
        "Model default. Turn off only to measure the drafter's effect or to rule it out while debugging.",
    ),
    optional(
        "runtime.lane_memory_mb",
        "runtime",
        "Cache memory per rank",
        whole(1, None, "MiB"),
        Applies::Launch,
        LANES,
        "The memory each rank shares among its requests' caches. Unset, the engine sizes it from what each node has free after loading the model.",
        "Leave unset so it follows the node. Set a number only to reserve memory for something else on the nodes.",
    ),
    optional(
        "runtime.memory_utilization",
        "runtime",
        "Memory ceiling",
        Kind::Number {
            min: Some(0.05),
            max: Some(1.0),
            unit: "of each node",
        },
        Applies::Launch,
        LANES,
        "The share of a node's memory the engine may have in use once every request slot is full. Unset is 0.95.",
        "Leave unset (0.95). Lower it if the nodes start swapping under load; swapping slows generation far more than a smaller cache does.",
    ),
    field(
        "runtime.joint_rounds",
        "runtime",
        "Verify drafts together",
        Kind::Toggle,
        Applies::Launch,
        LANES,
        "On checks every drafting request's guesses in one shared pass over the weights. Off checks them one request after another.",
        "Keep on: one pass reads each weight once for all requests. Off is only for comparing the two.",
    ),
    optional(
        "runtime.prefill_chunk",
        "runtime",
        "Prompt chunk",
        whole(1, Some(65_535), "rows"),
        Applies::Launch,
        LANES,
        "How many prompt tokens are processed per pass. Wider chunks read each weight fewer times per prompt but need more scratch memory. Unset uses the model's own value (4,096 for GLM and Inkling).",
        "Leave unset. Lower it only if a long prompt fails for lack of memory.",
    ),
    // ---- cache ----
    variable(
        "network.env.SPARKFLASH_PREFIX_REUSE_MIN_ROWS",
        "cache",
        "Smallest prefix worth reusing",
        whole(0, None, "tokens"),
        "256",
        DEEPSEEK,
        "The fewest shared tokens a new prompt must have with a cached conversation before it takes that conversation's slot. Below it the slot is kept for a later turn that shares more.",
        "Leave at 256. 0 reuses every match, which lets short unrelated prompts push long conversations out of memory.",
    ),
    variable(
        "network.env.SPARKFLASH_POOL",
        "cache",
        "KV pool address",
        text("host:port"),
        "",
        RANK0,
        "The KV pool server (kvpd) that rank 0 saves conversation states to. With it, a conversation whose state was pushed out of memory resumes from the pool instead of being processed again.",
        "Set it when a pool server is running. Without it the cluster still serves; evicted conversations just start over.",
    ),
    variable(
        "network.env.SPARKFLASH_POOL_SECRET_FILE",
        "cache",
        "Pool secret file",
        path("/path/to/kvpd.secret"),
        "",
        POOL,
        "The file on the lead holding the secret the pool asks for. The secret is proven to the pool and never sent.",
        "Required when the pool was started with a secret. The file must be readable only by the serving account.",
    ),
    variable(
        "network.env.SPARKFLASH_POOL_NAMESPACE",
        "cache",
        "Pool namespace",
        text("production"),
        "",
        POOL,
        "A name for this deployment's states. Servers under different namespaces never see each other's states in the same pool.",
        "Leave empty with one deployment. Give test deployments their own name so they cannot resume production conversations.",
    ),
    variable(
        "network.env.SPARKFLASH_POOL_RESUME",
        "cache",
        "Resume from the pool",
        Kind::Choice {
            options: POOL_RESUME,
        },
        "faster",
        POOL,
        "When a prompt takes its state back from the pool rather than being processed again.",
        "When faster. Always only helps to test the pool itself.",
    ),
    variable(
        "network.env.SPARKFLASH_POOL_USES",
        "cache",
        "Pool uses",
        text("resume,record,spill,fork"),
        "resume,record,spill,fork",
        POOL,
        "What the pool is used for, comma separated: record (save a state when its request ends), spill (save a state before its slot is taken), resume (fetch a state back), fork (branch a saved state).",
        "Leave unset for all four. Remove a use only to isolate a problem with it.",
    ),
    variable(
        "network.env.SPARKFLASH_POOL_PAGES",
        "cache",
        "Pool page cap",
        whole(1, None, "pages"),
        "",
        POOL,
        "The most pages this server may keep on the pool's drive. Unset, the pool's own budget is the only limit.",
        "Leave unset unless several deployments share one pool and need fixed shares.",
    ),
    variable(
        "network.env.SPARKFLASH_POOL_QUEUE_MIB",
        "cache",
        "Pool write queue",
        whole(1, None, "MiB"),
        "1024",
        POOL,
        "How much state may wait in the lead's memory to be sent to the pool. A state that does not fit is dropped (a later cache miss) rather than making a request wait.",
        "Leave at 1024. Raise it if the pool's record of dropped writes grows on a slow link.",
    ),
    // ---- prefill ----
    switch(
        "network.env.SPARKFLASH_WARMUP",
        "prefill",
        "Warm up before serving",
        "on",
        "1",
        "0",
        DEVICE,
        "On runs one short pass through the model before the API opens, so the first real request does not pay the one-time setup.",
        "Keep on. Off starts a little sooner and makes the first request slow.",
    ),
    switch(
        "network.env.SPARKFLASH_PREFILL_EXACT",
        "prefill",
        "Exact prompt path",
        "off",
        "1",
        "0",
        DEEPSEEK,
        "On processes every prompt one token at a time on the reference path, so output is bit-identical to a single-stream reference. Long prompts become much slower.",
        "Keep off. Turn on only to check the fast path's output against the reference.",
    ),
    switch(
        "network.env.SPARKFLASH_PREFILL_ROW_INVARIANT",
        "prefill",
        "Row-invariant chunks",
        "off",
        "1",
        "0",
        DEEPSEEK,
        "On makes a prompt processed in bulk produce the same bits as one processed step by step, so a resumed prompt matches a whole one exactly. Only some model layouts support it; the others refuse to start.",
        "Keep off unless you need resumed and whole prompts to match bit for bit.",
    ),
    switch(
        "network.env.SPARKFLASH_PREFILL_DECODER_SKIP",
        "prefill",
        "Skip late layers on early rows",
        "on",
        "1",
        "0",
        DEEPSEEK,
        "On runs only the first 21 layers over all but the last 2,541 tokens of a prompt; those layers hold every cache the later ones read. Off runs every layer over every token.",
        "Keep on: long prompts are much faster and the output is the same. Off is for comparison.",
    ),
    switch(
        "network.env.SPARKFLASH_PREFILL_MOE_MERGE",
        "prefill",
        "Merge experts across prompts",
        "on",
        "1",
        "0",
        DEEPSEEK,
        "On runs the experts of several prompts being processed at once together. Off runs each prompt's experts separately.",
        "Keep on. Off is slower and only for comparison.",
    ),
    switch(
        "network.env.SPARKFLASH_INDEX_PACK_APPEND",
        "prefill",
        "Append to the key index",
        "on",
        "1",
        "0",
        DEEPSEEK,
        "On adds only each chunk's new groups to the packed key history. Off re-packs the whole history every chunk.",
        "Keep on: same text, less memory traffic. Off is the comparison arm.",
    ),
    switch(
        "network.env.SPARKFLASH_INDEX_PACK_DEDUPE",
        "prefill",
        "Skip repeated index packs",
        "off",
        "1",
        "0",
        DEEPSEEK,
        "On skips the four repeated packs of the key history inside one chunk pass: about a fifth of the pack traffic at 8k tokens and under 1% at 60k.",
        "Optional. It helps short and medium prompts slightly and has not been made the default.",
    ),
    switch(
        "network.env.SPARKFLASH_ENGRAM_DIRECT",
        "prefill",
        "Read Engram tables directly",
        "on",
        "on",
        "off",
        DEEPSEEK,
        "On reads the model's 200 GB of lookup tables straight from disk, bypassing the page cache. Off reads through the page cache, which fills each node's memory and makes the kernel reclaim while generating.",
        "Keep on. Turn off only for a disk that cannot do direct reads; expect slower generation under memory pressure.",
    ),
    switch(
        "network.env.SPARKFLASH_ENGRAM_SHARD",
        "prefill",
        "Share Engram reads across ranks",
        "on",
        "on",
        "off",
        DEEPSEEK,
        "On has each rank read a quarter of a prompt chunk's table lookups and exchange them on the GPU. Off has every rank read all of them.",
        "Keep on: about 4% faster at 32k-token prompts, same output.",
    ),
    switch(
        "network.env.SPARKFLASH_ENGRAM_DEDUPE",
        "prefill",
        "Read repeated lookups once",
        "on",
        "1",
        "0",
        DEEPSEEK,
        "On reads a table entry once when several rows look it up and copies it to the rest. Bit-identical either way.",
        "Keep on. Off is only for measuring it.",
    ),
    // ---- decode ----
    switch(
        "network.env.SPARKFLASH_DECODE_MMA",
        "decode",
        "Tensor-core generation",
        "on",
        "on",
        "off",
        DEVICE,
        "On runs generation's large matrix products on the GPU's tensor cores. Off uses the plain CUDA cores.",
        "Keep on: about 5% faster with several requests on DeepSeek. Off returns to the older arithmetic, so compare output quality before relying on it.",
    ),
    switch(
        "network.env.SPARKFLASH_MOE_DEDUP",
        "decode",
        "Run each expert once",
        "on",
        "1",
        "0",
        DEEPSEEK,
        "On runs each distinct expert once for all the rows routed to it. Off runs it once per row. Same bits either way.",
        "Keep on: faster with several requests. Off is for comparison.",
    ),
    switch(
        "network.env.SPARKFLASH_MOE_PLAN_INCTA",
        "decode",
        "Rebuild the expert plan per block",
        "off",
        "1",
        "0",
        DEEPSEEK,
        "On rebuilds the experts' grouping in every block instead of once per stage. The plan is the same bytes either way.",
        "Keep off: on is slower at 16 requests and exists as a comparison arm.",
    ),
    variable(
        "network.env.SPARKFLASH_TWO_SHOT_ROWS",
        "decode",
        "Two-shot exchange from",
        whole(0, None, "rows"),
        "16",
        DEVICE,
        "The fewest rows in a step at which the ranks sum their results in two smaller exchanges instead of one large one. 0 never uses two.",
        "Leave at 16, where the two-shot exchange starts to win on this network.",
    ),
    variable(
        "network.env.SPARKFLASH_SPEC_BATCH_COST",
        "decode",
        "Step cost model",
        text("a0,a1,b0,b1[,seq_ms]"),
        "",
        DEEPSEEK,
        "Four or five numbers pricing a shared step for the drafting-depth policy: a0 + a1 x rows up to 16 rows, b0 + b1 x rows beyond, plus an optional cost per request. Unset uses the built-in flat price.",
        "Leave unset unless you have fitted these numbers on this cluster. Anything but four or five non-negative numbers refuses to start.",
    ),
    variable(
        "network.env.SPARKFLASH_SPEC_ROW_MS",
        "decode",
        "Verified row price",
        Kind::Number {
            min: Some(0.0),
            max: None,
            unit: "ms",
        },
        "4",
        TUNED_COST,
        "What the drafting-depth policy assumes one extra verified row costs. It trades deeper drafts against step time.",
        "Leave unset (4 ms). The measured comparison at one request was neutral; this is an instrument, not a tuning knob.",
    ),
    // ---- cluster ----
    field(
        "cluster.nodes",
        "cluster",
        "Nodes",
        Kind::Nodes,
        Applies::Launch,
        ALWAYS,
        "The machines that serve, in rank order: the name the lead reaches each by over SSH, the address its fast link uses, and whether it is the lead itself.",
        "Use Discover on the Cluster page to fill this in. Rank 0 should be the lead: it serves the API.",
    ),
    field(
        "cluster.http_bind",
        "cluster",
        "Serving address",
        text("0.0.0.0:8000"),
        Applies::Launch,
        ALWAYS,
        "The address rank 0's API listens on. The console's gateway forwards to it.",
        "Keep 0.0.0.0:8000 with a serving key set, so only the gateway is answered. Without a key, anyone who reaches this port can use the model without a token.",
    ),
    field(
        "cluster.base_port",
        "cluster",
        "First rank port",
        whole(1024, Some(65_500), ""),
        Applies::Launch,
        GROUP,
        "The first port the ranks talk to each other on; rank N uses this port plus N.",
        "Keep 29601 unless something else on the nodes uses those ports.",
    ),
    field(
        "cluster.ssh_user",
        "cluster",
        "SSH account",
        text("spark"),
        Applies::Launch,
        GROUP,
        "The account the lead logs in to the other nodes with. Empty uses the account the agent runs as.",
        "The same account on every node, with key-based login already working. The agent never types a password.",
    ),
    field(
        "cluster.ssh_options",
        "cluster",
        "SSH options",
        Kind::List { item: "option" },
        Applies::Launch,
        GROUP,
        "Extra arguments passed to every ssh command, one argument per entry.",
        "Keep BatchMode=yes, so a node that would ask for a password is reported as unreachable instead of hanging a launch.",
    ),
    // ---- network ----
    field(
        "network.nccl_ib_hca",
        "network",
        "RDMA device",
        text("rocep1s0f1"),
        Applies::Launch,
        GROUP,
        "The RoCE device the ranks exchange activations over (NCCL_IB_HCA). Empty lets NCCL choose.",
        "Use the value the Cluster page's setup check reports. A wrong device falls back to a slow link or fails at launch.",
    ),
    field(
        "network.nccl_socket_ifname",
        "network",
        "Network interface",
        text("enp1s0f1np1"),
        Applies::Launch,
        GROUP,
        "The network interface that carries the RDMA device (NCCL_SOCKET_IFNAME). Empty lets NCCL choose.",
        "Use the value the Cluster page's setup check reports.",
    ),
    optional(
        "network.nccl_ib_gid_index",
        "network",
        "RoCE GID index",
        whole(0, Some(255), ""),
        Applies::Launch,
        GROUP,
        "Which address entry of the RDMA device the ranks use (NCCL_IB_GID_INDEX). It must be the entry holding each node's fast-link IPv4 address.",
        "Use the value the Cluster page's setup check reports; 3 is common, but it differs between nodes' rails.",
    ),
    field(
        "network.env",
        "advanced",
        "Other variables",
        Kind::Map { key: "variable" },
        Applies::Launch,
        ALWAYS,
        "Environment variables given to the launcher. The switches on this page are stored here too; this list is for the ones without a control of their own.",
        "Leave empty unless a document or a developer names a variable. The launcher hands the ranks on other nodes only the names it knows; a misspelt name does nothing.",
    ),
    // ---- paths ----
    field(
        "paths.repo_root",
        "paths",
        "Checkout",
        path("~/sparkflash"),
        Applies::Launch,
        ALWAYS,
        "The directory of the SparkFlash checkout, the same path on every node. Relative paths below are resolved inside it.",
        "The directory the binary was built in on the lead.",
    ),
    field(
        "paths.binary",
        "paths",
        "Server binary",
        path("target/release/sparkflash"),
        Applies::Launch,
        ALWAYS,
        "The server program every rank runs. Every node must hold the same build; the Cluster page compares their checksums.",
        "Keep the default and use the Cluster page's Sync to copy a new build to the other nodes.",
    ),
    field(
        "paths.serve_script",
        "paths",
        "Launcher script",
        path("scripts/serve-four-node.sh"),
        Applies::Launch,
        GROUP,
        "The script that starts and stops one process per node.",
        "Keep the default. A custom launcher must accept the same launch, stop and status commands.",
    ),
    field(
        "paths.nccl_lib",
        "paths",
        "NCCL library",
        path("target/deps/nccl"),
        Applies::Launch,
        GROUP,
        "The directory holding libnccl.so.2 (scripts/fetch-nccl.sh fills the default). Empty uses a system-wide NCCL.",
        "Keep the default unless NCCL is installed system-wide.",
    ),
    field(
        "paths.log_root",
        "paths",
        "Log directory",
        path("target/serve-tp4"),
        Applies::Launch,
        ALWAYS,
        "Where each rank writes its log, one folder per launch.",
        "Keep it on a disk that survives a reboot if you want logs from a crash; /tmp does not.",
    ),
    // ---- web (the agent) ----
    field(
        "web.bind",
        "web",
        "Agent address",
        text("0.0.0.0:8790"),
        Applies::Restart,
        ALWAYS,
        "The address the lead's control listener answers the console on.",
        "Bind it to the address of the link to the console's machine, not to every interface, when the lead has more than one network.",
    ),
    field(
        "web.agent_secret_file",
        "web",
        "Agent secret file",
        path("agent.secret"),
        Applies::Live,
        ALWAYS,
        "The file holding the secret the console presents with every call. With it set, the lead answers only the console; without it, anyone on the network can launch and stop the cluster.",
        "Always set it. Clearing it from here locks the console out until the same change is made by hand on the lead.",
    ),
    field(
        "web.serve_key_file",
        "web",
        "Serving key file",
        path("serve.key"),
        Applies::Launch,
        ALWAYS,
        "The file holding the API key rank 0 is started with. With it set, the serving node answers only callers presenting the key, which is the console's gateway, so every request is checked against a token and recorded.",
        "Always set it, to the same key as the console's gateway. Without it the serving port bypasses tokens and usage records.",
    ),
    field(
        "web.serve_url",
        "web",
        "Serving node URL",
        text("http://127.0.0.1:8000"),
        Applies::Live,
        ALWAYS,
        "Where the lead reads rank 0's health and counters, as seen from the lead itself.",
        "http://127.0.0.1 with the serving address's port, since rank 0 runs on the lead.",
    ),
    field(
        "web.allowed_hosts",
        "web",
        "Extra host names",
        Kind::List { item: "host name" },
        Applies::Live,
        ALWAYS,
        "Host names the listener answers to besides an IP address, localhost and the lead's own name. Any other name is refused, so a web page cannot point its own name at the lead.",
        "Leave empty unless the console reaches the lead through a name of your own.",
    ),
    field(
        "web.advertise",
        "web",
        "Announce on the network",
        Kind::Toggle,
        Applies::Restart,
        ALWAYS,
        "On announces the lead over mDNS (_sparkflash._tcp) so other Sparks' discovery finds it.",
        "Keep on in a lab with several Sparks. Turn off on a network where you do not want the lead announced.",
    ),
    field(
        "web.discovery_timeout_secs",
        "web",
        "Discovery wait",
        whole(1, Some(60), "seconds"),
        Applies::Live,
        ALWAYS,
        "How long a Discover on the Cluster page listens for other Sparks' announcements before listing what it found.",
        "3 seconds. Raise it if nodes on a slow network are missed.",
    ),
    field(
        "web.ssh_timeout_secs",
        "web",
        "SSH check timeout",
        whole(1, Some(120), "seconds"),
        Applies::Live,
        ALWAYS,
        "How long one SSH check of a node may take before the node is reported as unreachable.",
        "5 seconds. A healthy node on the same network answers in well under one.",
    ),
    // ---- stats ----
    field(
        "stats.sample_interval_secs",
        "stats",
        "Sample every",
        whole(1, Some(300), "seconds"),
        Applies::Restart,
        ALWAYS,
        "How often the lead reads rank 0's counters for its own short history (the live charts on the Cluster page).",
        "2 seconds. The reads are cheap; a longer interval only makes the live charts coarser.",
    ),
    field(
        "stats.retention_secs",
        "stats",
        "Keep for",
        whole(60, None, "seconds"),
        Applies::Restart,
        ALWAYS,
        "How much of that history the lead keeps in memory. Long-term history is the console's, in its database.",
        "One day (86,400). The console's database holds anything older.",
    ),
    field(
        "stats.persist_path",
        "stats",
        "Snapshot file",
        path("target/web/stats.json"),
        Applies::Restart,
        ALWAYS,
        "Where the lead saves its history while the cluster is idle, so a restart of the agent does not empty the live charts.",
        "Keep the default.",
    ),
    field(
        "stats.flush_interval_secs",
        "stats",
        "Save at most every",
        whole(1, None, "seconds"),
        Applies::Restart,
        ALWAYS,
        "The shortest time between two saves of the snapshot. It is only written while no request is running, so it never competes with generation for the disk.",
        "60 seconds.",
    ),
];

/// The cluster configuration's settings, as the console draws them.
pub const SCHEMA: Schema = Schema {
    sections: SECTIONS,
    settings: SETTINGS,
    facts: FACTS,
};

#[cfg(test)]
mod tests {
    use super::*;
    use sparkflash_settings::{check, relevant};

    fn document(config: &SparkConfig) -> serde_json::Value {
        serde_json::to_value(config).expect("the configuration is JSON")
    }

    #[test]
    fn every_setting_has_a_control_a_tooltip_and_a_recommendation() {
        let problems = check(&SCHEMA, &document(&SparkConfig::default()));
        assert!(problems.is_empty(), "{problems:#?}");
    }

    #[test]
    fn every_switch_says_which_way_to_leave_it() {
        for setting in SETTINGS {
            if setting.kind == Kind::Toggle {
                let advice = setting.advice.to_ascii_lowercase();
                assert!(
                    ["keep on", "keep off", "always", "optional", "turn o"]
                        .iter()
                        .any(|word| advice.contains(word)),
                    "{}: the recommendation does not say on or off: {}",
                    setting.path,
                    setting.advice
                );
            }
            if let Some(variable) = setting.variable {
                assert!(setting.path.starts_with("network.env."), "{}", setting.path);
                if setting.kind == Kind::Toggle {
                    assert!(matches!(variable.unset, "on" | "off"), "{}", setting.path);
                    assert_ne!(variable.on, variable.off, "{}", setting.path);
                }
            }
        }
    }

    #[test]
    fn a_setting_is_hidden_when_it_does_not_apply() {
        let config = SparkConfig::default();
        let document = document(&config);
        let shown = |path: &str, facts: &[&str]| {
            let setting = SETTINGS
                .iter()
                .find(|setting| setting.path == path)
                .expect(path);
            relevant(setting, &document, facts)
        };
        // The pool's own settings wait for a pool address.
        assert!(shown("network.env.SPARKFLASH_POOL", &["rank0_local"]));
        assert!(!shown(
            "network.env.SPARKFLASH_POOL_NAMESPACE",
            &["rank0_local"]
        ));
        // A lane group's knobs are not a scheduler model's.
        assert!(!shown("runtime.drafting", &["deepseek"]));
        assert!(shown("runtime.drafting", &["lane_group"]));
        // One process on the lead has no fabric.
        assert!(!shown("network.nccl_ib_hca", &["solo"]));
        // The cache directory is looked in only when no checkpoint directory is given.
        assert!(shown("model.hub_cache", &[]));
    }

    #[test]
    fn the_default_plan_reports_its_facts() {
        let facts = facts(&SparkConfig::default());
        assert!(facts.contains(&"rank0_local"), "{facts:?}");
        assert!(facts.contains(&"deepseek"), "{facts:?}");
        assert!(!facts.contains(&"solo"), "{facts:?}");
    }
}
