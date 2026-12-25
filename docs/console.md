# Console and token gateway

`sparkflash-console` is the web interface for a serving group, and the door its callers come
through. It is one process with two listeners:

- the **gateway**, which checks an API token on every call, passes the call to rank 0 and records
  what it used;
- the **console**, a web page over the same records: usage, cache hits, tokens, users, settings,
  alerts and the cluster itself.

Both keep their state in PostgreSQL. The process is meant for the machine that already runs the KV
pool and its database, not for a serving node: it holds no GPU, loads no weights, and a restart of
it loses nothing.

```
 callers ──► gateway :8000 ──────────────► rank 0 :8001      (serving key)
              │   console :8790 ─────────► lead agent :8790  (agent secret)
              ▼        │ └───────────────► KV pool :7424     (pool secret, read-only)
          PostgreSQL ◄─┘
```

The lead keeps its control plane ([web.md](web.md)), now as an **agent**: it serves no page of its
own and answers only the console. The console never signs in to a node; every cluster action is a
call to the agent, which runs it as it always has.

## Running it

```bash
cargo build --release -p sparkflash-console
target/release/sparkflash-console init  --config console.toml   # every setting, at its default
target/release/sparkflash-console serve --config console.toml
```

`serve` applies the database migrations it carries, then listens. On a database with no users it
creates an administrator named `admin` and writes that user's token to
`console.bootstrap_token_file` (readable by its owner only). Paste the token into the sign-in
page, create your own users and tokens, then revoke the first one and delete the file.

The database is an ordinary PostgreSQL role and database:

```sql
create role sparkflash login password '…';
create database sparkflash owner sparkflash;
```

Put the password in a file only the console's account can read and name it in
`database.password_file`. Every secret is read from a file like that; none is ever written in the
configuration, shown in the page or returned by the API. A secret file that is empty, or that
other accounts can read, is refused with the `chmod 600` that fixes it, and an alert says which
file. The lead reads its own secret files by the same rule.

An administrator who has lost every token runs, on the console's own machine:

```bash
sparkflash-console recover --config console.toml --user admin
```

It leaves a new token in the bootstrap file and notes the recovery in the audit log.

### Putting the gateway in front of rank 0

The gateway takes the port callers already use, and rank 0 moves behind it:

1. On the lead, write a serving key and an agent secret to two owner-only files and name them in
   `sparkflash.toml`:

   ```toml
   [web]
   agent_secret_file = "/etc/sparkflash/agent.secret"
   serve_key_file    = "/etc/sparkflash/serve.key"
   ```

   With `agent_secret_file` set, every `/api/` route of the lead's listener needs the secret
   (header `x-sparkflash-agent-secret`) and its built-in page is off. With `serve_key_file` set, a
   launch hands the key to rank 0, which then answers only callers that present it.
2. Copy both files to the console's machine and name them in `console.toml`
   (`agent.secret_file`, `gateway.upstream_key_file`), with `agent.url` and `gateway.upstream`
   pointing at the lead, for example `http://192.0.2.10:8790` and `http://192.0.2.10:8000`.
3. Point callers at the gateway's address and give each a token.

Until the serving key is in place the console raises the alert *Serving node answers without a
key*: the tokens then guard the gateway but not the node behind it.

## Signing in

The console has no passwords. A person signs in by pasting a token whose scope is **Full**; the
browser then holds an `HttpOnly`, `SameSite=Strict` session cookie for `console.session_hours`.
A token of scope **Inference** can call the model and cannot sign in.

Two roles:

| Role | Sees | May change |
| :-- | :-- | :-- |
| Member | their own calls, tokens and usage; the cache and playground pages | their own tokens, when `limits.members_manage_tokens` is on |
| Administrator | everything | users, every token, settings, the cluster |

## Tokens

A token is `sf_` and 43 characters. The console stores a fingerprint of it, never the token, so
it is shown once, when it is made or rotated, with a ready command to try it. A user may hold
several (`limits.max_tokens_per_user`), and each carries its own:

- scope (Inference or Full) and optional expiry;
- calls a minute, and tokens a day and a month;
- list of models it may ask for, matched like the serving node's model names (the served id, its
  last path segment, a `model[1m]` suffix and configured aliases);
- note, and usage: today, this month, all time, last use and where from.

A revocation, a rotation or a changed limit takes effect at once: the gateway remembers a token
it has checked for fifteen seconds, and every such change empties that memory. Disabling a user
refuses every token they hold without revoking any.

The gateway reads the token from `Authorization: Bearer …` or `x-api-key`, so OpenAI- and
Anthropic-style clients work unchanged with the gateway's address as their base URL. Refusals
keep the dialect's error shape:

| Status | When |
| :-- | :-- |
| 401 | no token, one the console does not know, or one that is revoked or expired |
| 403 | a disabled user, a model the token may not ask for, or an operator route (`/metrics`, `/v1/cluster/stats`, `/v1/admin/…`) without an administrator's token |
| 429 | over a limit, with `Retry-After` |
| 503 | the database cannot be asked whether the token is good |

`/health` and `/readyz` are answered without a token.

## What is recorded

One row per call, written off the request path so a slow database never slows a reply:

| Field | From |
| :-- | :-- |
| token, user, source (API or playground), endpoint, model, stream | the request |
| status, error text | the reply |
| prompt, reply, reasoning and image tokens | the reply's `usage` |
| cached prompt tokens, split into **lane memory**, **pool** and **drive** | `usage.prompt_tokens_details` |
| draft tokens kept and dropped | `usage.completion_tokens_details` |
| time to first token, total time, decode and prefill speed | measured at the gateway and read from the reply's timing block |
| bytes in and out, caller address | the connection (`gateway.record_client_ip` turns the address off) |

The three cache figures answer different questions. *Lane memory* is a prompt prefix a serving
lane still held. *Pool* is a prefix the lane had dropped and the KV pool gave back. *Drive* is a
prefix read back from a node's own drive tier. What is left was computed. A serving build older
than this split reports only the total; the page then shows the total and says the split is not
reported, rather than drawing zeros.

Refused calls are recorded too (`gateway.record_refused`), with the reason, so a misconfigured
client or a guessing one is visible. At most sixty a minute are kept, so a flood of bad calls
cannot fill the table.

Two more series are sampled on a timer: the pool's own counters (fill, reads answered from memory
and from its drive, reads it could not answer, evictions) and the cluster's readings from the
agent. Each kind of record has its own retention (`telemetry.*_retention_days`); an hourly sweep
deletes what is older.

If the database stops taking rows, the gateway keeps serving, holds a bounded queue, counts what
it has to drop and raises *Call records lost*.

## Pages

- **Overview**: calls, tokens, share of prompt served from cache, time to first token, decode
  speed and failures, each against the period before; charts over the chosen range; the busiest
  tokens, models and people.
- **Requests**: every call, newest first, filtered by outcome, model, token or user; a row opens
  the whole record. Exports the filtered range as CSV.
- **Cache**: where prompt tokens came from, over time and in total, and the pool server's fill
  and reads.
- **Playground**: a chat against the served model through the gateway, with the reasoning and the
  usage of each reply. Its calls are recorded as the signed-in user's.
- **API tokens** and **Users**: a row opens its usage and its actions.
- **Cluster**: the group's state, ranks and speeds, the launcher actions and their logs.
- **Models**: the lead's cached models and the Hub search, with each model's fit.
- **Settings**, **Alerts**, **Audit log**.

Every chart has a table view, and every figure that is a judgement (a share, a median) has a
tooltip saying how it is counted.

## Settings

Every setting of both processes is edited in the page: the console's own under **Console and
gateway**, the lead's `sparkflash.toml` under **Cluster**. Both forms are drawn from a schema the
process itself publishes ([`sparkflash-settings`](../crates/sparkflash-settings)), so a setting
cannot exist without a place in the page. For each setting the schema gives:

- a label, a help text that says what the thing is, and advice on what to set it to;
- when it applies: at once, at the next restart of the process, or at the next launch;
- the condition under which it matters.

A setting whose condition does not hold is not drawn; the section says how many are hidden and
why (for example the pool's options while no pool address is set, or the fast-network options on
a single Spark). Searching finds hidden settings as well and names what would reveal them.

A save is validated as a whole and written atomically. A value the process would not accept is
refused with the setting's name; nothing is saved in part. The reply says which changes took
effect and which wait for a restart or a launch. Every save is in the audit log with the names of
what changed.

## Alerts

The console checks on a timer and keeps one open alert per subject until it clears:

| Alert | Means |
| :-- | :-- |
| Serving node down | the gateway's upstream does not answer its health check |
| Lead agent unreachable | cluster pages and actions will fail |
| KV pool unreadable, KV pool nearly full | the pool's counters cannot be read, or its drive budget is above `alerts.pool_full_percent` |
| Many failed calls | more than `alerts.error_rate_percent` of calls failed in the window |
| Token about to expire | within `alerts.expiry_warning_days` |
| Call records lost | the database refused rows and some were dropped |
| A secret file cannot be read | missing, empty, or readable by other accounts |
| Serving node answers without a key | `gateway.upstream_key_file` is empty |

Open alerts show on the overview and count in the sidebar.

## Guards

- Every request that changes something must carry `x-sparkflash-console: 1`; a cross-site form
  cannot send it.
- The `Host` header must be an IP literal, `localhost`, this machine's name or an entry in
  `console.allowed_hosts`; anything else gets 421.
- The page is served with a content security policy that allows no inline script and no outside
  origin; the assets are embedded in the binary.
- Set `console.secure_cookies = true` behind TLS. The console does not terminate TLS itself; put
  it behind a reverse proxy to serve it beyond a trusted network.
- Sign-ins, failed sign-ins, token and user changes, settings saves, exports and cluster actions
  are in the audit log with who, when and from where.

## Testing

```bash
cargo test -p sparkflash-settings -p sparkflash-console
```

The unit tests cover token minting, usage parsing for the three API dialects and for streams,
the rate and budget limits, secret files, the schema's conditions and the configuration's
validation (including that every setting has a control and a tooltip). They need no database. The pages were exercised by hand against a private PostgreSQL, a stand-in model that
speaks the chat API with usage details, and the lead's control plane in agent mode.

The pool's counters are read with the pool's own client, which builds on Linux only; elsewhere
the console runs and reports the pool as unreadable.
