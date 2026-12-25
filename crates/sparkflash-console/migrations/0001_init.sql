-- Copyright (c) 2026 Hunter L. Allen
-- Licensed under the Apache License, Version 2.0.
--
-- The console's first schema: who may call the cluster, what each call used, and what the
-- cluster and the KV pool looked like over time.

create table users (
    id          bigserial primary key,
    name        text        not null unique,
    email       text        not null default '',
    role        text        not null check (role in ('admin', 'member')),
    disabled    boolean     not null default false,
    note        text        not null default '',
    created_at  timestamptz not null default now()
);

-- A token is shown once, when it is made. What is kept is its SHA-256 and the first characters,
-- enough to tell two tokens apart in a list.
create table api_tokens (
    id                  bigserial primary key,
    user_id             bigint      not null references users (id) on delete cascade,
    name                text        not null,
    prefix              text        not null,
    hash                bytea       not null unique,
    scope               text        not null check (scope in ('inference', 'full')),
    note                text        not null default '',
    created_at          timestamptz not null default now(),
    expires_at          timestamptz,
    revoked_at          timestamptz,
    last_used_at        timestamptz,
    last_used_ip        text        not null default '',
    rpm_limit           integer     check (rpm_limit is null or rpm_limit > 0),
    daily_token_limit   bigint      check (daily_token_limit is null or daily_token_limit > 0),
    monthly_token_limit bigint      check (monthly_token_limit is null or monthly_token_limit > 0),
    allowed_models      text[]      not null default '{}'
);
create index api_tokens_user on api_tokens (user_id);

-- A browser's sign-in. The cookie holds a random value; this holds its SHA-256.
create table sessions (
    id          bytea       primary key,
    user_id     bigint      not null references users (id) on delete cascade,
    token_id    bigint      not null references api_tokens (id) on delete cascade,
    created_at  timestamptz not null default now(),
    expires_at  timestamptz not null,
    ip          text        not null default '',
    user_agent  text        not null default ''
);
create index sessions_expiry on sessions (expires_at);

-- One row a call through the gateway. A count the server did not report is null, never zero:
-- zero means it reported none.
create table requests (
    id                  bigserial primary key,
    ts                  timestamptz not null default now(),
    token_id            bigint      references api_tokens (id) on delete set null,
    user_id             bigint      references users (id) on delete set null,
    source              text        not null default 'api' check (source in ('api', 'playground')),
    endpoint            text        not null,
    model               text        not null default '',
    stream              boolean     not null default false,
    status              integer     not null,
    error               text        not null default '',
    prompt_tokens       bigint,
    completion_tokens   bigint,
    cached_tokens       bigint,
    memory_hit_tokens   bigint,
    pool_hit_tokens     bigint,
    drive_hit_tokens    bigint,
    reasoning_tokens    bigint,
    image_tokens        bigint,
    draft_accepted      bigint,
    draft_rejected      bigint,
    ttft_ms             double precision,
    total_ms            double precision not null,
    decode_tps          double precision,
    prefill_tps         double precision,
    request_bytes       bigint      not null default 0,
    response_bytes      bigint      not null default 0,
    client_ip           text        not null default ''
);
create index requests_ts on requests (ts desc);
create index requests_token_ts on requests (token_id, ts desc);
create index requests_user_ts on requests (user_id, ts desc);

-- Daily totals a token and model, kept after the rows above are pruned. Token 0 is a call that
-- carried no known token; the id is not a reference, so a deleted token's totals stay.
create table usage_daily (
    day                 date    not null,
    token_id            bigint  not null,
    user_id             bigint  not null,
    model               text    not null,
    requests            bigint  not null default 0,
    errors              bigint  not null default 0,
    prompt_tokens       bigint  not null default 0,
    completion_tokens   bigint  not null default 0,
    cached_tokens       bigint  not null default 0,
    memory_hit_tokens   bigint  not null default 0,
    pool_hit_tokens     bigint  not null default 0,
    drive_hit_tokens    bigint  not null default 0,
    total_ms            double precision not null default 0,
    primary key (day, token_id, model)
);
create index usage_daily_user on usage_daily (user_id, day);

-- The KV pool's counters since it started, read on an interval.
create table pool_samples (
    ts      timestamptz primary key default now(),
    stat    jsonb       not null
);

-- The serving group as the console saw it, read on an interval.
create table cluster_samples (
    ts      timestamptz primary key default now(),
    data    jsonb       not null
);

-- Who changed what in the console.
create table audit_log (
    id          bigserial primary key,
    ts          timestamptz not null default now(),
    user_id     bigint,
    user_name   text        not null default '',
    action      text        not null,
    target      text        not null default '',
    detail      jsonb       not null default '{}',
    ip          text        not null default ''
);
create index audit_ts on audit_log (ts desc);

-- Something wrong the console noticed. One open row a kind and subject; it closes when the
-- condition clears.
create table alerts (
    id          bigserial primary key,
    kind        text        not null,
    subject     text        not null default '',
    severity    text        not null check (severity in ('info', 'warning', 'critical')),
    message     text        not null,
    first_seen  timestamptz not null default now(),
    last_seen   timestamptz not null default now(),
    resolved_at timestamptz
);
create unique index alerts_open on alerts (kind, subject) where resolved_at is null;
create index alerts_seen on alerts (last_seen desc);
