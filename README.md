# khonliang-bus-lib

Importable agent SDK for the khonliang bus.

Use this library from agent/app repos that need to register with
`khonliang-bus`, expose skills, handle requests, publish/subscribe to topics,
or test agent behavior without booting the full bus service.

## What Belongs Here

- `BaseAgent` for agents that connect to the bus via `BusConnector`.
- `Skill` and `Collaboration` registration descriptors.
- Skill registry contracts for capability ownership, runtime profile, execution
  shape, and output contracts.
- `@handler` for mapping agent methods to bus request operations.
- `BusClient` for low-level bus HTTP/WebSocket operations.
- `BusConnector` for registration, request handling, and heartbeat plumbing.
- `AgentTestHarness` for unit-testing agents without a running bus.
- `khonliang_bus.codec`: opt-in TOON (spec 4.4) payload codec with a
  `{"format": "json"|"toon", "data": ...}` envelope; JSON stays the default.
  Install the `toon` extra (`pip install "khonliang-bus-lib[toon]"`).
- `StoreClient` for typed calls to `store-primary` artifact skills.
- `khonliang_bus.docindex` for pure document-index codecs.

## What Does Not Belong Here

- Bus server routes, database schema, sessions, or flow execution live in
  `khonliang-bus`. Artifact storage and lifecycle policy live in `khonliang-store`.
- Domain behavior such as researcher paper ingestion or developer FR lifecycle.
  Those live in their app/agent repos.
- Bus-side MCP adapter tool generation. The Claude-facing adapter lives in
  `khonliang-bus`. This library includes an optional `from_mcp` migration
  bridge for wrapping existing FastMCP tools as bus agent handlers while a repo
  moves onto native `@handler` methods.

## Typical Consumer

```python
from khonliang_bus import BaseAgent, Skill, handler


class ExampleAgent(BaseAgent):
    agent_id = "example-primary"
    agent_type = "example"

    def register_skills(self):
        return [
            Skill(
                name="ping",
                description="Return a ping response.",
                parameters={"type": "object", "properties": {}},
            )
        ]

    @handler("ping")
    async def ping(self, args):
        return {"result": "pong"}
```

The bus service starts or discovers the agent, the agent registers its skills,
and the bus MCP adapter exposes those skills to Claude.

Handlers can run concurrently and finish out of order. An agent accepts up to
eight simultaneous handlers by default; override `BaseAgent.max_concurrent_requests`
on the subclass to tune the limit. Set it to `1` for handlers that must not
overlap. Protocol pings are answered even while requests wait for a slot.

## Request Origin

Inside a handler, `current_request()` returns the bus-assigned trace ID,
session ID, origin, and principal. These values are isolated between concurrent
handlers and available inside `asyncio.to_thread()`. `run_in_executor()` and
raw threads do not copy the context. Use `asyncio.to_thread()` or explicitly
propagate it with `contextvars.copy_context().run(...)` before checking trust
or making a nested bus call. Without context, `current_request()` returns
`None`, `current_origin()` returns `"unknown"`, and `origin_is_trusted()`
returns `False`. Only `agent` and `operator` origins can receive private content.
Origin and principal are accepted only from the bus WebSocket. HTTP callbacks
retain trace and session IDs, but always see origin `"unknown"` and no principal,
regardless of the request body. Outbound bus calls made from a callback do not
include the agent's origin bearer, so downstream requests remain untrusted.
That suppression depends on the request context: `run_in_executor()` and raw
threads bypass it unless you explicitly propagate the context.

`BaseAgent.request()`, `request_typed()`, and `StoreClient(agent)` pass along
the current trace as `parent_trace_id` so a nested call cannot gain trust by
going through an agent. Do not populate `origin` yourself. The bus determines
it from the credential and the verified parent trace.

## Authenticated edge transports

Use the SDK's HTTP factories for direct requests, including readiness. The
same `edge=` configuration also works with `BusClient`, `BaseAgent`,
`BusConnector`, and `ws_connect`; `StoreClient(agent)` uses its agent's edge.
Pass relative request paths to the factories' clients:

```python
from khonliang_bus import bus_request_fields
from khonliang_bus.discovery import async_http_client, http_client
from khonliang_bus.edge import EdgeConfig, file_credential_provider

edge = EdgeConfig(
    credential_provider=file_credential_provider(origin_credential_path),
    mode="enforce",
)

with http_client(bus_url, timeout=5, edge=edge) as http:
    http.get("/v1/health").raise_for_status()

async with async_http_client(bus_url, timeout=35, edge=edge) as http:
    response = await http.post(
        "/v1/request",
        json={
            "agent_id": "store-primary",
            "operation": "artifact_list",
            "args": {},
            **bus_request_fields(),
        },
    )
    response.raise_for_status()
```

`GET /v1/health` uses the caller's bus credential, **not** the lifecycle
credential. Don't use the public root URL as a readiness check. Use separate
lifecycle clients (`lifecycle=True`) and a provider scoped to that audience
(`file_credential_provider(lifecycle_credential_path, audience="lifecycle")`)
for install, removal, start, stop, and restart. The provider can also be a
synchronous callable accepting an `EdgeRequest` (`bus_url`, `method`, `path`,
`audience`), returning a bare bearer token or `None`. `method` is `GET` for
a WebSocket upgrade. Choose credentials by the approved endpoint, route and
audience, not by untrusted request data. File-based providers reload on each
request and WebSocket handshake. Use permission-restricted regular files
mounted by the service manager, not tokens embedded in URLs, command lines,
or config. The file provider accepts `0600` and `0640` files up to 4 KiB, but
rejects group-writable files or files that grant any permissions to others.
Use HTTPS for remote bus traffic; `unix://` keeps traffic on a local socket.

A configured provider never falls back to another credential or sends an
anonymous request if its credential is unavailable. HTTP/WS rejections for
invalid or wrong-purpose credentials raise `EdgeAuthError` with an HTTP
`status_code` where available. These clients do not follow redirects or use
ambient proxies. Do not replace their HTTPX authentication or event hooks.

Without an explicit provider, existing callers still use
`KHONLIANG_BUS_ORIGIN_TOKEN`, then `KHONLIANG_BUS_ORIGIN_TOKEN_FILE` for bus
routes; they never use lifecycle credentials for those routes. The injected
origin token is cached in-process and scrubbed from the environment on first
use; the origin token file is reloaded on replacement. The default
`KHONLIANG_EDGE_MODE=warn` logs a missing implicit credential once per process
and route class, and permits the request if no credential file was configured.
If `KHONLIANG_BUS_ORIGIN_TOKEN_FILE` was set but cannot be read, `warn` and
`enforce` reject before dialing; `off` restores legacy behavior (warn about
the file and send no header). Set `KHONLIANG_EDGE_MODE=enforce` to require a
credential for all requests. None of these modes bypass server enforcement.
Direct callbacks
never borrow the agent's bus credential and cannot make anonymous calls
with a configured provider or in enforce mode.

## Learnings (optional)

Declare `model_map = {"planner": "qwen-32b"}` on your agent to receive learned
rules for that role and model. Leave `model_map` empty to opt out. Keep
`model_map` fixed after `start()` because models are captured at registration.
Call `self.learnings_prompt("planner")` when building the role's system prompt
and prepend the returned block if it isn't empty.

The bus returns rules at registration. With `learning_update` push support,
the bus also pushes updates over the WebSocket without a restart. Override
`inject_learnings(role, rules)` if your agent needs to react to changes. Live
updates call it with the full merged list built from `self.learnings`, so
call `super()` to maintain that store and keep the prompt helper working.
An empty list clears the role's rules.

While connected over WebSocket, use
`await self.save_learning("planner", "Check the inputs before planning")` to
submit a rule to the bus. You can also pass `confidence` and `context`. The
local rules change when the bus pushes an update, not when you submit the rule.

## Store Skills

Wrap an agent's existing async request transport:

```python
from khonliang_bus import StoreClient, StoreNotFound

store = StoreClient(agent, timeout=15)
created = await store.artifact_create(
    kind="note", title="Research note", content="Exact source text",
    producer=agent.agent_id,
)
try:
    view = await store.artifact_get(created["id"], max_chars=1000)
except StoreNotFound:
    view = None
```

Methods mirror the registered skill names and return typed, unwrapped results.
Exceptions are `StoreNotFound`, `StoreConflict`, `StoreCapacity`, `StoreInvalid`,
`StoreHeld`, or `StoreUnavailable` (including transport failures and timeouts).
Bounded reads can set `truncated`; do not treat those as complete content.

Pass `hold={"holder": "...", "reason": "..."}` to `artifact_create` or
`artifact_commit` to register a hold atomically with the write.

To index Markdown or plain text at creation, pass a `document` with `project`,
`owner`, `title`, and `media_type` (`text/markdown` or `text/plain`). The result
includes `document_id` and `version_id` alongside the raw artifact metadata.
Use `artifact_grep(mode="indexed", query=..., project=..., budget_chars=...)`
for ranked section handles and snippets. Use `artifact_excerpt` with
`mode="outline"` to browse headings, `mode="section"` to read a section by
`path` or `body_hash`, and `mode="cite"` with a pinned `version_id`, section
selector, and `QuoteAnchor` to verify exact text. If an outline or section
returns a cursor, continue against the returned version. Citation failures and
insufficient budgets are exposed as `StoreAmbiguous`, `StoreStaleAnchor`, and
`StoreBudget`; search snippets are not verified quotes.

The client does not automatically retry, and an unavailable response does not
prove a write failed. Create and reserve send operation idempotency keys, not
client-minted artifact IDs. If the caller needs to reconcile an ambiguous write,
supply and retain an `idempotency_key` and reuse it with the same arguments.
Use reserve/commit for async results. The legacy `artifact_create(id=...)`
argument remains available for preexisting callers; new producers should not
generate artifact IDs. Maintenance defaults to report-only. Operator import
requires the configured Store import secret as bytes; the client sends only a
timestamp, nonce and batch signature alongside the import arguments.

## Document Index Codecs

`normalize_text` returns strict UTF-8 bytes, replacing CRLF and lone CR with LF
and preserving everything else. `section_hash` returns lowercase SHA-256 hex of
the normalized body. `extract_markdown_sections` returns the root (empty path)
then ATX/Setext heading occurrences in order. Heading lines are excluded from
their bodies; frontmatter stays in the preamble and fenced code remains in the
body without opening sections. Paths carry exact heading labels, levels and
one-based same-label sibling ordinals. Body bounds are half-open byte offsets
into canonical text. This is a source-level heading extractor, not a Markdown
renderer.

`encode_tree_v1` starts with `tree-v1` plus NUL, then `00` for no body or `01`
plus the raw 32-byte body digest. Next comes the child count; each ordered child
has a relative path segment count, followed by each segment's level, ordinal
and label byte length, then the UTF-8 label. Each path ends with `02` and the
raw 32-byte child digest. Counts, levels, ordinals and byte lengths are
unsigned 32-bit big-endian. `tree_hash` hashes the encoded record. Renaming a
heading changes its parent's record, not its own subtree hash.

`QuoteAnchor.to_wire()` and `.from_wire()` round-trip a v1 selector with
`exact`, `prefix`, `suffix` and a half-open UTF-8 `offset_hint`. Use
`make_quote_anchor` to mint one from body-relative byte bounds.
`verify_quote_anchor` checks the hint and adjacent context;
`match_quote_anchor` tries that hint before searching the same body, reporting
`matched`, `missing` or `ambiguous`. These are matching primitives only: the
caller must bind the anchor to a pinned, authorized section occurrence and
verify its section hash before calling them.

## Migration Notes

New agent code should expose native `@handler` methods. Use `from_mcp` when an
existing FastMCP server needs to move onto the bus before its tools can be
rewritten as native handlers.

## Config And Local State

`BaseAgent.from_cli()` accepts `--id`, `--bus`, and `--config` so app repos can
launch agents with local runtime state:

```bash
python -m my_agent --id my-agent-primary --bus http://localhost:8788 --config /absolute/path/to/config.yaml
```

`--bus` is optional. When omitted the agent resolves the bus in this order:
`KHONLIANG_BUS_URL`, then `unix://~/.khonliang/bus.sock` if a bus is listening
on it, then `http://localhost:8787`. Both `http://host:port` and
`unix://<abspath>` addresses work for `--bus`. This library only passes
`config_path` through to the agent instance. It does not define config schema,
read application config, or store local state.

`python -m my_agent install` / `uninstall` call the bus's lifecycle routes,
which require `Authorization: Bearer <token>` (khonliang-bus
bug_khonliang-bus_bd5d7d30). They use `--token-file <path>`, then
`KHONLIANG_BUS_TOKEN_FILE`, then `KHONLIANG_BUS_TOKEN` (value), then
`~/.khonliang/bus.token`. Request-origin credentials (`KHONLIANG_BUS_ORIGIN_TOKEN`
and `KHONLIANG_BUS_ORIGIN_TOKEN_FILE`) are separate and are never sent on these
routes. The default lifecycle token file is used only for a local bus
(`unix://` or a loopback host). In compatibility mode, with no readable
default token, the bus may reject the request with `401`. An explicitly chosen
file that is missing, empty or malformed is always an error. Run `install` as
the bus's service user or provide a `0600` credential file. For a remote bus
use `https://`.

Keep these in the app repo or local environment:

- `config.yaml`
- `.mcp.json`
- databases
- logs
- model/runtime-specific paths

Shared skill metadata and bus contracts belong here. Application-specific
settings belong in the application that owns the agent.

## Registry Metadata

Agents can keep using the minimal `Skill(name, description, parameters)` form.
When a skill needs routing metadata, declare the capability contract at the same
boundary:

```python
from khonliang_bus import ExecutionProfile, OutputContract, Skill


Skill(
    name="next_work_unit",
    description="Return the next ready FR bundle.",
    parameters={"target": {"type": "string"}},
    capability="fr.bundle.next",
    output_contract=OutputContract(
        output_mode="artifact+summary",
        artifact_kind="work_unit",
        summary_fields=["frs", "suggested_next_actions"],
    ),
    execution_profiles=[
        ExecutionProfile(
            profile_id="three-medium-one-large",
            mode="workflow",
            runs=[
                {"tier": "medium", "count": 3, "role": "candidate"},
                {"tier": "large", "count": 1, "role": "adjudicator"},
            ],
            aggregation="rank_merge_adjudicate",
        )
    ],
    runtime_profile={"model_size": "small", "latency": "fast", "cost": "low"},
)
```

The registry dataclasses are dependency-free and round-trip through plain
dictionaries so the bus service can persist them or route by capability later.

## Development

```bash
pip install -e ".[test]"
pytest
```

Keep this package lightweight. If adding a dependency would only help one app,
put that code in the app repo instead.
