# Product Contract

Impossible Embedding will provide a reliable, local-first service for dense text embeddings.

## Stable promises

- OpenAI-compatible embedding requests plus a typed native API.
- CPU operation as the universal baseline, with explicit optional accelerators.
- Curated, verified model installation and explicit experimental model import.
- Bounded queues, batching, cancellation, graceful shutdown, and actionable readiness.
- Structured operational telemetry that excludes request text and embedding values by default.
- HTTP/OpenAPI, gRPC, and a thin MCP surface where each transport is useful.
- Native release archives and container images, with no cloud service dependency.
- Offline inference after the selected runtime and model artifacts are installed.

## Non-promises

- Universal compatibility with every model repository or architecture.
- Silent model downloads, full-disk scanning, or automatic network exposure.
- A graphical administration product.
- Identical performance or accelerator support on every platform.
- WebSockets when request/response or gRPC streaming is sufficient.

## v0.1 boundary

The v0.1 server exposes the frozen transports below and a CPU ONNX execution baseline. Distribution
targets, model qualification status, and operational limitations are stated separately in
`compatibility.md`; availability of a manifest is never presented as semantic verification.

## Execution semantics

Each request carries a monotonic deadline and a shared cancellation signal through admission,
queueing, inference, and response publication. Cancelled or expired queued work never starts.
Some native runtimes, including the initial ONNX adapter, cannot guarantee interruption after a
native inference call begins. In that case computation may finish, but the server checks the signal
again and discards the late result rather than publishing it. Cancellation is therefore a response
and queue-resource guarantee, not a claim that every runtime can immediately reclaim compute.

The configured request timeout is an absolute server-side cap: a shorter caller deadline is
honored, while a longer or absent caller deadline cannot bypass it. When cancellation and expiry
are observed together, cancellation wins deterministically. For a native batch assembled from
multiple requests, cooperative control remains active while at least one constituent request is
active. Native execution may stop only when every constituent has been cancelled or expired;
cancelling one member never aborts work required by surviving members. Each member is checked again
before publication, so late output is delivered only to active callers.

`max_items`, `max_input_bytes`, and `max_request_bytes` bound each request's input count, each
decoded input's UTF-8 bytes, and the aggregate decoded UTF-8 bytes respectively. The byte bounds
are checked with overflow-safe arithmetic before tokenization, including when truncation is
requested; `max_input_bytes <= max_request_bytes <= max_body_bytes` is required. `max_tokens`
then bounds exact post-tokenization tokens. Engines preflight each request on bounded blocking
capacity after prefixes, truncation, dimension validation, and model sequence limits, so tokenizer
work cannot stall an async executor and a caller-local validation failure cannot poison compatible
callers.
`max_batch_items` bounds the input rows in one native call; `max_batch_tokens` independently bounds
its padded token cells (`combined items * longest sequence`). All cost arithmetic is checked before
compatible requests are combined. `max_queue_depth` is enforced per loaded model across all
pre-native waiting locations
(transport channel, scheduler pending state, and native-pool wait); moving a request between those
locations does not create extra capacity. The exported queue gauge is the aggregate number of
requests waiting across models, while the active-request gauge counts live caller operations.
Successful native output is accepted only when its complete resolved identity matches the loaded
contract, vector count and width match every constituent request, and every value is finite.

## Model identity

The model string in a request is an alias or selection expression. Successful responses carry a
separate resolved identity containing a canonical model id, immutable revision, runtime/version,
an artifact fingerprint, and a canonical semantic fingerprint. The semantic fingerprint covers
artifact content plus tokenizer behavior, token limits/truncation bounds, pooling, prefixes,
dimensions, tensor metadata, ONNX input/output names, padding, and normalization. Trust status,
evidence references, license metadata, and download locations are deliberately excluded. Aliases
are never presented as proof of which model produced an embedding, and the semantic fingerprint is
also the cache key so identical bytes cannot collide when configured with different semantics.

## Public failures

Every transport maps failures to the stable codes `invalid_request`, `model_unavailable`,
`queue_full`, `cancelled`, `deadline_exceeded`, `inference_failed`, and `internal`, together with
explicit retryability. Public messages are privacy-reviewed static text. Runtime errors, paths, and
other diagnostic sources remain separate and may only enter explicitly access-controlled debug
telemetry; they are never reachable through the standard Rust error source chain, serialized to
clients, or included in ordinary logs.

### Normative gRPC error mapping (v1)

Failed gRPC requests use the status and `impossible.embedding.v1.PublicErrorDetail` values below.
The detail message is the privacy-reviewed core public message. Enum numbers in the protobuf are
stable for the lifetime of v1; clients must treat unspecified or unknown enum values defensively.

| Core code | Protobuf `ErrorCode` | gRPC status | Retryability |
| --- | --- | --- | --- |
| `invalid_request` | `ERROR_CODE_INVALID_REQUEST` | `INVALID_ARGUMENT` | `RETRYABILITY_NEVER` |
| `model_unavailable` | `ERROR_CODE_MODEL_UNAVAILABLE` | `UNAVAILABLE` | `RETRYABILITY_RETRYABLE` |
| `queue_full` | `ERROR_CODE_QUEUE_FULL` | `RESOURCE_EXHAUSTED` | `RETRYABILITY_RETRYABLE` |
| `cancelled` | `ERROR_CODE_CANCELLED` | `CANCELLED` | `RETRYABILITY_NEVER` |
| `deadline_exceeded` | `ERROR_CODE_DEADLINE_EXCEEDED` | `DEADLINE_EXCEEDED` | `RETRYABILITY_NEVER` |
| `inference_failed` | `ERROR_CODE_INFERENCE_FAILED` | `INTERNAL` | `RETRYABILITY_UNKNOWN` |
| `internal` | `ERROR_CODE_INTERNAL` | `INTERNAL` | `RETRYABILITY_UNKNOWN` |

Cancellation and deadline checks run after native inference on both success and failure paths.
When cancellation or deadline expiry is observed after dispatch, that control-state failure takes
precedence over any late engine result, including a simultaneous engine failure.

## Frozen v1 transport surface

The checked-in [`openapi-v1.json`](openapi-v1.json) document is the normative HTTP schema. The v1
route names are frozen:

- `POST /v1/embeddings` is the OpenAI-compatible adapter. `input` is one string or a non-empty
  string array. `encoding_format` may be omitted, `float`, or `base64` (standard padded base64 of
  little-endian `float32` bytes, which the official OpenAI SDKs request by default). `user` is
  accepted and ignored; other unknown fields are rejected.
- `POST /v1/embed` is the typed native adapter. It exposes `task`, `truncation`, `dimensions`, and
  `normalize`, and returns the complete immutable resolved model identity plus exact token usage.
- `GET /v1/models` lists aggregate model state. `POST /v1/admin/models/install`, `load`, `unload`,
  and `delete` accept a model identifier in a strict JSON body.
- `GET /health/live`, `GET /health/ready`, `GET /metrics`, and `GET /openapi.json` are the
  operational endpoints. `GET /` is a static aggregate status page and never reveals host details.
  Metrics uses the administrative bearer credential when configured, otherwise the public bearer
  credential; a credential-free metrics endpoint is limited to an accepted local or explicitly
  acknowledged insecure-remote configuration.
- `POST /mcp` is the MCP Streamable HTTP endpoint. The same tools are also available over MCP
  standard input/output when that process mode is selected.

Native HTTP failures use the strict envelope
`{"error":{"code":"...","message":"...","retryable":false}}`. The gRPC service carries the
same semantics with `PublicErrorDetail`. HTTP and protobuf response usage reports the exact
post-prefix, post-truncation tokenizer counts. `input_tokens` preserves input order; `prompt_tokens`
and `total_tokens` are the checked sum and are identical for embedding-only responses.
The OpenAI-compatible route instead uses the familiar
`{"error":{"message":"...","type":"...","param":null,"code":"..."}}` shape while retaining the
same privacy-reviewed message and stable core code.
