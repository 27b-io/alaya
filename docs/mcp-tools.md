# MCP tool reference

Fourteen tools, grouped by what they do. The authoritative JSON schemas live in [`crates/alaya-server/src/mcp.rs`](../crates/alaya-server/src/mcp.rs) — if anything below disagrees with the source, the source wins.

For wiring an MCP client to a running server, see [Quickstart: MCP clients](./quickstart-mcp.md). For the REST equivalents (different field names in a few places), see [REST API reference](./rest-api.md).

## The `content_hash` convention

Almost every tool below either returns or takes a `content_hash`. Two rules that will save you a debugging session:

1. **Always pass the full 64-character SHA-256 hex string.** Log lines and UI displays often truncate to 8 chars (`a3f4e891`) — those are display-only and will be rejected with `-32602 invalid params`.
2. **Pass exactly what `store_memory` or `search` gave you back.** Don't lowercase, don't strip prefixes, don't recompute from content. The hash uniquely identifies a stored memory.

## Tools at a glance

| Tool | Purpose | Mutates? |
|:--|:--|:-:|
| [`store_memory`](#store_memory) | Add a new memory | ✓ |
| [`search`](#search) | Retrieve memories — hybrid, vector, tag, recent, or full scan | |
| [`get_memory`](#get_memory) | Fetch one memory by exact `content_hash` | |
| [`delete_memory`](#delete_memory) | Hard-delete a memory | ✓ |
| [`check_database_health`](#check_database_health) | Backend health + storage stats | |
| [`relation`](#relation) | Create / read / delete typed edges between memories | ✓ (`create`/`delete`) |
| [`memory_supersede`](#memory_supersede) | Mark old memory as superseded by new | ✓ |
| [`memory_unsupersede`](#memory_unsupersede) | Reverse a supersession, with an audit entry | ✓ |
| [`memory_confirm`](#memory_confirm) | Record that a memory was re-checked and still holds | ✓ (one timestamp) |
| [`memory_refute`](#memory_refute) | File a correction against a wrong memory | ✓ |
| [`memory_contradictions`](#memory_contradictions) | List contradiction pairs with judge verdicts | |
| [`resolve_contradiction`](#resolve_contradiction) | Keep both memories of a contradiction pair — non-destructive, reversible | ✓ (edge stamp only) |
| [`find_duplicates`](#find_duplicates) | Scan for near-duplicate memories | |
| [`merge_duplicates`](#merge_duplicates) | Supersede a cluster of duplicates in favour of one canonical | ✓ |

---

## `store_memory`

Embed text and persist it. Returns the new memory's `content_hash` and its nearest live neighbours.

| Param | Type | Required | Default | Notes |
|:--|:--|:-:|:--|:--|
| `content` | string | ✓ | | The text to store. Embedded for semantic search. |
| `tags` | string[] or string | | | Labels for tag-mode search. Accepts `["a","b"]` or `"a,b"`. |
| `memory_type` | enum | | `note` | One of `note`, `decision`, `task`, `reference`. Used by `memory_type` filter on `search`. |
| `metadata` | object | | | Arbitrary structured data. Special key: `importance` (float 0–1) boosts salience. Reserved keys: `superseded_by` is set only by supersede and merge, `last_confirmed_at` only by [`memory_confirm`](#memory_confirm), and `nearest_similarity` only by the server on each store; sending any of them is a `-32602` error and nothing is stored. A `citations` key gets the same check as the `citations` param. |
| `client_hostname` | string | | | Tagged on the memory for provenance / multi-host setups. |
| `summary` | string | | | One-line summary (~50 tokens). Auto-generated if `SUMMARY_URL` is configured on the server. |
| `dedup_threshold` | number | | | If set, skip storage when the nearest live memory's cosine similarity ≥ threshold. Use `0.95` for near-exact dedup. The skip runs before contradiction detection, so a correction close to the memory it corrects is dropped with no `CONTRADICTS` edge. File a correction with [`memory_refute`](#memory_refute) instead. |
| `citations` | string[] | | | The sources the memory rests on, at most 10 of at most 500 characters. Each is `<owner>/<repo>@<sha>:<path>`, optionally `:<line>` or `:<line>-<line>`, with a 7–40 character hex sha, or an `https://` URL with a host. Stored at `metadata.citations`, so every hit returns them. Setting both this and `metadata.citations`, or a malformed citation, is a `-32602` error and nothing is stored. The server never fetches a citation's target. |

**Returns:** `{ "success": true, "content_hash": "<64-hex>", "memory_type": "...", "created": true | false, "message": "...", "tags"?: [...], "neighbours"?: [...], "interference"?: {"contradictions": [...]} }`. `created` is `false` when the content was already stored and the record was updated in place. `neighbours` lists up to 5 of the nearest live memories, nearest first, never the stored one: `{content_hash, similarity, memory_type, summary}`, the summary clipped to 200 characters. It is `[]` when the search found no live memory and absent when no search ran (a read-only principal, or a failed search, which never fails the store). The store also records the nearest similarity on the memory as server-maintained novelty, which `GET /stats` aggregates. Field details: [REST `POST /store`](./rest-api.md#post-store).

When `dedup_threshold` skipped the write: `{ "success": true, "duplicate": true, "existing_hash": "<64-hex>", "similarity": 0.97, "content_hash": "<64-hex>", "message": "Duplicate detected, storage skipped" }`. Nothing is stored and no neighbours are returned.

When the memory is deleted while the store runs, before or after its write lands: `{ "success": false, "error": "Memory was deleted while it was being stored; nothing of this store was kept. Store it again to recreate it" }`. Nothing of the store survives, and the server never retries it, since a retry could bring back a memory deleted after the write had landed. Store it again if you still want it.

**Example:**

```json
{
  "name": "store_memory",
  "arguments": {
    "content": "Migrated frontend from npm to pnpm because of lockfile churn.",
    "tags": ["frontend", "tooling"],
    "memory_type": "decision",
    "metadata": {"importance": 0.7},
    "citations": ["27b-io/alaya@4d63bad:README.md:12-20"]
  }
}
```

---

## `search`

The one retrieval tool. Mode selects the algorithm.

| Param | Type | Default | Notes |
|:--|:--|:--|:--|
| `query` | string | `""` | Natural-language query. Required for `hybrid` and `similar`. |
| `mode` | enum | `hybrid` | One of `hybrid`, `scan`, `similar`, `tag`, `recent`. |
| `tags` | string[] | | Required for `tag` mode. `hybrid` and `similar` also filter by it: only memories carrying at least one of the tags come back (all of them with `match_all`). `hybrid` applies it to every candidate pool (vector, BM25 and graph neighbours). An empty list filters nothing. `scan` and `recent` ignore it. |
| `match_all` | bool | `false` | With `tags`, in `tag`, `hybrid` and `similar`: `true` requires every tag (AND), `false` any one of them (OR). `scan` and `recent` ignore it. |
| `k` | int | `10` | Result cap for `scan` and `similar`. |
| `page` | int | `1` | Pagination for `hybrid` and `tag`. |
| `page_size` | int | `10` | |
| `min_similarity` | number | `0.3` | Drop results below this cosine similarity. |
| `output` | enum | `full` | `full` (content), `summary` (one-line), or `both`. |
| `memory_type` | string | | Restrict to one of the 4 types. |
| `encoding_context` | object | | Context-similarity reranking — pass the same shape used when storing. |
| `include_superseded` | bool | `false` | Set to `true` to see history of resolved contradictions. |
| `min_trust_score` | number | | `hybrid` and `similar` only: keep only memories whose stored `provenance.trust_score` is at least this value. A memory with no stored trust score is dropped. `hybrid` applies it to every candidate pool (vector, BM25 and graph neighbours). `tag`, `recent` and `scan` ignore it. |
| `cursor` | number | | `recent` mode pagination — pass `next_cursor` from the previous response. |

**Modes:**

| Mode | What it does |
|:--|:--|
| `hybrid` | Vector similarity fused with a keyword pool by [RRF](https://qdrant.tech/documentation/concepts/hybrid-queries/), optionally re-scored by a cross-encoder if `RERANK_URL` is set. The keyword pool is BM25 over memory content, which matches exact identifiers. **Default — use this unless you have a reason not to.** |
| `similar` | Pure vector similarity. Faster than `hybrid` but ignores the keyword pool. |
| `tag` | Filter by tag(s). With `match_all=true`, all tags must match. |
| `recent` | Reverse chronological. Use `cursor` to paginate. |
| `scan` | Full collection scan, ordered by creation time. Expensive — use only for admin / migration. |

**Returns:** an object whose `results` array holds the memories, plus paging fields that depend on the mode, plus `mode`. `hybrid` and `similar` put the best match first, `recent` and `scan` the newest first, and `tag` returns memories in store order:

| Mode | Envelope keys besides `results` and `mode` |
|:--|:--|
| `hybrid` | `page`, `total`, `page_size`, `has_more`, `total_pages` |
| `scan` | `page`, `page_size`, `has_more`, `count` |
| `similar` | `total` |
| `tag` | `page`, `page_size`, `has_more`, `count` |
| `recent` | `page_size`, `has_more`, `next_cursor` (absent on an empty page) |

Each result carries `content_hash`, `tags`, `memory_type`, `metadata`, `created_at` and `updated_at` (epoch seconds), `salience_score`, `score` (the rank score; `1.0` in `scan` and `recent`), `provenance` and `access_count`. `output` adds `content` (`full`), `summary` (`summary`, falling back to the first 200 characters of content), or both (`both`).

A result may also carry **`newer_related`**: `[{ "content_hash", "verdict_confidence" }]`, highest confidence first. Each entry is a newer memory that the server's contradiction judge, an LLM, picked over this one, with `verdict_confidence` at or above the server's threshold (`NEWER_RELATED_MIN_CONFIDENCE`, default `0.90`). Nobody has reviewed that pick. **Read both memories:** this one often holds detail the newer one lacks, so the pointer is a reason to fetch the other memory, never a reason to drop this one. An entry is listed only while the pair is unresolved (no [`resolve_contradiction`](#resolve_contradiction) keep-both stamp, in either direction), neither memory has been through [`memory_supersede`](#memory_supersede), and the listed memory still exists and was created after this one. The key is absent when nothing qualifies, so a result without it looks exactly as before. It changes no rank or score, and looking it up writes nothing. A server can turn it off (`NEWER_RELATED=false`); a failed or slow lookup also leaves it off for that response, and the search still answers. [`get_memory`](#get_memory) carries the same key.

**Example:**

```json
{
  "name": "search",
  "arguments": {
    "query": "why did we switch package managers?",
    "mode": "hybrid",
    "page_size": 5
  }
}
```

---

## `get_memory`

Fetch a single memory by its exact hash. Returns `{"found": false}` if it doesn't exist — superseded memories still return `{"found": true}` and you can check `metadata.superseded_by`.

| Param | Type | Required | Default | Notes |
|:--|:--|:-:|:--|:--|
| `content_hash` | string | ✓ | | Full 64-char SHA-256 hex. |
| `output` | enum | | `full` | `full`, `summary`, or `both`. |

With `full` or `both` output, a superseded memory also carries `memory.supersession_reason`: the reason given to [`memory_supersede`](#memory_supersede) or [`merge_duplicates`](#merge_duplicates), as stored (`""` when none was given). The key is absent when no reason is stored, which includes every memory that is not superseded, since [`memory_unsupersede`](#memory_unsupersede) moves the reason into the log below. `summary` output and `search` results never carry it.

With `full` or `both` output, a memory whose supersession was ever reversed also carries `memory.supersession_log`: its audit trail, oldest first, one entry per [`memory_unsupersede`](#memory_unsupersede) in the shape documented there. Entries come back in stored order; a stored value that is not an array comes back as one entry. A memory never reversed has no `supersession_log` key, and `summary` output and `search` results never carry it.

In every output mode, the memory may carry `memory.newer_related`, exactly as on a [`search`](#search) result: newer memories the contradiction judge picked over this one, unreviewed. Read both.

**Use when** you already hold a hash — typically from a `search` result, a `memory_contradictions` pair, or a `find_duplicates` cluster — and want to re-inspect it without searching again.

**Example:**

```json
{
  "name": "get_memory",
  "arguments": {
    "content_hash": "a3f4e891b27c5d6e0123456789abcdef0123456789abcdef0123456789abcdef"
  }
}
```

---

## `delete_memory`

Hard-delete. Vector is removed from Qdrant, node from FalkorDB. **No tombstone, no recovery** — use `memory_supersede` if you might want history.

| Param | Type | Required |
|:--|:--|:-:|
| `content_hash` | string | ✓ |

**Returns:** `{ "deleted": true }` or an error.

---

## `check_database_health`

No params. Returns backend status and per-backend stats — vector count, graph node count, embedding endpoint reachability. Cheap; use it as a liveness signal from automation.

```json
{ "name": "check_database_health", "arguments": {} }
```

**Response** (embedding endpoint down):

```json
{
  "status": "degraded",
  "backend": "qdrant",
  "total_memories": 12007,
  "vector_health": { "status": "green", "backend": "qdrant", "details": { "points_count": 12007 } },
  "graph_health": { "status": "healthy", "node_count": 18110, "edge_count": 137550 },
  "embedding_health": { "status": "unhealthy", "error": "Embedding generation failed" }
}
```

`status` is `healthy` only when the vector store reports green and the embedding endpoint answers. It is `degraded` when the embedding endpoint is down or the vector store reports any status other than green — with the embedding endpoint down every `store_memory` and every semantic `search` fails, while tag-mode search and reads keep working. An unreachable vector store is not `degraded`: the tool returns an error (`Vector storage operation failed`) instead of a status document. `graph_health` is informational: graph calls are non-fatal by design, so a graph outage is reported but does not change `status`. Errors are sanitised (`safe_message`) — no hostnames or connection strings.

---

## `relation`

Manage typed edges between two memories in the knowledge graph. One tool with three actions.

| Param | Type | Required | Notes |
|:--|:--|:-:|:--|
| `action` | enum | ✓ | `create`, `get`, or `delete`. |
| `content_hash` | string | ✓ | Source memory hash. For `get`, typed edges touching this node are returned in both directions, at most 50 per relation type (so up to 150 when `relation_type` is omitted); a node with more gets a truncated list. Each edge's `source` and `target` give its stored direction. |
| `target_hash` | string | for `create`/`delete` | Target memory hash. |
| `relation_type` | enum | for `create`/`delete` | One of `RELATES_TO`, `PRECEDES`, `CONTRADICTS`. |

**Relation types:**

| Type | Meaning |
|:--|:--|
| `RELATES_TO` | Generic association. Used by spreading-activation to boost search results. |
| `PRECEDES` | Temporal ordering — `A PRECEDES B` means A happened before B. |
| `CONTRADICTS` | Explicit contradiction. Surfaces in `memory_contradictions`. Resolve with `resolve_contradiction` (keep both) or `memory_supersede` (one memory misleads). `delete` refuses a `CONTRADICTS` edge that already carries a judge verdict, a resolution or a refute's reason — it is the queue item and its audit trail (`Edge carries a verdict, a resolution or a refute's reason; resolve it (keep_both / supersede) instead of deleting`). |

**Example (create):**

```json
{
  "name": "relation",
  "arguments": {
    "action": "create",
    "content_hash": "a3f4...e891",
    "target_hash": "b71c...0042",
    "relation_type": "PRECEDES"
  }
}
```

---

## `memory_supersede`

Mark `old_id` as superseded by `new_id`. The old memory stays in storage (so the history is auditable) but is filtered out of default `search` results, and every contradiction pair it is in leaves the queue. Use this to resolve a contradiction when one memory misleads. It is the destructive option, so when both memories are true (verdict `coexist`) or the pair is detector noise (`unrelated`), use [`resolve_contradiction`](#resolve_contradiction) instead. A wrong supersession is reversed with [`memory_unsupersede`](#memory_unsupersede).

| Param | Type | Required | Default |
|:--|:--|:-:|:--|
| `old_id` | string | ✓ | |
| `new_id` | string | ✓ | |
| `reason` | string | | `""` |

> [!IMPORTANT]
> **Field-name divergence.** `supersede` takes `old_hash`/`new_hash` on REST (`POST /supersede`) and `old_id`/`new_id` in MCP (`memory_supersede`). The **values are identical** — full 64-char content hashes; only the field names differ. (`relation` and `delete` use `content_hash`/`target_hash` on *both* protocols — no divergence.)

See [REST: `POST /supersede`](rest-api.md#post-supersede) for the REST equivalent.

**Example:**

```json
{
  "name": "memory_supersede",
  "arguments": {
    "old_id": "a3f4...e891",
    "new_id": "c0de...beef",
    "reason": "Switched from pnpm back to npm after migration was reverted."
  }
}
```

---

## `memory_unsupersede`

Reverse a supersession — from `memory_supersede`, `merge_duplicates` or the console — that was wrong. The memory returns to default `search` results, and its contradiction pairs return to the queue.

| Param | Type | Required | Notes |
|:--|:--|:-:|:--|
| `content_hash` | string | ✓ | The superseded memory to restore. |
| `reason` | string | ✓ | Why the supersession was wrong (1–2000 chars). It is the audit record. |

What changes, and nothing else:

- `metadata.superseded_by` and the stored supersession reason are removed from the memory, and one entry is appended to its server-maintained `supersession_log`: the `superseded_by` and `supersession_reason` that were removed, `unsuperseded_at`, `unsuperseded_via` and your `reason`. The log survives a re-store of the same content, and [`get_memory`](#get_memory) returns it as `memory.supersession_log`.
- Every `SUPERSEDES` edge into the memory is deleted. Normally there is one, from the survivor. There is more than one only when the memory was superseded again without being reversed, and the older ones were already stale.
- The `CONTRADICTS` pair between the memory and the survivor it named, in either direction, is stamped `keep_both` with `resolved_via: "unsupersede"`, so an automatic apply of the judge's verdict never re-supersedes it. A pair that already carries a stamp keeps it. `contradictions_stamped` lists the `[memory_a_hash, memory_b_hash]` edges stamped; pass one to `resolve_contradiction` with `resolution: null` to put the pair back in the queue.

Only that one memory changes. In a chain A → B → C (A superseded by B, B by C), unsuperseding B restores B and leaves A superseded by B. Unsuperseding A restores A and leaves B superseded by C. The graph is written before the marker is removed, so if the graph is down the call fails and the memory stays superseded; retrying the same call converges.

The reversal is recorded as `unsuperseded_via: "operator:mcp"`; the MCP surface does not accept a caller-supplied value.

**Returns:** `{ success: true, status: "unsuperseded", content_hash, superseded_by, supersession_reason, reason, unsuperseded_via, unsuperseded_at, supersedes_edges_removed, contradictions_stamped, now_superseded_by }`. `superseded_by` and `supersession_reason` are what was reversed. `now_superseded_by` is `null` unless another supersede landed right after the reversal; the reversal is still recorded, but the memory is hidden again. A call that changes nothing returns `success: false` with a `status` saying why:

| `status` | Meaning |
|:--|:--|
| `not_superseded` | The memory carries no supersession. Nothing was written. A retry of a call that already landed gets this. |
| `superseded_by_changed` | The memory was superseded to another survivor while the call ran. Nothing was reversed: that supersession is left whole with its edge, and the call's own stamps are cleared unless someone has re-stamped the pair since. `superseded_by` names the new survivor. Inspect, and retry if you still mean it. |

**Example:**

```json
{
  "name": "memory_unsupersede",
  "arguments": {
    "content_hash": "a3f4...e891",
    "reason": "Not a duplicate: the two notes cover different caches."
  }
}
```

---

## `memory_confirm`

Record that you re-checked a memory against its sources (its `metadata.citations`, say) and it still holds. Sets `metadata.last_confirmed_at` to the server's time, in epoch seconds, which every hit then returns, and writes nothing else. A re-store of the same content keeps it.

A confirm has **no effect on ranking**. Recency decay reads `created_at`, not the confirmation, and access counts, importance, trust, the summary boost and Hebbian weights are untouched, so a search returns the same order before and after.

| Param | Type | Required | Notes |
|:--|:--|:-:|:--|
| `content_hash` | string | ✓ | The memory you re-checked. |

**Returns:** `{ success: true, content_hash, last_confirmed_at }`, or `success: false` with nothing written:

| `status` | Meaning |
|:--|:--|
| `not_found` | No memory has this hash. |
| `superseded` | The memory is superseded; `superseded_by` names its survivor. Check that one instead. |

Mutating, like a store: static bearer only. REST: [`POST /memories/{content_hash}/confirm`](./rest-api.md#post-memoriescontent_hashconfirm).

---

## `memory_refute`

File a correction against a wrong memory in one call. The correction is stored like `store_memory`, but never skipped as a duplicate: `dedup_threshold` does not apply. When a live memory already holds the correction's exact text (you stored the fix first, or this is a retry), it is used as it is, its tags, type and metadata kept, and the result says `existing: true`; any `tags`, `memory_type`, `summary` or `citations` you send must then match it (a field you leave out always does). Then the wrong memory is linked or superseded:

- **`supersede: false` (the default)**: a `CONTRADICTS` edge from the correction to the wrong memory. Both stay searchable, and the pair enters [`memory_contradictions`](#memory_contradictions), unless it was settled already (`keep_both`): the stamp stays.
- **`supersede: true`**: the wrong memory is superseded by the correction, with `reason` as the supersession reason. That hides the whole record, so pass it only when the correction carries every claim of the wrong memory that is still true.

| Param | Type | Required | Default | Notes |
|:--|:--|:-:|:--|:--|
| `content_hash` | string | ✓ | | The wrong memory. |
| `content` | string | ✓ | | The correction. |
| `reason` | string | ✓ | | Why the memory is wrong (1–2000 chars), stored either way: with `supersede: true` as the supersession reason, with a link as the edge's `refute_reason`, which `memory_contradictions` returns. The first refute's reason stays on the edge. |
| `tags` | string[] or string | | | As on `store_memory`. |
| `memory_type` | enum | | `note` | As on `store_memory`. |
| `summary` | string | | | As on `store_memory`. |
| `citations` | string[] | | | As on `store_memory`. |
| `supersede` | bool | | `false` | Supersede instead of link. |

Any other argument, `metadata` included, is a `-32602` error.

**Returns:** `{ success: true, status: "contradicts" | "superseded", content_hash, correction_hash, existing, stored?, refute_reason?, supersession_reason? }`, where `stored` is the correction's `store_memory` result, absent when `existing` is `true`. `superseded` promises that the wrong memory now points at the correction, and `supersession_reason` is the reason stored with it; `contradicts`, that the link is in place, and `refute_reason` is the reason stored on its edge. A retry that finds the supersession or the link already there succeeds only when its reason matches the stored one. These refusals return `success: false` before anything is written:

| `status` | Meaning |
|:--|:--|
| `not_found` | The wrong memory does not exist. |
| `superseded` | The wrong memory is already superseded; `superseded_by` names the survivor. Refute that one instead. A `supersede: true` retry whose own correction is the survivor succeeds instead. |
| `correction_superseded` | The correction's content is stored already as a superseded memory, and a store would keep it hidden. Unsupersede it, or word the correction differently. |
| `correction_exists` | The correction's content is stored already as a live memory, and `field` names the first field you sent that it does not have. Refute without that field, or update that memory first. |
| `correction_unreadable` | A point holds the correction's content but its payload does not parse. Repair or delete that point, or word the correction differently. |
| `correction_deleted` | The correction's content was deleted while this call ran: another caller stored and deleted it, or it was deleted while this call stored it. Retry the refute. |

If the correction is stored but the second step fails, or its outcome could not be read back ("unknown outcome" in the error; a supersede that was sent but not confirmed is read back first and reported as `superseded` when it landed with your reason, else `conflict`), the result is `{ success: false, status: "partial", correction_hash, failed_step: "supersede" | "contradicts_edge", error, existing, stored? }`; a link that found a graph node missing counts as a failed `contradicts_edge`. The correction **is stored**: retry the same refute, which reuses it. A failed `supersede` can also be finished with [`memory_supersede`](#memory_supersede); a failed `contradicts_edge` only by the retry, since only a refute's own link stores the reason ([`relation`](#relation) `create` would leave the edge without it). A timeout error also leaves the correction possibly stored; retrying the refute is safe.

If another caller supersedes the wrong memory after the checks, the result is `{ success: false, status: "conflict", superseded_by, correction_hash, ... }` with the correction stored. The supersede is conditional on the memory still carrying no marker, so that survivor is never overwritten. Refute it instead, or reconcile the two. The same `conflict` comes back, with nothing written, when the memory is superseded by this correction already but with another reason (`supersession_reason` is the stored one), or linked to it already with another refute's reason (`refute_reason` is the stored one); yours is not claimed.

If another caller supersedes the correction itself before the second step, the result is `{ success: false, status: "correction_superseded", correction_superseded_by, ... }`, with nothing else written; one that deletes it gives `status: "correction_deleted"`, also with nothing written, and a retry stores it again. One that lands after it forms an ordinary chain (wrong memory → correction → its survivor), the same state the calls made one after another produce, and the survivor stays searchable. The link re-reads the wrong memory before its graph writes, so one deleted meanwhile gets no graph node back, and again after its edge lands, since a graph write cannot be conditional on it; that narrows the race rather than closing it.

Mutating: static bearer only. REST: [`POST /memories/{content_hash}/refute`](./rest-api.md#post-memoriescontent_hashrefute).

**Example:**

```json
{
  "name": "memory_refute",
  "arguments": {
    "content_hash": "a3f4...e891",
    "content": "alaya-server listens on 3001, not 3000.",
    "citations": ["27b-io/alaya@4d63bad:README.md:40"],
    "reason": "The port changed when the bridge moved to 3000."
  }
}
```

---

## `memory_contradictions`

List pairs of memories the contradiction detector has flagged (via negation, antonym, or temporal cues), each with the LLM judge's advisory verdict. The lexical detector over-fires on same-project progress notes, so triage on `verdict`: `contradiction` and `supersession` are worth a look, `coexist` / `unrelated` are detector noise. Pairs already resolved — by `memory_supersede` or by `resolve_contradiction` — are hidden by default.

| Param | Type | Default | Notes |
|:--|:--|:--|:--|
| `limit` | int | `20` | Page size (1–500), newest first. |
| `offset` | int | `0` | Page cursor — pass back the previous response's `next_offset` until it is `null`. |
| `include_resolved` | bool | `false` | `true` also returns resolved pairs: one memory superseded, or the pair stamped `keep_both`. Filtered in the graph, so paging always reaches the unresolved pairs. |
| `verdicts` | string[] | `["contradiction","supersession","unjudged"]` | Only pairs whose verdict is in the list. `unjudged` = not judged yet, or a pair the judge could not classify (`verdict_reason` says why). |

**Returns:** `{ success, pairs: [ ... ], total, next_offset }` where each pair is:

| Field | Notes |
|:--|:--|
| `memory_a_hash`, `memory_b_hash` | The flagged pair (`a` is the newer memory that triggered detection). |
| `confidence` | Lexical detector confidence (`0.8` antonym, `0.7` negation/temporal). |
| `memory_a_content`, `memory_b_content` | Summary, or the first 200 chars of content. |
| `memory_a_superseded`, `memory_b_superseded` | Whether that memory is already superseded. |
| `verdict` | `contradiction` \| `supersession` \| `coexist` \| `unrelated` \| `unjudged`. |
| `verdict_reason` | One line from the judge; `null` when never judged, `unjudged: <error>` when the judge failed on this pair. |
| `survivor` | `content_hash` the judge recommends keeping, or `null`. Advisory — pass it to `memory_supersede` yourself. |
| `verdict_confidence`, `verdict_model`, `judged_at` | Judge self-reported confidence (0–1), model id, epoch seconds. |
| `resolution`, `resolved_at`, `resolved_via` | `keep_both` stamp from `resolve_contradiction` or `memory_unsupersede`, when it was set (epoch seconds, server clock) and by whom (`operator:mcp`, `operator:console`, `unsupersede`, …). All `null` on an unresolved pair. Only visible with `include_resolved: true`. |
| `refute_reason` | Why a [`memory_refute`](#memory_refute) filed this edge: the first refute's reason. `null` on an edge no refute wrote. |

The judge never writes to a memory: verdicts live on the graph edge, and resolution stays a human/agent call. A pair leaves the default page one of three ways:

| Exit | Verb | Destructive? | Reverse |
|:--|:--|:-:|:--|
| Supersede | `memory_supersede` — the loser leaves default search, a `SUPERSEDES` edge is written | yes (audit trail kept) | `memory_unsupersede` |
| Keep both | `resolve_contradiction` `keep_both` — stamps the edge, both memories stay live | no | `resolve_contradiction` with `resolution: null` |
| Hidden by filter | default `verdicts` omit `coexist` / `unrelated` — nothing is written | no | pass `verdicts` including them |

---

## `resolve_contradiction`

Resolve a pair from `memory_contradictions` **without superseding or deleting anything**. `resolution: "keep_both"` stamps the pair as settled — both memories are true, or the pair is detector noise — so it leaves the default queue while both memories stay searchable and the judge's verdict stays on the edge. `resolution: null` clears the stamp and the pair returns to the queue. This and [`memory_unsupersede`](#memory_unsupersede), which stamps only an unresolved pair, are the only ways to write the stamp: `relation` cannot set it and the judge never touches it, so no agent's ordinary graph write can retire a pair from the human queue.

| Param | Type | Required | Notes |
|:--|:--|:-:|:--|
| `memory_a_hash` | string | ✓ | Verbatim from the `memory_contradictions` row — the edge is directed, so the order matters. |
| `memory_b_hash` | string | ✓ | Verbatim from the same row. |
| `resolution` | `"keep_both"` \| `null` | ✓ | The key must be present: an omitted key is an invalid-params error, never a silent clear. |

The stamp is recorded as `resolved_via: "operator:mcp"` with a server-set `resolved_at`; the MCP surface does not accept a caller-supplied `resolved_via`. Prefer this over `memory_supersede` for verdict `coexist` or `unrelated`.

**Returns:** `{ success, memory_a_hash, memory_b_hash, resolution, resolved_at, resolved_via }` — the last three `null` after a clear. A pair with no `CONTRADICTS` edge in that direction returns `{ "success": false, "error": "Resource not found" }`; nothing is created. The stamp sits on the directed edge you named, but the queue treats the pair as resolved when either direction carries one (a re-store of the older memory re-detects the pair the other way round).

**Example:**

```json
{
  "name": "resolve_contradiction",
  "arguments": {
    "memory_a_hash": "a3f4...e891",
    "memory_b_hash": "c0de...beef",
    "resolution": "keep_both"
  }
}
```

---

## `find_duplicates`

Scan up to `limit` memories for near-duplicates by embedding cosine similarity. **Does not mutate anything** — it's a planning tool. To act on the clusters it finds, call `merge_duplicates`.

| Param | Type | Default | Notes |
|:--|:--|:--|:--|
| `similarity_threshold` | number | `0.95` | Cosine similarity cutoff for "near-duplicate". |
| `limit` | int | `500` | Max memories to scan. |
| `strategy` | enum | `keep_newest` | Which memory in a cluster to mark canonical: `keep_newest`, `keep_oldest`, or `keep_most_accessed`. |

**Returns:** clusters, each with a `canonical_hash` and a list of `duplicate_hashes`.

---

## `merge_duplicates`

Supersede each `duplicate_hashes` entry with `canonical_hash`. Typically called after inspecting `find_duplicates` output.

| Param | Type | Required | Default |
|:--|:--|:-:|:--|
| `canonical_hash` | string | ✓ | |
| `duplicate_hashes` | string[] | ✓ | |
| `reason` | string | | `Merged by deduplication` |
| `dry_run` | bool | | `false` |

**Use `dry_run: true` first.** It returns the same shape as a real merge but doesn't write — useful to confirm you got the cluster right before destroying.

---

## Errors

All tools return JSON-RPC error codes. The ones you'll see most:

| Code | Meaning |
|:--|:--|
| `-32600` | Invalid request — usually a missing `jsonrpc` or `method`. |
| `-32601` | Method (tool) not found — check the name. |
| `-32602` | Invalid params — wrong type, missing required field, or a truncated `content_hash`. |
| `-32603` | Internal error — backend issue, see server logs. |

Backend failures (Qdrant unreachable, embedding timeout) come back as `-32603` with a sanitized message — Ālaya never leaks backend internals to clients.
