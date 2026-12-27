# HeartLink Education Revision API

This API is for the authenticated C backend in the existing internal synthetic environment. C stores the generation request and guide versions. B returns a candidate version for clinician review. Patient release remains disabled.

## Configuration

| Variable | Purpose |
| --- | --- |
| HEARTLINK_C_BACKEND_TOKEN | C-to-B bearer credential. |
| HEARTLINK_REVISION_STATE_SECRET | Independent HMAC-SHA256 signing key held by B. Use a separate high-entropy value. |
| HEARTLINK_PERMISSION_PATH | Existing source permission record for the synthetic scope. |
| HEARTLINK_DEVICE | Existing model device setting. |

Missing or identical revision credentials disable revisions and leave ordinary generation available. Use a protected internal transport. Keep both credentials and the signed state out of browser responses and logs. The state contains an internal draft and is signed, not encrypted.

## Initial generation and association

Send the existing generation JSON to POST /patient-education. On an authenticated request with a reviewed draft, B adds revision_state for version 1. Other generation fields are unchanged. If C has already reserved a guide ID, send X-HeartLink-Guide-Id at generation to bind the state at issuance. A bound state works only on its own guide route.

If the ID is assigned after generation, C must associate the signed revision_state.payload.state_id with exactly one guide in its database. Record that association uniquely in the same transaction that saves version 1. For the first revision, C loads both generation_request and the initial state from that stored guide and sends X-HeartLink-Initial-State-Id with the stored state ID. B checks the signed state ID and accepts this header only for an unbound version 1. C must never accept the state, guide association, or current version from a browser. B has no guide database and relies on C to prevent reuse of an unbound issuance across two guides.

## Revision

POST /patient-education/{guide_id}/revisions requires Authorization: Bearer <C backend token>. The coordinates are zero-based and refer to the exact saved composed_guide for base_version.

The examples below abbreviate generation_request, revision_state and guide_content. C sends or saves the complete objects.

```json
{
  "base_version": 1,
  "generation_request": {"subject_id": "SYN-01", "hadm_id": "ADM-01", "is_synthetic": true},
  "revision_state": {"payload": {"state_id": "<stored state ID>"}, "signature": "<stored signature>"},
  "target": {"category_id": "EDU_02", "block_id": "EDU_02.medication.0", "line_index": 1},
  "edit": {"mode": "ai", "instruction": "Use simpler wording."}
}
```

For a direct edit, use `"edit": {"mode": "direct", "replacement_body": "Replacement education text."}`. Supply the editable body without a medication or test display label. A version can revise one independently displayed, verified component from Direct Lookup or RAG. AI revisions require rules, semantic, and education-objective checks. Direct edits use deterministic rules only and skip both model reviews. Direct Lookup lines become editable when the signed map authorizes them. This remains true for repeat manual edits while clinician review is pending. Each revision preserves the source and the confirmed medication or test binding. Confirmed clinical information, merged lines, unverified text, whole-guide sync, and additions of lines or evidence are outside this operation.

C reads the version's editability from revision_state.payload.edit_map. A previously issued state retains its signed edit permissions. An older state with a locked Direct Lookup line still rejects that edit. A successful revision returns a newly signed map for the next version.

Authenticated initial generation with a signed state and successful revisions include optional edit_fields on eligible composed_guide.categories[].blocks[].lines[] entries. A revision nests composed_guide under guide_content. The signed map must mark the line editable and identify exactly one education component. Locked lines omit edit_fields.

Example edit_fields for a medication line

```json
{"label": "Confirmed medication display name", "editable_body": "This medicine helps remove extra fluid."}
```

Display label as read-only and use editable_body as the initial editor text. General education has a null label. A confirmed name that is part of the original education body can also appear in editable_body. Send only the edited body as replacement_body and keep the saved coordinates. The line text, signed state, and request format are unchanged. Older saved versions may omit edit_fields. Missing fields do not change signed editability, and C should avoid deriving the body by splitting display text.

On acceptance B returns HTTP 200 with the complete usual response inside guide_content, matching validation, and an updated state tied to the route's guide ID.

```json
{
  "status": "accepted",
  "base_version": 1,
  "version": 2,
  "guide_content": {"composed_guide": {"categories": []}, "patient_release_enabled": false},
  "validation": {"status": "draft_requires_clinician_review", "validation_scope": "rules_semantic_objectives"},
  "revision_state": {"payload": {"guide_id": "GUIDE-01", "base_version": 2}, "signature": "<new signature>"},
  "requires_clinician_review": true,
  "patient_release_enabled": false
}
```

The response includes validation.validation_scope. AI uses rules_semantic_objectives. Direct edits use rules_only, list pending_manual_components, and mark edited content as semantic not_run and applicable education objectives inclusion_not_verified. Unchanged verification is preserved only when available in the signed baseline snapshot. A manual edit still requires clinician review and does not carry the old approval forward. C records the editor, edit, and review history in its existing version store, and resets approval for the new version. Any subsequent AI edit reruns full baseline validation and can be rejected if manually edited text fails those checks.

C saves version 2 and its state only if version 1 is still current, using a conditional update or transaction. The process-local creation and revision lock serializes model work within one B worker. It does not replace C's atomic latest-version check across requests or workers.

On rejection B returns a reason and no new guide or state. C retains the current version.

A direct edit also screens newly added or changed sentences for medication directions, including initiating, adding, stopping, restarting, and changing dose or frequency. A clear instruction returns HTTP 409 with manual_medication_instruction_blocked. An ambiguous direction returns HTTP 409 with manual_medication_instruction_needs_review. Both retain the current version and issue no new state. C should present ambiguous edits for clinician clarification before approval. This deterministic screening covers common patterns. Clinicians still review the revised wording before approving a saved version.

```json
{
  "status": "rejected",
  "reason": "revision_target_locked",
  "requires_clinician_review": true,
  "patient_release_enabled": false
}
```

| HTTP | Result |
| --- | --- |
| 401 | Missing or invalid C credential. |
| 403 | Existing IP allowlist blocks the request. |
| 409 | State, version, evidence, target or review prevented adoption. |
| 422 | Invalid request shape, edit or generation input. |
| 503 | Revisions disabled or busy. Busy responses include Retry-After. |
| 500 | Server could not prepare the revision. |


## Revision diagnostics

C may send a UUID in X-Request-ID. B records it as correlation_id and emits its own unique request_id in the response X-Request-ID header. C can keep both IDs with the HTTP status and its own elapsed time. The request and response JSON formats remain the same.

Search B's INFO logs for event education_revision from uvicorn.error.heartlink.revision and filter by either ID. Documented guide IDs are recorded directly. Other guide identifiers appear as a short SHA-256 fingerprint. The event contains a fixed rejection code, failure stage, and UTC start and end timestamps. It omits education and patient text, credentials, and signed state.

Stage timings use a monotonic clock. Missing stages did not execute. Timings for nested stages overlap and should not be summed. The LLM counters count each attempted model call. The baseline_reviewer and candidate_reviewer counters measure reviewer invocations, including rule-only runs whose LLM count is zero.
