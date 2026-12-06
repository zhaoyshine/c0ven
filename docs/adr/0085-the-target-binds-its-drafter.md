# ADR-0085: the target binds its drafter

**Status:** draft, 2026-12-05; not accepted. Amends the draft calls in item 3 of
[ADR-0061](0061-the-core-picks-its-model-by-the-files-architecture.md).
**Revisit when:** a drafter needs a target input or a read lifetime this interface cannot express.

## Context

A target step can read a window from each of several slots. If the first slot rejects a guess, the other slot's
hidden rows stay where the step put them. A new anchor sampled by the target has a token ID but no hidden row.
Qwen MTP pairs a confirmed hidden row with its successor token
([MODEL_IO.md](../spec/MODEL_IO.md#3-the-draft-mtp-layer)). A block drafter can consume context without that successor.

## Decision

1. A target owns an optional `engine::Drafter`. The engine borrows it for the target's lifetime. The target binds
   only a graph its loader supports, after checking its weights and card split. The provider declares the target
   products it borrows in `DraftInputs`. With no drafter the target binds nothing and records no draft lists.
2. `advance` takes a view of the current target pass, confirmed runs indexed by original row and proposal
   requests. A run names the slot and its incarnation. Its last row's successor is explicit when known. The other
   successors are the following input tokens. The provider consumes or orders its device reads in the call. It
   keeps no target row pointer. Rows beyond the confirmed run cannot become history.
3. A request names the sampled anchor and a budget that excludes it. One result per request gives consecutive
   token IDs and the reason drafting stopped. Context and requests may arrive together or separately. Without a
   usable seed a provider returns no tokens. Invalid rows, invalid results and device errors fail the call.
4. The engine owns budgets, proposal sampling, lookup, verification and emission. The sampler uses the request's
   settings and the absolute proposal position. Only its private penalty history changes. The provider never
   commits a target token.
5. `reset` gives a sequence its first valid input position. A new occupant has a new incarnation. `release`
   invalidates the old one. Restoring target state does not restore draft KV; prime a valid suffix before drafting.
6. The MTP implementation owns its KV, weights, plans and recorded lists on the bound target. It borrows the
   target's final residual, embedding, output projection and product scratch for its passes. The storage stays in
   the model's existing card budget. A context-only pass writes KV without scoring a row. Without a new residual
   and its successor it cannot start a chain. The layout rules in
   [ADR-0024](0024-repository-layout.md) and the kernel-sharing rules in
   [ADR-0084](0084-shared-kernel-headers.md) are unchanged.

## Consequences

The internal interface is in `core/api/drafter.h`; the MTP implementation is under `core/models/qwen4exp/`. The
C ABI and checkpoint format have no provider fields.
