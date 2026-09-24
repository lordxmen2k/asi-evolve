# Domain heuristics for LLM serving schedulers

These are the design rules an experienced serving engineer would have in
head before touching the scheduler. The Researcher agent reads these between
rounds to inform its proposals.

1. **P99 latency is the binding constraint**, not average latency. A scheduler
   that improves mean throughput at the cost of tail latency loses the eval.

2. **Token budgets dominate memory.** A scheduler that ignores
   `max_new_tokens` on each request will overcommit GPU and stall.

3. **Continuous batching wins on prefill-dominated workloads** (long prompts,
   short outputs). For decode-dominated workloads, request priority matters
   more than arrival order.

4. **SLO-aware schedulers** (those that pre-compute whether the next request
   fits before accepting it) consistently beat naive "fill the batch"
   strategies. Plan first, schedule second.

5. **Preemption is cheap if you do it right.** Migrating an in-flight
   request's KV-cache to disk instead of recomputing saves 50-80% of
   preemption cost. Don't recompute.
