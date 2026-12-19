"""Archive as a memory provider for AMB, the Agent Memory Benchmark.

AMB (https://agentmemorybenchmark.ai, github.com/vectorize-io/agent-memory-benchmark)
ingests a dataset into a provider, asks it for context per question, has an
answer model reply from that context and a judge model grade the reply.

    graph.py     AMB documents -> the same graph the public adapters build (no AMB import)
    provider.py  ArchiveMemoryProvider, an AMB MemoryProvider backed by MemorySystem
    run.py       launcher: registers the provider (and an OpenRouter LLM) and runs AMB's CLI

AMB is an external harness installed in its own environment, never an Archive
dependency (R3). See evals/amb/README.md.
"""
