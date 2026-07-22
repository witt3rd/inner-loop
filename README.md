# inner-loop

The Hermes inner agentic loop modeled in [rung](https://github.com/witt3rd/rung).

The Hermes agent loop (`agent/conversation_loop.py:638`) is a `while` loop that:

1. Calls the LLM API
2. Executes any tool calls returned
3. Loops back until `end_turn`, `max_iterations`, budget exhaustion, or interrupt

This crate models that loop as a rung ladder — making the state transitions
structurally enforced rather than implicit in a while condition.

## Structure

```
src/
  main.rs     — entry point / demo
```

## Building

```
cargo build
cargo test
```
