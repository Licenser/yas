# AGENTS.md

- Be performance conscious.
- Settings, in this order: yas adapts by itself; else a tool finds the value; else a default; only then must the user decide.
- Give values with meaning their own types (`TokenId`, `TokenCount`), not bare `usize` or `u32`.
- Use the common crates: `thiserror` for errors, `clap` for arguments, `serde` for JSON, `axum` for HTTP, `tracing` for logs.
- Write idiomatic Rust.
- Every kernel exists for every architecture: the CPU and each supported GPU architecture.
- Keep unit tests in their own file (`src/foo/tests.rs`, declared with `#[cfg(test)] mod tests;`), apart from the code.
- Test our code, not that a library works.
- A new test that needs a GPU goes into `.github/needs-gpu.txt` by its full name: CI has no GPU and skips the tests named there.
- Putting work off is fine, but only with a `// TODO:` comment in the place where the change was skipped; `grep '// TODO:'` is the list.
- No merge commits only clean fast forward, rebaser then FF merge.

## Optimisations

An optimisation made for one model or quantisation, once stable, goes to every other one that benefits, and so does what was learned from it. The task is complete when it is in all of those places, or a `// TODO:` comment marks each one left for later.

## Tracing

- Find where time goes with yas's probes, in a build with `--features probes`: `sudo bpftrace -q -p <pid> tools/trace/lanes.bt > lanes.json`, attached by pid during the load so GPU work is timed too; open it in ui.perfetto.dev.
- Attach only the probes the question needs.
- Compare speeds only between untraced runs, repeated under the same setup: the probes slow the host's work.
