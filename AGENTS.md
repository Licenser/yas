# AGENTS.md

- Be performance conscious.
- Give values with meaning their own types (`TokenId`, `TokenCount`), not bare `usize` or `u32`.
- Use the common crates: `thiserror` for errors, `clap` for arguments, `serde` for JSON, `axum` for HTTP, `tracing` for logs.
- Write idiomatic Rust.
- Keep unit tests in their own file (`src/foo/tests.rs`, declared with `#[cfg(test)] mod tests;`), apart from the code.
- Test our code, not that a library works.
- Run the tests with `cargo nextest run`.
