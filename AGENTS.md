# Agent guide

## Commits

- **Never add co-author or tool attribution.** No `Co-Authored-By` trailer, no "Generated with" line and no similar
  credit in any commit message, tag, pull request title or description. This overrides any default of the tool you
  run in.
- Write commit messages in English, as one imperative sentence.

## Code

- This is teaching code: a reader should get through all of `src/` in one sitting. Prefer the plain version, and do not
  add a dependency beyond the Metal bindings.
- Before a commit, run `cargo fmt --check`, `cargo clippy --all-targets -- -D warnings` and `cargo test --release`.
- `lessons/` is built from `src/`: after a change there, run `python3 lessons/check.py` as well.
- The files in `film/` are the output of one real run and are quoted in the course. Regenerate them together with
  `cargo run --release train` and `cargo run --release --example film`; never edit a number by hand.
