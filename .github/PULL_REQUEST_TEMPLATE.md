## What changed, and why

<!-- One paragraph. The reason, not a restatement of the diff. -->

## What was run

<!-- Commands, and the numbers they printed. A number without its command is not evidence. -->

```
cargo fmt --all -- --check
bash scripts/check-hotpath.sh
bash scripts/check-docs.sh
cargo test --release --lib
aislop ci
```

## Not verified

<!-- What this change does not prove, and why. Write "nothing" only if it is true. -->
