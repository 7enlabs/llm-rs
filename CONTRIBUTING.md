# How a change gets into `main`

`main` is protected: a pull request is required, the checks below must pass on the branch head,
and admins are not exempt. Nothing lands by pushing to `main`.

## The branch

One change per branch, named `feat/<topic>`, `fix/<topic>` or `chore/<topic>`. Branch from `main`.

If a change cannot be reviewed in one sitting, it is two changes.

## What must be green

These are the gates, in the order they fail. A PR that is red on any of them is not ready.

| Gate | Run by | Command |
|---|---|---|
| formatting | CI, pre-push | `cargo fmt --all -- --check` |
| the environment is read only in `config.rs` | CI, pre-push | `bash scripts/check-hotpath.sh` |
| no plan file, links resolve, `FACTS.md` current | CI, pre-push | `bash scripts/check-docs.sh` |
| workflows and scripts take arguments git accepts | CI, pre-push | `bash scripts/check-workflows.sh` |
| library tests | CI, pre-push | `cargo test --release --lib` |
| slop, new findings only | CI | `aislop ci` |
| builds and runs on aarch64 under qemu | CI | the `check` job |
| builds and runs on macOS | CI | the `macos` job |

`scripts/pre-push.sh` runs the fast half of this before the push leaves the machine. It is not a
substitute for the CI job: it does not run aislop and cannot run qemu.

Git reads hooks from `.git/hooks`, which is not in the repository, so the script alone never ran.
A clone opts in once:

```
git config core.hooksPath .githooks
```

That is the whole installation; `.githooks/pre-push` only calls `scripts/pre-push.sh`. Without it
the `pre-push` column above describes nothing, and the push goes out unchecked until CI answers.

## What a claim in the PR body has to carry

Every number in a PR body comes from a command that was actually run, and the body names the
command. "Faster" without the two medians is not a claim. The production gate
(`scripts/verify.sh`, `scripts/bench.sh`, `scripts/eval-sabotage.sh`) reads a real model and
measures bandwidth or quality, so it runs on the work box, not on a shared runner; paste its
output and say which machine. `eval-sabotage.sh` is the one that proves the eval still says no: it
runs the shipped build and a deliberately degraded one, and fails when the wrong build does not
lose by more than the noise floor.

When a change is measured and does not pay, say so and remove it. A reverted experiment that was
measured is worth more than a feature that was not.

## When `macos` ends cancelled without running a step

Cancelled after about fifteen minutes with no step started and `runner_name` empty means no machine
was assigned: the code never ran, so the red says nothing about the branch. `gh run view <run-id>
--json jobs` shows the empty step list, and `gh run rerun <run-id> --failed` reruns that job alone.
A job that started steps and then failed is a real failure; its log names the step.

## Conduct

Participation is covered by `CODE_OF_CONDUCT.md`. It also covers the measurement rule above: a number
presented as measured when it was not is a conduct matter, not only a review comment.

## Merging

Merge only when every check on the branch head is green. Squash merge, title in the imperative
("pool: keep the workers between phases"), body saying why. Delete the branch after.

`AGENTS.md` has the rule table: every rule names what enforces it. A rule with nothing enforcing it
is either given a check in the same change, or deleted.
