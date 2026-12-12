#!/usr/bin/env bash
# Kept as a thin entry point: the CI job and the pre-push step that call it are
# renamed in a follow-up that needs the workflow scope. The checks live in check-docs.sh.
exec bash scripts/check-docs.sh
