#!/usr/bin/env bash
# Do not root the prover's unused browser entropy bindings in the reader.
set -eu
args=()
while (( $# )); do
    if [[ $1 == --export ]]; then
        case "$2" in input|init_key|verify|main) args+=("$1" "$2");; esac
        shift 2
    else
        args+=("$1")
        shift
    fi
done
exec rust-lld "${args[@]}"
