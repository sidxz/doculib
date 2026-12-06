#!/usr/bin/env bash
# docker compose for doculib, with the env file; after `up`, every listener on doculib's ports
# must be 127.0.0.1, else the containers are stopped. A port that cannot be checked counts as
# exposed: the guard fails closed.
set -euo pipefail
cd "$(dirname "$0")/.."
compose() { docker compose --env-file "$HOME/.config/doculib/env" "$@"; }
refuse() { echo "$*" >&2; compose stop; exit 1; }
compose "$@"
if [[ "${1:-}" == up ]]; then
  for p in 8100 6343 27027; do
    out=$(ss -ltnH "sport = :$p") || refuse "ss failed, so port $p is unchecked"
    while read -r line; do
      [[ -z "$line" || "$(awk '{print $4}' <<<"$line")" == "127.0.0.1:$p" ]] ||
        refuse "port $p listens beyond 127.0.0.1: $line"
    done <<<"$out"
  done
fi
