#!/usr/bin/env bash
# docker compose for doculib, with the env file; after `up`, every listener on doculib's ports
# must be 127.0.0.1, else the containers are stopped.
set -euo pipefail
cd "$(dirname "$0")/.."
compose() { docker compose --env-file "$HOME/.config/doculib/env" "$@"; }
compose "$@"
if [[ "${1:-}" == up ]]; then
  for p in 8100 6343 27027; do
    while read -r line; do
      if [[ "$(awk '{print $4}' <<<"$line")" != "127.0.0.1:$p" ]]; then
        echo "port $p listens beyond 127.0.0.1: $line" >&2
        compose stop
        exit 1
      fi
    done < <(ss -ltnH "sport = :$p")
  done
fi
