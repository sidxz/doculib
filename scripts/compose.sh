#!/usr/bin/env bash
# docker compose for doculib, with the env file; after `up`, every listener on doculib's ports
# and every published port binding of its containers must be 127.0.0.1, else the containers are
# stopped. A port that cannot be checked counts as exposed: the guard fails closed.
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
  ids=$(compose ps -q) || refuse "compose ps failed, so the port bindings are unchecked"
  # an empty HostIp is every interface
  hosts=$(docker inspect --format '{{range $p, $b := .HostConfig.PortBindings}}{{range $b}}{{printf "%s %q\n" $p .HostIp}}{{end}}{{end}}' $ids) ||
    refuse "docker inspect failed, so the port bindings are unchecked"
  bad=$(grep -v ' "127.0.0.1"$' <<<"$hosts" || true)
  [[ -z "$bad" ]] || refuse "a port is published beyond 127.0.0.1: $bad"
fi
