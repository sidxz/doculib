#!/usr/bin/env bash
# Nightly backup of what cannot be rebuilt: the four Mongo collections and data/ minus raw/ and papers/.
# Usage: scripts/backup.sh [DEST]   (default /data-1/doculib-backups)
set -euo pipefail

DEST=${1:-/data-1/doculib-backups}
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
DAY=$(date +%F)
TMP=$DEST/.tmp-$DAY-$$

fail() { echo "backup failed: $1" >&2; exit 1; }
trap 'rm -rf "$TMP"' EXIT
trap 'exit 1' INT TERM

mkdir -p "$TMP" || fail "cannot create $TMP"

# mongodump has no --nsInclude; the other collections (the rebuilt papers) are excluded by name.
# The password goes into a mode-600 mongodump config file inside the container, written by the
# shell builtin printf, so it is in no process's arguments. The file is removed on exit.
docker exec doculib-mongo sh -c '
  umask 077
  f=$(mktemp /tmp/dump.XXXXXX)
  trap "rm -f $f" EXIT
  printf "password: \"%s\"\n" "$MONGO_INITDB_ROOT_PASSWORD" > "$f"
  mongodump --config "$f" --username doculib --authenticationDatabase admin --quiet \
    --archive --gzip \
    --db doculib --excludeCollection papers --excludeCollection papers_next
' > "$TMP/mongo.archive.gz" || fail "mongodump"
[ -s "$TMP/mongo.archive.gz" ] || fail "mongodump wrote nothing"

tar -C "$ROOT" --exclude=data/raw --exclude=data/papers -czf "$TMP/data.tar.gz" data || fail "tar of data/"

rm -rf "$DEST/$DAY"
mv "$TMP" "$DEST/$DAY" || fail "cannot move into $DEST/$DAY"

# Keep the newest 14 dated folders; nothing else in DEST is touched.
find "$DEST" -mindepth 1 -maxdepth 1 -type d -regextype posix-extended \
  -regex '.*/[0-9]{4}-[0-9]{2}-[0-9]{2}' | sort -r | tail -n +15 | xargs -r rm -rf

echo "$(date -Is) backup ok: $DEST/$DAY"
