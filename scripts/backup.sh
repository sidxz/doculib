#!/usr/bin/env bash
# Nightly backup of what cannot be rebuilt: every Mongo collection but the rebuilt papers, and data/ minus raw/ and papers/.
# Usage: scripts/backup.sh [DEST]   (default /data-1/doculib-backups)
set -euo pipefail
PATH=/usr/local/bin:/usr/bin:/bin   # cron's PATH is minimal; docker is in /usr/local/bin

DEST=${1:-/data-1/doculib-backups}
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
DAY=$(date +%F)
TMP=$DEST/.tmp-$DAY-$$

fail() { echo "$(date -Is) backup failed: $1" >&2; exit 1; }
trap 'rm -rf "$TMP"' EXIT
trap 'fail "line $LINENO"' ERR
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

# Set an earlier run of the same day aside, move the new folder in, then drop the old one.
OLD=$DEST/.old-$DAY-$$
if [ -e "$DEST/$DAY" ]; then mv "$DEST/$DAY" "$OLD" || fail "cannot set aside $DEST/$DAY"; fi
if ! mv "$TMP" "$DEST/$DAY"; then
  [ ! -e "$OLD" ] || mv "$OLD" "$DEST/$DAY" || true
  fail "cannot move into $DEST/$DAY"
fi
rm -rf "$OLD"

# Keep the newest 14 dated folders; nothing else in DEST is touched.
find "$DEST" -mindepth 1 -maxdepth 1 -type d -regextype posix-extended \
  -regex '.*/[0-9]{4}-[0-9]{2}-[0-9]{2}' | sort -r | tail -n +15 | xargs -r rm -rf

echo "$(date -Is) backup ok: $DEST/$DAY"
