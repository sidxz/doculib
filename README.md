# doculib

doculib takes a claim or a question and returns the passages in the scientific literature that
support or refute it. It starts with a tuberculosis corpus built from open sources: PubMed
records and the PMC open-access bucket. Each paper is a folder of numbered sentences, stored
in MongoDB and indexed in Qdrant for hybrid (dense and BM25) passage search.

## Run

Qdrant, MongoDB and the API run as the `doculib` compose project, every port on 127.0.0.1
only. Start them with `scripts/compose.sh` (never plain `docker compose`, never `docker stack
deploy`); it needs `~/.config/doculib/env`:

```bash
scripts/compose.sh up -d --build doculib-api     # build and (re)start; brings up Qdrant and MongoDB
scripts/compose.sh run --rm doculib-api python -m doculib.tools.meta status   # a job
docker logs doculib-api
```

The pilot, in order (each step can be rerun and continues where it stopped):

```bash
uv run python -m doculib.tools.pilot harvest    # --everything for the full slice
uv run python -m doculib.tools.pilot build
uv run python -m doculib.tools.pilot index      # --sync-editions after the editions rule changes
uv run python -m doculib.tools.pilot report
```

The search endpoint is the `doculib-api` container (port 8100); rebuild it with the first
command above, and read its log with `docker logs doculib-api`.

The judge, from the command line (`--json` for the whole result, `--edition public`,
`--model claude-haiku-5-5` or `--model gpt-6-luna`):

```bash
uv run python -m doculib.tools.judge "Has an inhibitor of DnaN shown activity against non-replicating M. tuberculosis?"
```

It reads `OPENROUTER_API_KEY` (for Jev) and `ANTHROPIC_API_KEY` from `~/.config/doculib/env`
(`KEY=value` lines; `chmod 600`), or from the environment. For Claude, `ant auth login` works in
place of a key. Every decision is cached in MongoDB's `decisions` collection, so
asking again costs nothing.

`data/` holds everything fetched and built.
## Licence

MIT; see `LICENSE`.
