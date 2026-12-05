# doculib

doculib takes a claim or a question and returns the passages in the scientific literature that
support or refute it. It starts with a tuberculosis corpus built from open sources: PubMed
records and the PMC open-access bucket. Each paper is a folder of numbered sentences, indexed
in SQLite and in Qdrant for hybrid (dense and BM25) passage search.

## Run

Qdrant, in its own container on localhost only:

```bash
docker run -d --name doculib-qdrant -p 127.0.0.1:6343:6333 -v doculib-qdrant:/qdrant/storage qdrant/qdrant:v1.20.3
```

The pilot, in order (each step can be rerun and continues where it stopped):

```bash
uv run python -m doculib.pilot harvest    # --everything for the full slice
uv run python -m doculib.pilot build
uv run python -m doculib.pilot index      # --sync-editions after the editions rule changes
uv run python -m doculib.pilot report
```

The search endpoint:

```bash
uv run uvicorn doculib.api:app --port 8100
```

The judge, from the command line (`--json` for the whole result, `--edition public`,
`--model claude-haiku-5-5`):

```bash
uv run python -m doculib.judge "Has an inhibitor of DnaN shown activity against non-replicating M. tuberculosis?"
```

It reads `OPENROUTER_API_KEY` (for Jev) and `ANTHROPIC_API_KEY` from `~/.config/doculib/env`
(`KEY=value` lines; `chmod 600`), or from the environment. For Claude, `ant auth login` works in
place of a key. Every decision is cached in the `decisions` table of `data/corpus.sqlite`, so
asking again costs nothing.

`data/` holds everything fetched and built, and is not in git.
