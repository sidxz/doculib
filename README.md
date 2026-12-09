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

The server is `doculib serve` (the container runs it); it is the only command the `doculib`
program has. Nothing on the command line calls a model.

## Settings

Set in `~/.config/doculib/env` (`KEY=value` lines; `chmod 600`) or the environment. Sign-in
is required, and the server will not start without all of these:

- `DOCULIB_SECRET`: the secret that signs the session cookie and encrypts every saved model key.
  Changing it makes the saved keys unreadable: each person enters theirs again.
- `DOCULIB_ORCID_CLIENT_ID` and `DOCULIB_ORCID_CLIENT_SECRET`: the ORCID application.
- `DOCULIB_PUBLIC_URL`: the address the site is served at.
- `DOCULIB_COLLABORATORS`: the ORCID iDs that may sign in.

The one flag is `DOCULIB_ADD_PAPER` (`on` or `off`, default `on`): whether people may add
their own papers.

Model keys are not settings. Each person adds their own under Settings in the app, and the
server refuses to start if any `ANTHROPIC_*`, `OPENAI_*` or `OPENROUTER_*` variable is set in the
env file or the environment.

To move one person's uploads to another iD, run `python -m doculib.tools.owner --from OLD
--to NEW` (a second run changes nothing).

`data/` holds everything fetched and built. Every decision is cached in MongoDB's `decisions`
collection, so asking again costs nothing.

## API

The API is under `/v1`; the page, `/health` and ORCID sign-in are at the root. `openapi.json` is
the contract: every route, every response, and each NDJSON stream's events. It describes the
whole API; a deployment's settings may leave parts of it off, and `GET /v1/me` says which. Within
`/v1` changes are additive only; a change that breaks a client goes to `/v2`. After changing the
API, regenerate the contract (the tests fail until it matches):

```bash
make openapi > openapi.json
```

## Develop

```bash
make check    # ruff, the format, mypy, the import rules and the tests, as CI runs them
```

The tests need the `doculib-mongo` container up.

## Licence

MIT; see `LICENSE`.
