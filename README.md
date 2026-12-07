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
scripts/compose.sh run --rm doculib-api python -m doculib.meta status   # a job
docker logs doculib-api
```

The pilot, in order (each step can be rerun and continues where it stopped):

```bash
uv run python -m doculib.pilot harvest    # --everything for the full slice
uv run python -m doculib.pilot build
uv run python -m doculib.pilot index      # --sync-editions after the editions rule changes
uv run python -m doculib.pilot report
```

The search endpoint is the `doculib-api` container (port 8100); rebuild it with the first
command above, and read its log with `docker logs doculib-api`.

The judge, from the command line (`--json` for the whole result, `--edition public`,
`--model claude-haiku-5-5` or `--model gpt-6-luna`):

```bash
uv run python -m doculib.judge "Has an inhibitor of DnaN shown activity against non-replicating M. tuberculosis?"
```

It reads `OPENROUTER_API_KEY` (for Jev) and `ANTHROPIC_API_KEY` from `~/.config/doculib/env`
(`KEY=value` lines; `chmod 600`), or from the environment. For Claude, `ant auth login` works in
place of a key. Every decision is cached in MongoDB's `decisions` collection, so
asking again costs nothing.

`data/` holds everything fetched and built, and is not in git.

## Models

Each model step runs on the model its setting names: `DOCULIB_CLAIM_MODEL` types the claim,
`DOCULIB_JUDGE_MODEL` judges the passages and `DOCULIB_SUMMARY_MODEL` writes the summary. The
judge is `gpt-6-luna` and the others `claude-opus-5-5` unless set, as a `KEY=value` line in
`~/.config/doculib/env` or in the environment; the environment wins. A name starting `claude-` runs on Anthropic, one starting
`gpt-` on OpenAI. The names doculib runs are those with an effort and a price in `config.py`,
today `claude-opus-5-5`, `claude-haiku-5-5` and `gpt-6-luna`; any other name stops the server
at start, naming the setting. Once any setting names a `gpt-` model, put `OPENAI_API_KEY` in the
env file too.

These settings are the server's defaults. The page's Settings panel picks the model of each
step for that browser, and a request can do the same: `claim_model` and `judge_model` in the
body of `POST /claims/support` (and its `/stream`), `model` in `POST /claims/summarize`.
`GET /models` lists the names a request may use, their prices and the server's defaults; any
other name is a 422.

Every answer is cached, so a question asked again costs nothing. To ask it afresh, tick Skip the
cache in the page's Settings, or send `"fresh": true` with `POST /claims/support` (or its
`/stream`) and `POST /claims/summarize`: every step is asked again at full price and its answers
replace the stored ones. A fresh ask of one of the experiment's claims is refused (409), since
its stored answers are the experiment's yardstick.

The page writes the summary as soon as the answer is in. The summary begins with the answer the
sources give: Yes, Probably Yes, No, Probably No or Insufficient Data (a `label` line in the
stream of `POST /claims/summarize`). Its at most 40 sources are taken from each side in turn,
and `found` tells it how many passages each side has. `effort` (`medium`, the default, or
`high`) sets how hard the summary's model reasons; the page offers gpt-6-luna at high effort.

Every paid model call is recorded in the `calls` table whatever came back, so an answer's
`cost.usd` also counts the calls that were refused, cut off or failed.

Experimental: with `"reread_flagged": true` in `POST /claims/support` (or its `/stream`), each
passage of a full-text paper that the judge flagged because it does not state the entity,
organism or conditions is judged again with its whole paper attached, before the answer is
done; the new verdict replaces the first, and the item's `reread` says what it was and which
paper lines settled it. The stream sends `rereading` (papers, passages) and then a `reread`
line per passage; `counts.reread` tallies the outcomes. Off unless asked; the page's Settings
tick it under Experimental by default.

`GET /papers/{pmid}/pdf-link` says where a paper's PDF may be found, for the reader's own
browser to open with their own access: its PMC page, a PDF link from Crossref, ScienceDirect's
PDF, PubMed's publisher link, its DOI or its PubMed record, the first that answers. doculib
downloads nothing from a publisher. The page lists the abstract-only papers behind an answer
under More evidence required, each with Add its PDF and an experimental Open PDF.

To try another model as the judge against the stored Opus verdicts of the experiment
(`--effort` sets its reasoning effort; `judge` starts no further claim once it has spent
`--max-usd`, $10 by default; `compare` writes its table to `data/experiment/`):

```bash
uv run python -m doculib.experiment judge --model gpt-6-luna
uv run python -m doculib.experiment compare --model gpt-6-luna
```

## Shared site

With none of these set, doculib is a site for one lab on its own machine, as above. Set, they
make a site to share: who may sign in, how many questions each may ask, and which parts of the
page are offered. Each is read at start, from the environment or the env file; a malformed value
stops the server, naming the setting.

| Setting | Default | What it does |
|---|---|---|
| `DOCULIB_SETTINGS` | `on` | `off` drops the Settings panel and `GET /models`: every model, the cache and the re-read are the server's. |
| `DOCULIB_ADD_PAPER` | `on` | `off` drops Add a paper and the `/papers/{pmid}/pdf` routes. Open PDF stays. |
| `DOCULIB_REVIEW` | `on` | `off` drops LLM cross validation and `POST /claims/review`. It must be `off` with ORCID sign-in. |
| `DOCULIB_SECRET` | | Signs the sign-in cookies. |
| `DOCULIB_ORCID_CLIENT_ID` | | The site's ORCID client. |
| `DOCULIB_ORCID_CLIENT_SECRET` | | Its secret. |
| `DOCULIB_PUBLIC_URL` | | The site's address, as `https://doculib.example.org`; ORCID returns to `{DOCULIB_PUBLIC_URL}/auth/orcid/callback`. |
| `DOCULIB_ORCID_BASE` | `https://orcid.org` | `https://sandbox.orcid.org` to try sign-in against ORCID's sandbox. |
| `DOCULIB_ASK_PER_DAY` | `5` | Questions each signed-in visitor may ask in any 24 hours. |
| `DOCULIB_COLLABORATOR_PER_DAY` | `50` | The same, for a collaborator. |
| `DOCULIB_OPEN_PER_DAY_TOTAL` | `15` | Questions everyone who is not a collaborator may ask in any 24 hours, together. |
| `DOCULIB_COLLABORATORS` | | Collaborators' ORCID iDs, comma-separated. |
| `DOCULIB_FOOTER_LINKS` | | A JSON list of `{"label": …, "url": "https://…"}`, shown at the foot of the page. |

ORCID sign-in is on when the four settings from `DOCULIB_SECRET` to `DOCULIB_PUBLIC_URL` are all
set; some but not all is a start error. With it on, every question needs a sign-in (only the
`/authenticate` scope is asked for: the iD and nothing else), the routes the page does not use
(`GET /search`, `GET /papers/{paper_id}`, plain `POST /claims/support`, the API docs) are not
served, and a summary is of the visitor's own answer, its text taken from the stored answer, at
most two to an answer. Every question counts against the allowance, from the cache or not. A
refused question is a 429 that says when the next opens.

The API runs as one process: the allowance is counted under one lock in that process.

`GET /health` answers once the database does. `GET /me` tells the page which parts this site
offers, and who is signed in with how many questions left.

## Licence

MIT; see `LICENSE`.
