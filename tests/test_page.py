import base64
import hashlib
import re
from pathlib import Path

from conftest import ROOT_PATHS, SIGNIN_SITE, TEST, make_app, served
from fastapi.testclient import TestClient

from doculib.web.app import create_app
from doculib.web.deps import AGREEMENT
from doculib.web.site import Site

PAGE = Path(__file__).parent.parent / "src" / "doculib" / "static" / "index.html"


def test_the_page_is_served():
    r = TestClient(make_app()).get("/")
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/html")
    for hook in ('id="claim"', "/v1/claims/support/stream", "/v1/claims/summarize", 'role="tab"'):
        assert hook in r.text


def test_the_page_runs_its_own_script_and_umami_only_where_it_is_set():
    html = PAGE.read_text(encoding="utf-8")
    assert html.count("<script") == 1  # the policy lets in one inline script, by its hash
    script = re.search(r"<script>(.*?)</script>", html, re.DOTALL).group(1)
    digest = base64.b64encode(hashlib.sha256(script.encode()).digest()).decode()

    def policy(site):
        app = make_app(site=site)
        return TestClient(app).get("/").headers["content-security-policy"]

    plain = policy(Site())
    assert f"script-src 'sha256-{digest}';" in plain and "connect-src 'self';" in plain
    assert "frame-ancestors 'none'" in plain
    counted = policy(Site(analytics={"src": "https://stats.example.org/s.js", "website_id": "w"}))
    assert f"script-src 'sha256-{digest}' https://stats.example.org;" in counted
    assert "connect-src 'self' https://stats.example.org;" in counted


def test_the_page_never_parses_api_text_as_html():
    html = PAGE.read_text(encoding="utf-8")
    assert not re.search(r"innerHTML|outerHTML|insertAdjacentHTML|document\.write", html)


def test_the_page_fetches_nothing_from_another_host():
    html = PAGE.read_text(encoding="utf-8")
    assert not re.findall(r"""src=["']https?://""", html)
    hosts = set(re.findall(r"""href=["'](https?://[^/"']+)""", html))
    # links to PMC, PubMed and doi.org are built in script; in markup, only the terms and where
    # to get a key, each opened in a tab of its own
    assert hosts == {
        "https://docustore.io",
        "https://console.anthropic.com",
        "https://platform.openai.com",
    }
    assert html.count('target="_blank" rel="noopener"') >= 4


def test_the_page_names_the_judge_not_claude():
    html = PAGE.read_text(encoding="utf-8")
    render_foot = html[html.index("function renderFoot") :]
    assert "servedAs(model, s.model)" in render_foot[: render_foot.index("\n}\n")]
    assert '["judge", "Judges passages"]' in html
    assert not re.search(
        r"Claude's note|as Claude rates it|each read by\s+Claude"
        r"|Claude has not given|Claude marked no evidence",
        html,
    )


def test_the_page_lets_a_person_choose_each_steps_model():
    html = PAGE.read_text(encoding="utf-8")
    for step in ("claim", "judge", "summary"):
        assert f'id="{step}-model" data-step="{step}"' in html
    assert 'fetch("/v1/models")' in html
    assert 'claim_model: chosen("claim"), judge_model: chosen("judge")' in html
    assert 'model: chosen("summary")' in html


def test_cross_validation_is_off_until_it_is_ticked():
    html = PAGE.read_text(encoding="utf-8")
    assert '<input type="checkbox" id="cross-validate">' in html  # no `checked`
    assert "saved.crossCheck === true" in html and "saved.crossWeb !== false" in html
    assert '<input type="checkbox" id="review-web" checked>' in html
    assert 'if (finished && summaryText && $("cross-validate").checked) reviewAnswer();' in html


def test_the_page_can_skip_the_cache_for_an_ask_its_summary_and_its_review():
    html = PAGE.read_text(encoding="utf-8")
    assert '<input type="checkbox" id="fresh">' in html
    assert html.count('fresh: $("fresh").checked') == 3


def test_the_page_summarizes_by_itself_shows_the_label_and_offers_luna_at_high_effort():
    html = PAGE.read_text(encoding="utf-8")
    assert "summarize();  // always: no click needed" in html
    assert '<p id="summary-label" hidden></p>' in html and 'ev.event === "label"' in html
    assert 'const HIGH_EFFORT = ["gpt-6-luna"];' in html and 'effort: effortOf("summary")' in html
    assert "found: Object.fromEntries" in html


def test_the_page_shows_progress_a_skeleton_and_the_questions_cost():
    html = PAGE.read_text(encoding="utf-8")
    assert '<progress id="progress-bar"' in html and "showProgress();" in html
    assert 'className: "skeleton"' in html and "summarizing && !summaryText" in html
    assert '<div id="foot" class="foot" hidden></div>' in html
    assert '"This question"' in html and '["Dropped by Jev", c.dropped]' in html
    assert 'id="gate"' not in html and "hand-checked" not in html


def test_the_header_shows_what_the_persons_keys_paid_for_and_settings_holds_their_budget():
    html = PAGE.read_text(encoding="utf-8")
    words = " ".join(html.split())
    assert '<a id="usage" class="usage" href="/settings" hidden>' in html
    assert 'id="usage-fill"' in html and html.index('id="usage"') < html.index('id="add-paper"')
    assert (
        "Set a budget to track your AI costs. Costs are approximate, check with your provider"
        " for actual usage."
    ) in words
    assert 'id="budget-usd"' in html and 'id="budget-reset"' in html
    for reset in ("weekly", "monthly", "never"):
        assert f'<option value="{reset}"' in html
    assert "Intl.DateTimeFormat().resolvedOptions().timeZone" in html
    # the bar replaces the tab's own running total, and follows every paid step
    assert "Cumulative Session Cost" not in html and "spend(" not in html
    assert "sessionStorage.getItem(SESSION_COST)" not in html
    for paid in ("ask(claim)", "summarize()", "reviewAnswer()", "addPdf(pmid, file)"):
        body = html[html.index(f"async function {paid} {{") :]
        body = body[: body.index("\n}\n")]
        # once it settles, ok or not: a step that failed was still billed
        assert "loadUsage();" in body[body.index("} catch (e) {") :], paid
    assert ".budget .how" in html  # the budget's help line looks like the providers'


def test_the_page_maps_supporting_and_refuting_papers_by_year():
    html = PAGE.read_text(encoding="utf-8")
    assert '<section id="years" hidden aria-labelledby="years-h">' in html
    assert "renderYears();" in html and 'el("th", { scope: "row" }' in html
    assert "color-mix(in oklab, ${color}" in html  # each side's own theme colour, both modes


def test_a_passage_shows_whole_and_the_reviewers_note_in_bold():
    html = PAGE.read_text(encoding="utf-8")
    assert "const whole = !shortPassages.has(item.passage_id);" in html
    assert '"DocuLib Reviewer\'s Note:"), " ",\n        el("strong", {}, item.note))' in html


def test_the_page_says_when_an_answer_and_its_summary_came_from_the_cache():
    html = PAGE.read_text(encoding="utf-8")
    assert (
        '<p id="cache-note" class="notice" role="status" hidden></p>' in html
        and "renderCacheNote();" in html
    )
    assert "fromCache(j.cached_at)" in html and "fromCache([ev.created_at, ev.created_at])" in html


def test_the_page_adds_and_removes_a_paper():
    html = PAGE.read_text(encoding="utf-8")
    assert '<details class="settings menu" id="add-paper">' in html
    for hook in (
        'id="add-pmid"',
        'id="add-file"',
        'id="add-go"',
        'id="add-force"',
        'id="add-status"',
        'id="add-remove"',
        'accept="application/pdf,.pdf"',
    ):
        assert hook in html
    assert "`/v1/papers/${pmid}/pdf`" in html and 'params.append("anyway", x)' in html
    assert "/pdf/stream?${params}" in html and 'id="add-steps"' in html
    assert 'method: "PUT", headers: { "content-type": "application/pdf" }' in html
    assert 'inboxCall("DELETE", addPmid)' in html and 'inboxCall("GET", pmid)' in html
    assert '<button type="button" class="plain" id="add-check">Check</button>' in html
    for outcome in ("abstract_only", "new"):  # what Check can answer beyond what Add does
        assert f"  {outcome}: " in html
    for outcome in (
        "added",
        "already_full_text",
        "not_tb",
        "mismatch",
        "unknown_pmid",
        "unreadable",
        "no_text",
        "removed",
    ):
        assert f"  {outcome}: " in html  # a message for every outcome the server gives


def test_the_page_offers_the_whole_paper_reread_as_an_experimental_setting_ticked_by_default():
    html = PAGE.read_text(encoding="utf-8")
    settings = html[html.index('<details class="settings menu" id="settings">') :]
    settings = settings[: settings.index("</details>")]
    assert ">Experimental<" in settings
    assert '<input type="checkbox" id="reread" checked>' in settings
    assert settings.index(">Experimental<") < settings.index('id="reread"')
    assert 'reread_flagged: $("reread").checked' in html
    assert "saved.reread !== false" in html  # ticked when nothing is saved


def test_the_page_shows_the_reread_phase_each_change_and_its_tally():
    html = PAGE.read_text(encoding="utf-8")
    assert "  rereading(ev) {" in html and "  reread(ev) {" in html
    assert "rereadTotal\n    ? rereadText()" in html
    assert '["reread", "Re-reads flagged passages"]' in html
    assert "rereadNode(item)," in html and '"Re-read with the whole paper"' in html
    assert "though it cites no line of the paper" in html  # never "settles it" on no line


def test_the_page_lists_abstract_only_papers_after_the_near_misses():
    html = PAGE.read_text(encoding="utf-8")
    assert (
        html.index('id="tab-near_misses"')
        < html.index('id="tab-more" data-tab="more"')
        < html.index('id="tab-unjudged"')
    )
    assert ">More evidence required <span" in html
    assert 'more: "Every paper behind this answer has its full text."' in html
    assert "!item.provisional && !item.paper.has_fulltext" in html  # judged items, abstract only
    assert '"abstract only")' in html  # the badge on a card


def test_open_pdf_opens_its_tab_in_the_click_and_an_add_offers_ask_again():
    html = PAGE.read_text(encoding="utf-8")
    open_pdf = html[html.index("async function openPdf") :]
    open_pdf = open_pdf[: open_pdf.index("\n}\n")]
    assert open_pdf.index('window.open("", "_blank")') < open_pdf.index("await fetch(")
    assert "fetch(`/v1/papers/${pmid}/pdf-link`)" in open_pdf and "addFor(pmid)" in open_pdf
    for label in (
        'button("Add its PDF", "add"',
        'button("Open PDF", "open"',
        '"experimental")',
        'button("Ask again", "again"',
    ):
        assert label in html
    assert 'if (out?.outcome === "added") {\n    addedPmids.add(pmid);' in html


def test_one_bar_runs_through_judging_and_rereading_and_is_seen_full():
    html = PAGE.read_text(encoding="utf-8")
    # one scale for both phases: the flagged verdicts so far stand in for the re-reads to come
    assert "judged + rereadDone, toJudge + (rereadTotal || rereadExpected)" in html
    assert "if (rereadAsked && willReread(ev.item)) rereadExpected += 1;" in html
    assert "setProgress(rereadDone, rereadTotal" not in html  # never back to the start
    end = html[html.index("if (!ended) showError(DROPPED);") : html.index("const ON_EVENT")]
    assert '$("progress-bar").value = $("progress-bar").max;' in end
    assert "progressTimer = setTimeout(() => setProgress(null)" in end


def test_an_add_clears_the_pmid_and_file_and_the_panel_offers_ask_again():
    html = PAGE.read_text(encoding="utf-8")
    assert '<button type="button" class="plain" id="add-again" hidden>Ask again</button>' in html
    add = html[html.index("async function addPdf") : html.index("async function inboxCall")]
    added = add[add.index('if (out?.outcome === "added") {') :]
    assert added.index('$("add-pmid").value = "";') < added.index("}")
    assert added.index('$("add-file").value = "";') < added.index("}")
    assert '$("add-again").hidden = !(adding && out.outcome === "added" && answer);' in html


def test_the_more_evidence_tab_follows_the_sort():
    html = PAGE.read_text(encoding="utf-8")
    rows = html[html.index("function wanted()") : html.index("function wantedNode")]
    assert "pairs.sort(([, a], [, b]) => SORTS[sortBy](a, b));" in rows  # across every side


def test_remove_is_hidden_for_now():
    html = PAGE.read_text(encoding="utf-8")
    assert '<button type="button" class="plain" id="add-remove" hidden>Remove</button>' in html
    assert '$("add-remove").hidden = remove === null;' not in html  # never shown
    assert "Remove takes it out again" not in html


def test_ask_again_closes_the_panel_and_asks_in_view():
    html = PAGE.read_text(encoding="utf-8")
    again = html[html.index("function askAgain()") :]
    again = again[: again.index("\n}\n")]
    for step in (
        '$("add-paper").open = false;',
        "claimBox.value = answer.claim;",
        'form.scrollIntoView({ block: "start" });',
        "ask(answer.claim);",
    ):
        assert step in again
    assert '$("add-again").addEventListener("click", askAgain);' in html
    assert 'button("Ask again", "again", askAgain)' in html


def test_the_add_panel_opens_the_pdf_of_the_pmid_entered():
    html = PAGE.read_text(encoding="utf-8")
    row = html[html.index('id="add-check">Check</button>') : html.index('id="add-drop"')]
    assert 'id="add-open">Open PDF' in row
    assert '<span class="exp" aria-hidden="true" title="Experimental">!</span>' in row
    assert '<span class="sr-only">(experimental)</span>' in row
    handler = html[html.index('$("add-open").addEventListener("click"') :]
    handler = handler[: handler.index("\n});\n")]
    assert "pmidOf()" in handler and "openPdf(pmid)" in handler


def test_neutral_passages_have_the_last_tab():
    html = PAGE.read_text(encoding="utf-8")
    assert (
        html.index('id="tab-more"')
        < html.index('id="tab-unjudged"')
        < html.index('id="tab-neutral" data-tab="neutral"')
    )
    assert 'neutral: "No passage was judged neutral."' in html
    assert "neutral: answer.neutral," in html
    assert '![...BUCKETS, "neutral"].includes(item.bucket)' in html  # its own tab, not unjudged
    assert '![...BUCKETS, "unjudged"].some((k) => lists[k].length)' in html  # still "no evidence"


def test_the_page_reads_me_and_applies_it():
    html = PAGE.read_text(encoding="utf-8")
    assert 'fetch("/v1/me")' in html and "function applySite(me)" in html


def test_the_page_offers_orcid_sign_in_and_sign_out():
    html = PAGE.read_text(encoding="utf-8")
    for hook in (
        'href="/auth/orcid?next=/"',
        ">Sign in with ORCID<",
        'id="signout"',
        '"/auth/signout"',
        "Sign-in with ORCID failed. Try again.",
        "This ORCID iD is not approved for this site.",
    ):
        assert hook in html


def test_the_page_counts_no_credits():
    html = PAGE.read_text(encoding="utf-8")
    assert not re.search(r"\bcredits\b", html, re.I) and 'id="left"' not in html
    assert not re.search(r"\b(?:site|me)\.(?:settings|review|left|per_day)\b", html)


def test_the_page_shows_who_is_signed_in():
    html = PAGE.read_text(encoding="utf-8")
    for hook in (
        'id="who"',
        'id="who-name"',
        'class="orcid-icon"',
        '"https://orcid.org/" + me.orcid',
        "me.name || me.orcid",
    ):
        assert hook in html


def test_the_page_says_it_is_a_research_preview():
    html = PAGE.read_text(encoding="utf-8")
    assert (
        "This application is a research preview. Submitted questions are stored and processed by"
        " large language models (LLMs) for analysis." in html
    )
    assert "Questions are sent to Anthropic, OpenAI and OpenRouter to be answered." not in html
    assert 'id="site-foot"' in html


def test_the_page_offers_add_its_pdf_only_with_add_a_paper():
    html = PAGE.read_text(encoding="utf-8")
    assert 'site.add_paper ? button("Add its PDF"' in html
    assert "if (site.add_paper) addFor(pmid);" in html


def test_the_page_reads_its_query_before_reset_clears_it():
    html = PAGE.read_text(encoding="utf-8")
    assert html.index("const landing = new URLSearchParams(location.search);") < html.index(
        "\nreset();"
    )


def test_the_footer_links_are_flat_children():  # el() flattens one level; a link in a nested
    html = PAGE.read_text(encoding="utf-8")  # array is printed as its href
    assert "me.footer_links.flatMap((l, i) =>" in html


def test_settings_offer_a_jev_threshold_slider():
    html = PAGE.read_text(encoding="utf-8")
    for hook in (
        '<input type="range" id="jev-threshold" min="0" max="1" step="0.01">',
        'id="jev-threshold-value"',
        "defaults.jev_threshold",
        "jev_threshold: jevThreshold()",
        "drops nothing",
        "jevThreshold:",
    ):
        assert hook in html


def test_every_fetch_in_the_page_is_served():
    html = PAGE.read_text(encoding="utf-8")
    called = {
        re.sub(r"\$\{[^}]+\}", "1", p).split("?")[0]
        for p in re.findall(r"fetch\(\s*[`\"']([^`\"']+)", html)
    }
    patterns = [
        re.compile(re.sub(r"\{[^}]+\}", "[^/]+", p) + "$")
        for site in (Site(), SIGNIN_SITE)
        for _, p in served(create_app(TEST, site))
    ]
    assert called and all(any(s.match(p) for s in patterns) for p in called)
    assert all(p.startswith("/v1/") or p in ROOT_PATHS for p in called)


def test_settings_is_served_as_the_page():
    c = TestClient(make_app())
    page, settings = c.get("/"), c.get("/settings")
    assert settings.status_code == 200 and 'id="providers"' in settings.text
    assert settings.text == page.text
    for header in ("content-type", "cache-control", "content-security-policy"):
        assert settings.headers[header] == page.headers[header]


def test_each_step_has_a_route_beside_its_model():
    html = PAGE.read_text(encoding="utf-8")
    for step in ("claim", "judge", "summary", "review"):
        route = html.index(f'<select id="{step}-route" data-step="{step}"')
        assert route < html.index(f'id="{step}-model"') < route + 200  # side by side
    for name in ("OpenRouter", "Anthropic", "OpenAI"):
        assert name in html


def test_the_page_sends_each_stages_route():
    html = PAGE.read_text(encoding="utf-8")
    for field in (
        'claim_route: routeOf("claim"), judge_route: routeOf("judge")',
        'route: routeOf("summary")',
        'route: routeOf("review")',
    ):
        assert field in html


def test_the_settings_page_connects_openrouter_and_takes_pasted_keys():
    html = PAGE.read_text(encoding="utf-8")
    assert '<main id="providers" hidden>' in html and '<h1 id="providers-title">' in html
    assert '<a class="go" href="/auth/openrouter">Connect with OpenRouter</a>' in html
    assert html.count('type="password"') == html.count('autocomplete="off" required') == 3
    assert ">Save<" in html and ">Remove<" in html
    assert ">The OpenRouter connection did not finish, so try again.<" in html
    assert "fetch(`/v1/keys/${route}`" in html
    save = html[html.index('keyForm.addEventListener("submit"') :]
    save = save[: save.index("\n  });\n")]
    assert save.index('keyBox.value = "";') < save.index("keyCall(")  # the key is kept nowhere


def test_without_a_key_the_page_points_at_settings():
    html = PAGE.read_text(encoding="utf-8")
    assert (
        '<p id="no-key" class="help" hidden>Connect an AI account in <a href="/settings">' in html
    )
    account = html[html.index('<details class="menu" id="account"') :]
    account = account[: account.index("</details>")]
    assert account.index('href="/settings">Settings</a>') < account.index('id="signout"')
    assert "goButton.disabled = running || !savedRoutes().length;" in html


def test_a_failed_sign_in_shows_on_the_settings_page_too():
    html = PAGE.read_text(encoding="utf-8")  # its main, and the error line in it, are hidden there
    move = 'if (onSettings) $("providers").querySelector("h1").after(errorLine);'
    assert html.index(move) < html.index('if (landing.get("signin") === "failed")')


def test_umami_is_not_loaded_on_the_settings_page():  # where keys are typed
    html = PAGE.read_text(encoding="utf-8")
    assert 'if (me.analytics && !onSettings && !$("analytics"))' in html


def test_signed_out_or_not_yet_agreed_a_card_takes_the_page():
    html = PAGE.read_text(encoding="utf-8")
    assert '<main id="cards" hidden>' in html and '<main class="landing" hidden>' in html
    assert "<h1>Evidence API for TB Literature</h1>" in html
    assert "<p>Research Preview. Invited Participants Only.</p>" in html
    assert 'const card = out ? "signin-card" : inside && !me.agreed ? "agree-card" : null;' in html


def test_the_terms_link_to_docustore_and_carry_the_servers_version():
    html = PAGE.read_text(encoding="utf-8")
    assert (
        'href="https://docustore.io/terms"' in html
        and 'href="https://docustore.io/privacy"' in html
    )
    assert f'<form class="card" id="agree-card" data-version="{AGREEMENT}" hidden>' in html
    assert 'body: JSON.stringify({ version: $("agree-card").dataset.version })' in html


def test_the_first_visit_goes_on_to_connect_an_ai_account_unless_skipped():
    html = PAGE.read_text(encoding="utf-8")
    assert '!sessionStorage.getItem(SKIP_CONNECT)) location.replace("/settings");' in html
    assert 'sessionStorage.setItem(SKIP_CONNECT, "1");' in html
    assert '$("providers-title").textContent = none ? "Connect an AI account"' in html


def test_asking_moves_the_claim_pages_box_up_not_the_cards():
    html = PAGE.read_text(encoding="utf-8")
    assert html.index('<main id="cards" hidden>') < html.index('<main class="landing" hidden>')
    assert 'form.closest("main").classList.remove("landing");' in html
    assert 'document.querySelector("main")' not in html


def test_the_gear_is_one_grid_without_a_help_line():
    html = PAGE.read_text(encoding="utf-8")
    gear = html[html.index('<details class="settings menu" id="settings">') :]
    gear = gear[: gear.index("</details>")]
    assert gear.count('<div class="grid">') == 1 and "Which model does each step" not in gear
