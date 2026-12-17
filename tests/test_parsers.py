"""Parsers + prefilter, run against the fixtures in their native ATS shapes.

No network, no API key. This is the suite that catches the two bugs that cost
me an evening each: Lever's epoch-milliseconds timestamps, and a bare `sde`
regex that silently matches nothing.
"""
from __future__ import annotations

import re
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from jobhunt import mock
from jobhunt.fetch import parse_ashby, parse_greenhouse, parse_lever, strip_html
from jobhunt.mock import fetch_all_mock
from jobhunt.prefilter import min_required_years, prefilter

CONFIG = yaml.safe_load((Path(__file__).resolve().parent.parent / "config.yaml")
                        .read_text(encoding="utf-8"))
FILTERS = CONFIG["filters"]


# ------------------------------------------------------------- strip_html ---

def test_strip_html_unescapes_twice():
    """Greenhouse ships HTML-entity-escaped HTML: unescape, strip, unescape."""
    raw = "&lt;p&gt;Go &amp;amp; Java&lt;/p&gt;"
    assert strip_html(raw) == "Go & Java"


def test_strip_html_turns_block_tags_into_newlines():
    out = strip_html("<p>One</p><p>Two</p><ul><li>a</li><li>b</li></ul>")
    assert "One" in out and "Two" in out and "a" in out and "b" in out
    assert "<" not in out


def test_strip_html_handles_none_and_empty():
    assert strip_html(None) == ""
    assert strip_html("") == ""


# ---------------------------------------------------------------- parsers ---

def test_greenhouse_maps_every_field():
    jobs = parse_greenhouse("acme-edge", "Acme Edge", mock.GREENHOUSE["acme-edge"])
    j = next(j for j in jobs if j.title.startswith("AI Engineer"))
    assert j.job_id == "greenhouse:acme-edge:5501001"
    assert j.ats == "greenhouse"
    assert j.company == "Acme Edge"
    assert j.location == "Bangalore, India"
    assert j.url.startswith("https://boards.greenhouse.io/")
    assert "retrieval pipelines" in j.description


def test_lever_concatenates_description_lists_and_additional():
    """The requirements live in lists[], not descriptionPlain. Drop the
    concatenation and every Lever job looks unqualified."""
    jobs = parse_lever("quantstack", "QuantStack", mock.LEVER["quantstack"])
    j = next(j for j in jobs if j.title == "Backend Engineer (Python/FastAPI)")
    assert "real-time RAG services" in j.description    # descriptionPlain
    assert "Requirements" in j.description              # lists[].text
    assert "building LLM or backend applications" in j.description  # lists[].content
    assert "No take-home" in j.description              # additionalPlain


def test_lever_createdAt_is_epoch_milliseconds():
    """1.7e12 is milliseconds. Reading it as seconds dates the post to 1970
    and the freshness filter eats the whole board without a word."""
    two_days_ago = (datetime.now(timezone.utc) - timedelta(days=2)).date()
    jobs = parse_lever("quantstack", "QuantStack", mock.LEVER["quantstack"])
    j = next(j for j in jobs if j.title == "Backend Engineer (Python/FastAPI)")
    assert j.posted_at == two_days_ago.isoformat()


def test_ashby_skips_unlisted_drafts():
    jobs = parse_ashby("helioscale", "Helioscale", mock.ASHBY["helioscale"])
    assert all("unlisted" not in j.url for j in jobs)
    assert len(jobs) == 2   # 3 postings, one isListed: false


def test_ashby_reads_compensation_and_html_fallback():
    jobs = parse_ashby("helioscale", "Helioscale", mock.ASHBY["helioscale"])
    networking = next(j for j in jobs if j.title == "AI Engineer, Inference Platform")
    assert networking.salary == "₹32L – ₹48L"
    ds = next(j for j in jobs if j.title == "Data Scientist, Growth")
    assert "Causal inference" in ds.description   # descriptionHtml fallback


def test_job_ids_are_globally_unique_and_namespaced():
    jobs = fetch_all_mock()
    ids = [j.job_id for j in jobs]
    assert len(ids) == len(set(ids))
    assert all(re.match(r"^(greenhouse|lever|ashby):[^:]+:.+$", i) for i in ids)


def test_parsers_take_decoded_json_not_a_response():
    """Parsers are pure: body in, list[Job] out. That is what makes --mock
    exercise the real code path instead of a second implementation."""
    assert parse_greenhouse("x", "X", {}) == []
    assert parse_lever("x", "X", []) == []
    assert parse_ashby("x", "X", {}) == []


# -------------------------------------------------------------- prefilter ---

@pytest.mark.parametrize("title", [
    "AI Engineer, RAG Platform",
    "Generative AI Engineer",
    "GenAI Software Engineer",
    "LLM Engineer",
    "Applied AI Engineer",
    "AI Agent Engineer",
    "Agentic AI Engineer",
    "Agent Engineer",
    "Software Engineer, AI Platform",
    "Forward Deployed Engineer, AI",
    "Member of Technical Staff, AI",
    "Prompt Engineer",
])
def test_include_titles_match_real_titles(title):
    inc = FILTERS["include_titles"]
    assert any(re.search(p, title, re.I) for p in inc), title


def test_bare_sde_regex_does_not_match_the_spelled_out_title():
    """The bug: `sde` looks like it covers "Software Development Engineer".
    It does not — they share no substring. \\bsde\\b plus the spelled-out
    variant is why both titles survive the filter -- now via the GENERIC
    tier: a spelled-out SDE title only passes when its JD is GenAI work."""
    assert not re.search(r"\bsde\b", "Software Development Engineer", re.I)
    assert re.search(r"\bsde\b", "SDE II", re.I)
    generic = FILTERS["generic_titles"]
    assert any(re.search(p, "Software Development Engineer, Core Infra", re.I)
               for p in generic)
    assert not any(re.search(p, "Software Development Engineer, Core Infra", re.I)
                   for p in FILTERS["include_titles"])
    from jobhunt.fetch import Job
    genai_jd = Job(job_id="greenhouse:x:1", ats="greenhouse", company="X",
                   title="Software Development Engineer, Core Infra",
                   location="Bengaluru, India", url="https://example.com",
                   description="Build RAG services with LangGraph and FastAPI.")
    plain_jd = Job(job_id="greenhouse:x:2", ats="greenhouse", company="X",
                   title="Software Development Engineer, Core Infra",
                   location="Bengaluru, India", url="https://example.com",
                   description="Build Go services on Kubernetes.")
    assert prefilter([genai_jd], FILTERS) == [genai_jd]
    assert prefilter([plain_jd], FILTERS) == []


def test_generic_non_ai_titles_are_rejected_even_with_a_hiring_company():
    """The GenAI resume is not a frontend/backend-generalist resume anymore:
    bare frontend, Go backend and training-only ML titles must not reach
    the LLM screen, however well-known the company."""
    from jobhunt.fetch import Job

    def job(title, desc):
        return Job(job_id="lever:x:1", ats="lever", company="X", title=title,
                   location="Bangalore, India", url="https://example.com",
                   description=desc)

    assert prefilter([job("Frontend Engineer, Design Systems",
                          "React and TypeScript UI work.")], FILTERS) == []
    assert prefilter([job("Backend Engineer (Go)",
                          "Market data pipelines in Go and Kafka.")], FILTERS) == []
    assert prefilter([job("Machine Learning Engineer, Training",
                          "Pretrain deep learning models in PyTorch.")], FILTERS) == []


@pytest.mark.parametrize("title", [
    "Staff Software Engineer, Storage",       # too senior
    "Staff AI Engineer, LLM Platform",        # too senior
    "Senior Generative AI Engineer",          # too senior for 1 yr
    "Engineering Manager, Platform",          # management track
    "Enterprise Account Executive",           # wrong function
    "Android Engineer, Mobile Platform",      # wrong discipline
    "Data Scientist, Growth",                 # wrong discipline
    "Research Scientist, LLMs",               # research, not applied GenAI
    "Frontend Engineer, AI Design Systems",   # frontend-only
])
def test_junk_titles_are_rejected(title):
    inc, exc = FILTERS["include_titles"], FILTERS["exclude_titles"]
    included = any(re.search(p, title, re.I) for p in inc)
    excluded = any(re.search(p, title, re.I) for p in exc)
    assert excluded or not included, f"{title!r} would have survived"


def test_full_mock_funnel_keeps_only_configured_matches():
    kept = prefilter(fetch_all_mock(), FILTERS)
    titles = sorted(j.title for j in kept)
    assert titles == [
        "AI Engineer, Inference Platform",
        "AI Engineer, RAG Platform",
        "Backend Engineer (Python/FastAPI)",
        "Software Development Engineer, Core Platform",
    ]


def test_stale_posting_is_dropped_by_freshness_gate():
    kept = prefilter(fetch_all_mock(), FILTERS)
    assert not any("Generative AI Engineer" == j.title for j in kept)


def test_wrong_city_dropped_but_remote_kept():
    kept = prefilter(fetch_all_mock(), FILTERS)
    assert not any("San Francisco" in (j.location or "") for j in kept)
    from jobhunt.fetch import Job
    remote = Job(job_id="lever:x:1", ats="lever", company="X",
                 title="AI Engineer", location="Remote - India",
                 url="https://example.com", description="India remote role")
    assert prefilter([remote], FILTERS) == [remote]


def test_allow_remote_is_what_lets_an_out_of_region_remote_role_through():
    """Remote roles outside a named city need an explicit eligible scope."""
    from jobhunt.fetch import Job
    remote = Job(job_id="lever:x:1", ats="lever", company="X",
                 title="AI Engineer", location="Remote - Global",
                 url="https://example.com", description="Build LLM products.")

    kept_on = prefilter([remote], dict(FILTERS, allow_remote=True))
    kept_off = prefilter([remote], dict(FILTERS, allow_remote=False))

    assert len(kept_on) == 1
    assert kept_off == []


def test_remote_us_only_role_is_rejected():
    from jobhunt.fetch import Job
    remote = Job(job_id="ashby:x:1", ats="ashby", company="X",
                 title="AI Engineer", location="Remote",
                 url="https://example.com",
                 description="Remote position, US only. Must be authorized "
                             "to work in the United States.")

    assert prefilter([remote], FILTERS) == []


def test_explicit_remote_city_outside_target_region_is_rejected():
    from jobhunt.fetch import Job
    remote = Job(job_id="ashby:x:3", ats="ashby", company="X",
                 title="AI Engineer", location="Remote, San Francisco, CA",
                 url="https://example.com",
                 description="Our distributed team works remotely worldwide.")

    assert prefilter([remote], FILTERS) == []


def test_remote_india_role_is_kept():
    from jobhunt.fetch import Job
    remote = Job(job_id="ashby:x:2", ats="ashby", company="X",
                 title="Agent Engineer", location="Remote - India",
                 url="https://example.com", description="Build AI agents.")
    remote_city = Job(job_id="ashby:x:4", ats="ashby", company="X",
                      title="Full Stack Engineer", location="Remote - Bengaluru",
                      url="https://example.com",
                      description="Build LLM RAG features with LangChain and FastAPI.")

    assert prefilter([remote], FILTERS) == [remote]
    assert prefilter([remote_city], FILTERS) == [remote_city]


def test_empty_filters_keep_everything():
    jobs = fetch_all_mock()
    assert len(prefilter(jobs, {})) == len(jobs)


# ------------------------------------------------------- experience gate -----

@pytest.mark.parametrize("text,expected", [
    ("Have 5+ years of experience in professional software engineering.", 5),
    ("3-6 years of senior backend experience required", 3),
    ("at least 4 years of experience", 4),
    ("Requires 5 years of experience with TypeScript", 5),
    ("2+ years with TypeScript, 5+ years overall", 5),
    ("1-3 years building Python services", 1),
    ("Build RAG services. Once a year we meet offsite.", None),
    ("For the past 5 years we have built developer tools.", None),
    ("No stated requirement.", None),
])
def test_min_required_years_reads_real_jd_phrasing(text, expected):
    assert min_required_years(text) == expected


def test_prefilter_drops_5plus_year_jd_before_any_llm_call():
    """The Supabase regression: a perfect skills match demanding 5+ years
    for a 1.3-year candidate must die in the free gate, not reach screening."""
    from jobhunt.fetch import Job
    assert FILTERS["max_required_years"] == 4
    j = Job(job_id="ashby:supabase:1", ats="ashby", company="Supabase",
            title="Software Engineer - AI Tooling", location="Remote, Global",
            url="https://example.com",
            description="MUST HAVE: Have 5+ years of experience in professional "
                        "software engineering experience. Strong TypeScript, "
                        "agents, MCP, evaluation frameworks.")
    assert prefilter([j], FILTERS) == []
    stretch = Job(job_id="ashby:x:2", ats="ashby", company="X",
                  title="AI Engineer", location="Bengaluru, India",
                  url="https://example.com",
                  description="3-6 years building LLM applications with RAG.")
    assert prefilter([stretch], FILTERS) == [stretch]


# ------------------------------------------------- GenAI targeting (config) --

ROOT = Path(__file__).resolve().parent.parent


def test_profile_is_built_around_the_genai_resume():
    """profile.json must describe the GenAI-engineer resume, not a generic
    full-stack one: GenAI skills first-class, junior target titles, and the
    honest project-vs-production caveat the screen prompt relies on."""
    profile = yaml.safe_load((ROOT / "profile.json").read_text(encoding="utf-8")) \
        if (ROOT / "profile.json").exists() else None
    if profile is None:
        pytest.skip("profile.json is personal/gitignored; present on the owner's machine")
    skills = {s.lower() for s in profile["core_skills"]}
    assert {"langgraph", "langchain", "rag", "llm evaluation",
            "faithfulness", "chromadb"} <= skills
    assert profile["seniority"] == "junior"
    assert profile["years_experience"] <= 2
    assert "AI Engineer" in profile["target_titles"]
    assert not any(t.startswith(("Staff", "Senior", "Principal"))
                   for t in profile["target_titles"])


def test_example_profile_is_genai_shaped():
    """The --mock fallback profile must score GenAI fixtures, not Go/Kafka."""
    example = yaml.safe_load(
        (ROOT / "profile.example.json").read_text(encoding="utf-8"))
    skills = {s.lower() for s in example["core_skills"]}
    assert {"langgraph", "rag", "fastapi"} <= skills
    assert "AI Engineer" in example["target_titles"]


def test_companies_yaml_has_no_duplicate_boards_and_covers_genai():
    companies = yaml.safe_load(
        (ROOT / "companies.yaml").read_text(encoding="utf-8"))["companies"]
    keys = [(c["ats"], c["slug"]) for c in companies]
    assert len(keys) == len(set(keys)), "duplicate ATS board in companies.yaml"
    assert all(c["ats"] in {"greenhouse", "lever", "ashby"} for c in companies)
    assert all(c.get("name") for c in companies)
    slugs = {c["slug"] for c in companies}
    # The GenAI core: India (Sarvam) + global LLM labs + the resume's stack
    # (LangChain/LlamaIndex, Pinecone, Supabase, Vercel).
    assert {"sarvam", "openai", "anthropic", "perplexity", "cohere",
            "langchain", "llamaindex", "pinecone", "supabase"} <= slugs
