"""Two-stage LLM layer: cheap screen over everything, rich draft for the top few.

Cost lives here, so the two stages are deliberately lopsided:

  screen  batch ~8 jobs per call, JD truncated to ~1400 chars, cheapest model
  draft   one call per job, ~6000 chars of JD, best model, only for the top ~5

Both stages take an optional (provider, model) pair so tests can inject a stub
and so you can point screening at Groq while drafting stays on Claude.
"""
from __future__ import annotations

import json
import re
from typing import Any

from .fetch import Job
from .prefilter import min_required_years
from .providers import LLMError, Provider, resolve

_FENCE_OPEN = re.compile(r"^\s*```(?:json|JSON)?\s*", re.M)
_FENCE_CLOSE = re.compile(r"\s*```\s*$", re.M)

DRAFT_KEYS = ("fit_summary", "tailored_bullets", "gaps", "cover_note", "questions_to_ask")

# Output ceilings per stage. These are deliberately generous: reasoning models
# (Gemini 2.5+, and anything with thinking on) spend output tokens before the
# answer starts, so a ceiling sized to the visible answer gets consumed and you
# get truncated JSON instead of a result.
SCREEN_MAX_TOKENS = 4000
DRAFT_MAX_TOKENS = 8000
PROFILE_MAX_TOKENS = 4000


def parse_json(raw: str) -> Any:
    """Parse a model reply that is *supposed* to be JSON.

    Models wrap JSON in ```fences```, open with "Here is the JSON:", or return
    an object where you asked for an array. All three show up in practice, so
    this is deliberately forgiving: strip fences, try straight, then fall back
    to the outermost bracketed span.
    """
    if raw is None:
        raise ValueError("empty model reply")
    cleaned = _FENCE_CLOSE.sub("", _FENCE_OPEN.sub("", raw)).strip()
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass
    # Preamble before the payload, or trailing commentary after it.
    candidates = []
    for opener, closer in (("[", "]"), ("{", "}")):
        i, k = cleaned.find(opener), cleaned.rfind(closer)
        if i != -1 and k > i:
            candidates.append((i, cleaned[i:k + 1]))
    for _, blob in sorted(candidates):
        try:
            return json.loads(blob)
        except json.JSONDecodeError:
            continue
    raise ValueError(f"could not parse JSON from model reply: {cleaned[:300]!r}")


def _as_list(payload: Any) -> list[dict]:
    """Accept [ {...} ], { "jobs": [...] }, or a bare { ... }."""
    if isinstance(payload, list):
        return [p for p in payload if isinstance(p, dict)]
    if isinstance(payload, dict):
        for key in ("jobs", "results", "scores", "items"):
            inner = payload.get(key)
            if isinstance(inner, list):
                return [p for p in inner if isinstance(p, dict)]
        return [payload]
    raise ValueError(f"expected a JSON array of results, got {type(payload).__name__}")


# ---------------------------------------------------------------- profile ---

PROFILE_PROMPT = """Extract a structured job-search profile from this resume.
This search targets applied GenAI/LLM product-engineering roles (AI Engineer,
LLM Engineer, GenAI Software Engineer, agentic/RAG roles), so extract that
evidence faithfully and never inflate it: project-level GenAI work stays
project-level, "basics" stays basics, and target titles must be realistic for
the stated years of experience -- no senior/staff titles for a junior.

Return ONLY a JSON object, no prose, no markdown fences:
{
  "name": str,
  "current_title": str,
  "location": str,             // candidate's location/country if stated
  "years_experience": number,
  "core_skills": [str],        // most load-bearing first; GenAI/LLM skills
                               // (frameworks, RAG, agents, evaluation, vector
                               // stores, LLM APIs) before supporting web stack
  "domains": [str],            // e.g. "generative AI", "RAG", "LLM evaluation"
  "notable_projects": [str],   // one line each, with impact if stated
  "education": str,
  "target_titles": [str],      // realistic GenAI/AI roles for this seniority
  "seniority": str,            // intern | new-grad | junior | mid | senior | staff
  "notes": str                 // honest fit limits: project vs production
                               // experience, basics-level skills, poor-fit areas
}"""


def build_profile(resume_bytes: bytes | None = None, resume_text: str | None = None,
                  is_pdf: bool = False, provider: Provider | None = None,
                  model: str | None = None) -> dict:
    """Resume (PDF or text) -> profile.json. Uses the draft-stage model."""
    if provider is None or model is None:
        provider, model = resolve("draft")

    if is_pdf and resume_bytes:
        try:
            raw = provider.complete_document(
                model, PROFILE_PROMPT, resume_bytes, PROFILE_MAX_TOKENS)
        except LLMError as e:
            raise LLMError(
                f"{e}\nTip: export your resume to .txt and re-run, or set "
                f"DRAFT_PROVIDER=anthropic|gemini for PDF support."
            ) from e
    else:
        raw = provider.complete(
            model, "", f"{PROFILE_PROMPT}\n\n--- RESUME ---\n{resume_text or ''}",
            PROFILE_MAX_TOKENS, json_mode=True)

    profile = parse_json(raw)
    if not isinstance(profile, dict):
        raise ValueError("profile extraction did not return a JSON object")
    return profile


def _experience_cap(description: str | None, profile: dict) -> tuple[float, int] | None:
    """Deterministic seniority cap from the JD's stated years requirement.

    The LLM screen is told to penalise seniority mismatch hard, but in
    practice it scored a "5+ years of experience" posting 7-8/10 for a
    1.3-year candidate because the skills aligned. Skills alignment must
    not override a hard years gate, so the cap is applied in code:

      required > candidate + 2 years and required >= 5  -> cap 4.0 (never digest)
      required > candidate + 2 years (i.e. 4 for ~1yr)   -> cap 6.0 (stretch only)

    Returns (cap, required_years) or None when the JD states no requirement
    the cap applies to. The prefilter normally drops 5+ roles before this
    point (config max_required_years); this is the same rule as a score cap
    for when that gate is loosened or screen() is called directly.
    """
    try:
        years = float(profile.get("years_experience") or 0)
    except (TypeError, ValueError):
        years = 0.0
    required = min_required_years(description)
    if required is None or required <= years + 2:
        return None
    return (4.0, required) if required >= 5 else (6.0, required)


def _apply_experience_cap(job: Job, profile: dict) -> None:
    cap = _experience_cap(job.description, profile)
    if cap and job.score is not None and job.score > cap[0]:
        job.score = cap[0]
        try:
            years = float(profile.get("years_experience") or 0)
        except (TypeError, ValueError):
            years = 0.0
        job.reason = (f"{job.reason} Capped at {cap[0]:.0f}: JD requires "
                      f"{cap[1]}+ years, candidate has {years:g}."
                      ).strip()


# ----------------------------------------------------------------- screen ---

SCREEN_SYSTEM = """You screen job postings for one candidate. You are strict.

Score 0-10 on genuine fit:
  9-10  strong match, candidate clears the bar and the role is a step up
  7-8   good match, worth applying
  5-6   plausible but real gaps
  0-4   wrong seniority, wrong stack, or a hard requirement the candidate lacks

Seniority mismatch is the most common failure: a 3-year engineer scoring an 8
on a Staff role is wrong. Penalise it hard, in both directions — a senior
engineer does not want an internship either. Do the same for hard requirements
the candidate plainly does not meet: security clearance, a specific degree, a
named technology with a year count they cannot hit, or a country they cannot
work in. A role demanding years_experience + 1 or more years is a hard
seniority mismatch, whatever its title.

This search is for applied GenAI/LLM product engineering. Reward concrete
evidence of that work in the profile -- RAG/embeddings/vector search, agents
and tool calling (LangChain/LangGraph-style orchestration), prompt
engineering, LLM APIs, streaming, LLM evaluation (golden datasets,
faithfulness, context precision/recall), and shipping it behind a real API
service (e.g. FastAPI/Docker). Penalise, in roughly this order:
  - research-scientist / model-training / PhD roles (deep learning research,
    pretraining, fine-tuning at scale) the candidate does not do;
  - frontend-only or generic backend/infra roles with no GenAI surface;
  - data-science roles (experimentation, causal inference) over LLM apps.
Project-level GenAI experience in a junior transition candidate is a real
gap for "production LLM at scale" requirements — note it in the reason, but
do not zero an otherwise junior applied-AI role for it: junior GenAI hiring
is exactly where project evidence is the bar. The candidate's full-stack
experience (React/TypeScript, Python APIs) is supporting evidence, not the
headline, unless the role itself is full-stack AI product work.

Do not inflate scores to be encouraging. Most postings are a 4.

Return ONLY a JSON array, one object per job, no prose:
[{"job_id": str, "score": number, "reason": str}]
Echo `job_id` back exactly as given. `reason` is one sentence, max 20 words,
concrete about the deciding factor."""


def screen(jobs: list[Job], profile: dict, batch_size: int = 8, jd_chars: int = 1400,
           provider: Provider | None = None, model: str | None = None) -> list[Job]:
    """Stage 1: score every surviving job. Mutates and returns `jobs`.

    A batch that fails to parse logs a warning and is skipped — one bad reply
    must not take down the whole run.
    """
    if provider is None or model is None:
        provider, model = resolve("screen")
    batch_size = max(1, int(batch_size))
    profile_blob = json.dumps(profile, ensure_ascii=False)

    for start in range(0, len(jobs), batch_size):
        batch = jobs[start:start + batch_size]
        payload = [{
            "job_id": j.job_id,
            "company": j.company,
            "title": j.title,
            "location": j.location,
            "description": j.description[:jd_chars],
        } for j in batch]

        n = start // batch_size + 1
        try:
            raw = provider.complete(
                model, SCREEN_SYSTEM,
                f"CANDIDATE PROFILE:\n{profile_blob}\n\n"
                f"JOBS:\n{json.dumps(payload, ensure_ascii=False)}",
                SCREEN_MAX_TOKENS, json_mode=True,
            )
            results = {}
            for r in _as_list(parse_json(raw)):
                jid = r.get("job_id")
                if jid:
                    results[str(jid)] = r
        except (LLMError, ValueError, KeyError, TypeError) as e:
            print(f"  ! screen batch {n} failed ({type(e).__name__}: {e}) — skipping")
            continue

        for j in batch:
            r = results.get(j.job_id)
            if not r:
                continue
            try:
                j.score = max(0.0, min(10.0, float(r.get("score", 0))))
            except (TypeError, ValueError):
                j.score = 0.0
            j.reason = str(r.get("reason", "")).strip()
            _apply_experience_cap(j, profile)

        print(f"  screened {min(start + batch_size, len(jobs))}/{len(jobs)}")

    return jobs


# ------------------------------------------------------------------ draft ---

DRAFT_SYSTEM = """You prepare an application kit for one job.

Hard rule: never invent experience. Every claim must trace to something in the
candidate profile. If the profile does not support a claim, it goes in `gaps`,
not in a bullet.

Lead with the candidate's applied GenAI evidence where the JD asks for it --
RAG/agents/tool-calling projects, LangGraph workflows, LLM evaluation,
streaming LLM APIs, FastAPI deployment -- mapped requirement-by-requirement
to named artefacts from the profile, with the numbers stated there. Keep
full-stack bullets (React/TypeScript, REST APIs, performance work) as
supporting evidence unless this role is primarily full-stack AI product
work. Do not upgrade basics-level skills (e.g. MCP or cloud basics) or
project-level GenAI work into production claims; record those honestly in
`gaps` with how the candidate would close them.

Return ONLY a JSON object, no prose:
{
  "fit_summary": str,          // 2 sentences: why this is worth their time
  "tailored_bullets": [str],   // 3-4 resume bullets rewritten for THIS job,
                               // using only real experience from the profile,
                               // each with a concrete artefact or number
  "gaps": [str],               // 1-3 honest gaps, each with how to address it
  "cover_note": str,           // 120-160 words. Plain. No "I am writing to
                               // express my interest", no "I am excited to",
                               // no flattery about the company's mission.
                               // Open with a concrete reason they fit this role.
  "questions_to_ask": [str]    // 2 sharp questions that show they read the JD
}"""


def draft(jobs: list[Job], profile: dict, jd_chars: int = 6000,
          provider: Provider | None = None, model: str | None = None) -> list[Job]:
    """Stage 2: full kit for the shortlist. One call per job, best model."""
    if provider is None or model is None:
        provider, model = resolve("draft")
    profile_blob = json.dumps(profile, ensure_ascii=False)

    for j in jobs:
        try:
            raw = provider.complete(
                model, DRAFT_SYSTEM,
                f"CANDIDATE PROFILE:\n{profile_blob}\n\n"
                f"JOB: {j.title} at {j.company} ({j.location or 'location not stated'})\n"
                f"URL: {j.url}\n\n{j.description[:jd_chars]}",
                DRAFT_MAX_TOKENS, json_mode=True,
            )
            kit = parse_json(raw)
            if not isinstance(kit, dict):
                raise ValueError("draft did not return a JSON object")
            # Normalise so the digest template never has to guess.
            j.draft = {
                "fit_summary": str(kit.get("fit_summary") or ""),
                "tailored_bullets": [str(b) for b in (kit.get("tailored_bullets") or [])],
                "gaps": [str(g) for g in (kit.get("gaps") or [])],
                "cover_note": str(kit.get("cover_note") or ""),
                "questions_to_ask": [str(q) for q in (kit.get("questions_to_ask") or [])],
            }
            print(f"  drafted {j.title} @ {j.company}")
        except (LLMError, ValueError, KeyError, TypeError) as e:
            print(f"  ! draft failed for {j.job_id} ({type(e).__name__}: {e})")
            j.draft = {k: ("" if k in ("fit_summary", "cover_note") else []) for k in DRAFT_KEYS}

    return jobs


# ------------------------------------------------- offline scorer (no API) ---

# Skills that are the point of this search (see profile.json). The keyword
# stub weights them extra so a JD built around RAG/LangGraph/evals outscores
# a generic posting that merely mentions Python and React. Still a stub.
_GENAI_SKILLS = {
    "langgraph", "langchain", "rag", "multi-agent systems", "tool calling",
    "prompt engineering", "embeddings", "llm evaluation",
    "golden datasets", "faithfulness", "context precision", "context recall",
    "answer relevancy", "gemini", "openai", "groq", "hugging face", "mcp",
    "chromadb", "qdrantdb",
}
_GENAI_TITLE_HINTS = (
    "genai", "gen ai", "generative ai", "llm", "ai engineer", "ai software",
    "applied ai", "ai agent", "agentic", "agent engineer",
)


def _skill_variants(skill: str) -> tuple[str, ...]:
    """'React.js' should hit a JD that just says 'React' (and vice versa)."""
    s = skill.lower()
    variants = {s}
    if s.endswith(".js"):
        variants.add(s[:-3])
    return tuple(variants)


def keyword_screen(jobs: list[Job], profile: dict, **_) -> list[Job]:
    """DEV ONLY. Token-overlap stand-in so the pipeline runs with no API key.

    This is not a matcher. It cannot tell a Staff role from a new-grad one and
    it has no idea what the words mean. It exists so `--mock --scorer keyword`
    proves the plumbing end-to-end on a laptop with no secrets configured.
    Never ship a digest built from these scores.
    """
    skills = {s.lower() for s in profile.get("core_skills", []) if s}
    titles = [t.lower() for t in profile.get("target_titles", []) if t]
    for j in jobs:
        blob = f"{j.title} {j.description}".lower()
        hits = sorted(
            s for s in skills
            if any(v in blob for v in _skill_variants(s)))
        genai_hits = [s for s in hits if s in _GENAI_SKILLS]
        overlap = len(hits) / max(len(skills), 1)
        title_lower = j.title.lower()
        title_bonus = 3.0 if (
            any(t in title_lower for t in titles)
            or any(h in title_lower for h in _GENAI_TITLE_HINTS)) else 0.0
        j.score = round(min(10.0, overlap * 10 + len(genai_hits) * 0.75
                            + title_bonus), 1)
        shown = genai_hits + [h for h in hits if h not in genai_hits]
        j.reason = ("[keyword stub] matched: " + ", ".join(shown[:5])) if hits \
            else "[keyword stub] no skill overlap"
        _apply_experience_cap(j, profile)
    return jobs
