"""Weekly summary endpoint using LLM."""

import logging
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException
from jinja2 import Environment, FileSystemLoader, TemplateNotFound

from brain_api.core.sticky_selection import rank_by_score

from .models import (
    AlphaHRPSummaryRequest,
    DoubleHRPSummaryRequest,
    IndiaDoubleHRPSummaryRequest,
    SACWeeklySummaryRequest,
    USDoubleHRPSummaryRequest,
    WeeklySummaryResponse,
)
from .providers import LLMProvider, get_llm_provider, parse_json_response

logger = logging.getLogger(__name__)

router = APIRouter()

# Template directory (relative to brain_api package)
TEMPLATE_DIR = Path(__file__).parent.parent.parent / "templates"


def get_jinja_env() -> Environment:
    """Get Jinja2 environment for loading templates."""
    return Environment(
        loader=FileSystemLoader(str(TEMPLATE_DIR)),
        autoescape=False,  # We're generating prompts, not HTML
    )


@router.post("/sac-weekly-summary", response_model=WeeklySummaryResponse)
def generate_sac_weekly_summary(
    request: SACWeeklySummaryRequest,
    provider: LLMProvider = Depends(get_llm_provider),
) -> WeeklySummaryResponse:
    """Generate an LLM summary of the SAC-only weekly run.

    Takes PatchTST forecaster predictions, the SAC allocator result,
    and news/momentum signals, and generates a summary using
    the configured LLM provider (OpenAI or OLLAMA). HRP weekly
    reporting lives in ``/llm/us-alpha-hrp-summary``.

    Does NOT include Alpaca order results - that data is only used in
    the email endpoint (/email/sac-weekly-report).

    Args:
        request: SAC weekly forecast and allocation data.
        provider: LLM provider (injected via dependency).

    Returns:
        Summary with paragraph fields and metadata.

    Raises:
        HTTPException: If template loading or LLM call fails.
    """
    logger.info(f"Generating SAC weekly summary using provider={provider.name}")

    try:
        env = get_jinja_env()
        template = env.get_template("sac_weekly_summary_prompt.j2")
    except TemplateNotFound as e:
        logger.error(f"Template not found: {e}")
        raise HTTPException(
            status_code=500,
            detail="Template not found: sac_weekly_summary_prompt.j2",
        ) from e

    prompt = template.render(
        patchtst=request.patchtst.model_dump(),
        news=request.news.model_dump(),
        sac=request.sac.model_dump(),
        universe=request.universe,
    )

    logger.debug(f"Generated prompt length: {len(prompt)} chars")

    try:
        llm_response = provider.generate(prompt)
    except Exception as e:
        logger.error(f"LLM call failed: {e}")
        raise HTTPException(
            status_code=503,
            detail=f"LLM service unavailable: {e}",
        ) from e

    try:
        summary = parse_json_response(llm_response.content)
    except ValueError as e:
        logger.warning(f"Failed to parse LLM response as JSON: {e}")
        summary = {
            "para_1_overall_summary": "Unable to generate AI summary. Please check the logs for details.",
            "raw_response": llm_response.content[:500],
        }

    return WeeklySummaryResponse(
        summary=summary,
        provider=provider.name,
        model_used=llm_response.model,
        tokens_used=llm_response.tokens_used,
    )


def _render_alpha_hrp_summary(
    *,
    template_name: str,
    request: AlphaHRPSummaryRequest,
    provider: LLMProvider,
    fallback_para_key: str,
    log_label: str,
) -> WeeklySummaryResponse:
    """Render an Alpha-HRP prompt and call the LLM provider.

    Both the US and India Alpha-HRP summary endpoints share an identical
    pipeline:

    1. Load market-specific Jinja prompt (Stage 1 top-30 + sticky outcome
       sections come from a shared base template; only the JSON schema
       paragraphs differ per market).
    2. Render with the same ``AlphaHRPSummaryRequest`` payload shape.
    3. Call the provider; parse JSON; fall back to a single-paragraph
       error stub on parse failure.

    The fallback ``para_*`` key differs per market only because each
    template's first paragraph has a market-specific name.
    """
    logger.info(f"Generating {log_label} summary using provider={provider.name}")

    try:
        env = get_jinja_env()
        template = env.get_template(template_name)
    except TemplateNotFound as e:
        logger.error(f"Template not found: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Template not found: {template_name}",
        ) from e

    prompt = template.render(
        stage1_top_scores=[item.model_dump() for item in request.stage1_top_scores],
        model_version=request.model_version,
        predicted_count=request.predicted_count,
        requested_count=request.requested_count,
        selected_symbols=request.selected_symbols,
        kept_count=request.kept_count,
        fillers_count=request.fillers_count,
        evicted_from_previous=request.evicted_from_previous,
        previous_year_week_used=request.previous_year_week_used,
        stage2=request.stage2.model_dump(),
        universe=request.universe,
        top_n=request.top_n,
        hold_threshold=request.hold_threshold,
    )

    logger.debug(f"Generated {log_label} prompt length: {len(prompt)} chars")

    try:
        llm_response = provider.generate(prompt)
    except Exception as e:
        logger.error(f"LLM call failed: {e}")
        raise HTTPException(
            status_code=503,
            detail=f"LLM service unavailable: {e}",
        ) from e

    try:
        summary = parse_json_response(llm_response.content)
    except ValueError as e:
        logger.warning(f"Failed to parse LLM response as JSON: {e}")
        summary = {
            fallback_para_key: "Unable to generate AI summary. Please check the logs for details.",
            "raw_response": llm_response.content[:500],
        }

    return WeeklySummaryResponse(
        summary=summary,
        provider=provider.name,
        model_used=llm_response.model,
        tokens_used=llm_response.tokens_used,
    )


@router.post("/india-alpha-hrp-summary", response_model=WeeklySummaryResponse)
def generate_india_alpha_hrp_summary(
    request: AlphaHRPSummaryRequest,
    provider: LLMProvider = Depends(get_llm_provider),
) -> WeeklySummaryResponse:
    """Generate an LLM summary of India Alpha-HRP weekly results.

    Stage 1 is PatchTST predicted weekly returns over Nifty Shariah 500
    (``halal_india`` universe label, ``halal_india_alpha`` sticky
    partition); rank-band sticky selection picks the top ``top_n`` with
    hold threshold ``hold_threshold``; Stage 2 HRP risk-parity sizes the
    chosen Indian names. India does NOT trade through Alpaca, so order
    execution is not part of the report.
    """
    return _render_alpha_hrp_summary(
        template_name="india_alpha_hrp_summary_prompt.j2",
        request=request,
        provider=provider,
        fallback_para_key="para_1_market_outlook",
        log_label="India Alpha-HRP",
    )


def _render_double_hrp_summary(
    *,
    template_name: str,
    request: DoubleHRPSummaryRequest,
    provider: LLMProvider,
    log_label: str,
) -> WeeklySummaryResponse:
    """Render a Double-HRP prompt and call the LLM provider.

    Both the US and India Double-HRP summary endpoints share an
    identical pipeline:

    1. Load market-specific Jinja prompt (Strategy Overview + Stage 1
       top-30 + sticky outcome + Stage 2 sections come from a shared
       base template; only the analyst intro and JSON schema paragraphs
       differ per market).
    2. Render with the same ``DoubleHRPSummaryRequest`` payload shape.
    3. Call the provider; parse JSON; fall back to a single-paragraph
       error stub on parse failure.

    The fallback paragraph key is fixed to ``para_1_screening_overview``
    because both markets' Double-HRP prompts use that as their first
    paragraph (different from Alpha-HRP's ``para_1_market_outlook`` --
    see AGENTS.md rule #2 on keeping the two pipeline summaries
    distinct).
    """
    logger.info(f"Generating {log_label} summary using provider={provider.name}")

    try:
        env = get_jinja_env()
        template = env.get_template(template_name)
    except TemplateNotFound as e:
        logger.error(f"Template not found: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Template not found: {template_name}",
        ) from e

    stage1 = request.stage1.model_dump()
    if request.hold_threshold is not None and request.stage1.percentage_weights:
        stage1["percentage_weights"] = {
            symbol: weight
            for symbol, _, weight in rank_by_score(request.stage1.percentage_weights)
        }
    prompt = template.render(
        stage1=stage1,
        stage2=request.stage2.model_dump(),
        universe=request.universe,
        top_n=request.top_n,
        kept_count=request.kept_count,
        fillers_count=request.fillers_count,
        previous_year_week_used=request.previous_year_week_used,
        stickiness_threshold_pp=request.stickiness_threshold_pp,
        hold_threshold=request.hold_threshold,
    )

    logger.debug(f"Generated {log_label} prompt length: {len(prompt)} chars")

    try:
        llm_response = provider.generate(prompt)
    except Exception as e:
        logger.error(f"LLM call failed: {e}")
        raise HTTPException(
            status_code=503,
            detail=f"LLM service unavailable: {e}",
        ) from e

    try:
        summary = parse_json_response(llm_response.content)
    except ValueError as e:
        logger.warning(f"Failed to parse LLM response as JSON: {e}")
        summary = {
            "para_1_screening_overview": "Unable to generate AI summary. Please check the logs for details.",
            "raw_response": llm_response.content[:500],
        }

    return WeeklySummaryResponse(
        summary=summary,
        provider=provider.name,
        model_used=llm_response.model,
        tokens_used=llm_response.tokens_used,
    )


@router.post("/us-double-hrp-summary", response_model=WeeklySummaryResponse)
def generate_us_double_hrp_summary(
    request: USDoubleHRPSummaryRequest,
    provider: LLMProvider = Depends(get_llm_provider),
) -> WeeklySummaryResponse:
    """Generate an LLM summary of US Double HRP with the executed retention policy.

    Stage 1 screens the full halal_new universe; rank-band retention keeps
    week-over-week stable picks; Stage 2 re-allocates the resulting 15
    stocks. The summary frames the choice in terms of US paper trading
    via the dhrp Alpaca account.
    """
    return _render_double_hrp_summary(
        template_name="us_double_hrp_summary_prompt.j2",
        request=request,
        provider=provider,
        log_label="US Double HRP",
    )


@router.post("/us-alpha-hrp-summary", response_model=WeeklySummaryResponse)
def generate_us_alpha_hrp_summary(
    request: AlphaHRPSummaryRequest,
    provider: LLMProvider = Depends(get_llm_provider),
) -> WeeklySummaryResponse:
    """Generate an LLM summary of US Alpha-HRP weekly results.

    Stage 1 is PatchTST predicted weekly returns over halal_new (alpha
    screen); rank-band sticky selection picks 15 with K_hold=25; Stage 2
    HRP risk-parity sizes the chosen names. The summary frames the
    alpha-then-risk pipeline for the human reviewer of the ``hrp``
    Alpaca paper account.
    """
    return _render_alpha_hrp_summary(
        template_name="us_alpha_hrp_summary_prompt.j2",
        request=request,
        provider=provider,
        fallback_para_key="para_1_market_outlook",
        log_label="US Alpha-HRP",
    )


@router.post("/india-double-hrp-summary", response_model=WeeklySummaryResponse)
def generate_india_double_hrp_summary(
    request: IndiaDoubleHRPSummaryRequest,
    provider: LLMProvider = Depends(get_llm_provider),
) -> WeeklySummaryResponse:
    """Generate an LLM summary of India Double HRP with the executed retention policy.

    Stage 1 screens the full Nifty Shariah 500 universe; rank-band
    retention keeps week-over-week stable picks; Stage 2 re-allocates the
    resulting 15 stocks. The summary frames the choice in terms of
    paper-only NSE India tracking (no broker).
    """
    return _render_double_hrp_summary(
        template_name="india_double_hrp_summary_prompt.j2",
        request=request,
        provider=provider,
        log_label="India Double HRP",
    )
