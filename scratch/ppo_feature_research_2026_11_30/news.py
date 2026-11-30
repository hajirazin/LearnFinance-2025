"""Read-only canonical PPO news inputs from the two archived Monday-window stores."""

import hashlib
import json

import duckdb
import numpy as np
import pandas as pd
from scipy.stats import rankdata

from brain_api.core.ppo_discovery.news_adapter import load_historical_ppo_news_features
from brain_api.core.weekly_decision import monday_window_bounds
from brain_api.news.models import NewsWindow
from brain_api.news.store import NewsStore

from data import OLD, ROOT, load_evidence, split

NEWS_ASSET = (
    "news_sentiment_rank",
    "raw_news_sentiment",
    "log_article_count",
    "news_recency",
    "news_dispersion",
    "news_confidence",
    "log_news_source_count",
    "has_news",
)
NEWS_GLOBAL = ("median_raw_news_sentiment", "fraction_with_news")


class ArchivedStore(NewsStore):
    def __init__(self, path):
        self.db_path = path

    def _connect(self):
        return duckdb.connect(str(self.db_path), read_only=True)


def audit_stored_revisions(store, windows, symbols):
    boundaries = pd.DataFrame(
        [(w.start_exclusive, w.end_inclusive) for w in windows],
        columns=["begin_ts", "end_ts"],
    )
    with store._connect() as connection:
        connection.register("windows", boundaries)
        connection.register("roster", pd.DataFrame({"symbol": symbols}))
        known, missing, affected = connection.execute(
            """
            WITH articles AS (
                SELECT end_ts, e.symbol, provider_article_id,
                       bool_or(updated_at <= end_ts) AS has_cutoff_revision
                FROM news_events AS e
                JOIN windows ON created_at > begin_ts AND created_at <= end_ts
                JOIN roster AS r ON r.symbol = e.symbol
                WHERE provider = 'alpaca_benzinga'
                GROUP BY 1, 2, 3
            )
            SELECT count(*), count(*) FILTER (WHERE NOT has_cutoff_revision),
                   count(DISTINCT (end_ts, symbol)) FILTER (WHERE NOT has_cutoff_revision)
            FROM articles
            """
        ).fetchone()
    return {
        "known_article_symbol_windows": known,
        "article_symbol_windows_without_cutoff_revision": missing,
        "symbol_windows_affected_by_missing_revision": affected,
    }


def main():
    evidence = load_evidence()
    weeks = sum(split(evidence.weeks), [])
    paths = (
        OLD / "news/news_v1.duckdb",
        ROOT.parent / "AlphaAllocationV1/data/v1_holdout/news/news_v1.duckdb",
    )
    windows = [NewsWindow(*monday_window_bounds(w.start.date())) for w in weeks]
    news = np.zeros((len(weeks), len(evidence.symbols), len(NEWS_ASSET)))
    globals_ = np.zeros((len(weeks), len(NEWS_GLOBAL)))
    audit = {}
    for path, choice in zip(
        paths,
        (
            [i for i, w in enumerate(windows) if w.end_inclusive.year <= 2025],
            [i for i, w in enumerate(windows) if w.end_inclusive.year >= 2026],
        ),
        strict=True,
    ):
        store = ArchivedStore(path)
        selected_windows = [windows[i] for i in choice]
        cutoffs = [weeks[i].cutoff.tz_localize("UTC").to_pydatetime() for i in choice]
        inputs = load_historical_ppo_news_features(
            cutoffs, evidence.symbols, store=store
        )
        for i, cutoff in zip(choice, cutoffs, strict=True):
            active = np.flatnonzero(weeks[i].eligible)
            rows = [inputs[cutoff][evidence.symbols[j]] for j in active]
            sentiment = np.array([r.raw_sentiment for r in rows])
            ranks = (rankdata(sentiment) - 1) / (len(rows) - 1)
            news[i, active] = np.column_stack(
                [
                    ranks,
                    sentiment,
                    [r.log1p_article_count for r in rows],
                    [r.news_recency for r in rows],
                    [r.sentiment_dispersion for r in rows],
                    [r.average_confidence for r in rows],
                    np.log1p([r.unique_source_count for r in rows]),
                    [r.has_news for r in rows],
                ]
            )
            globals_[i] = np.median(sentiment), np.mean([r.has_news for r in rows])
        covered = len(selected_windows) * len(evidence.symbols)
        with path.open("rb") as handle:
            digest = hashlib.file_digest(handle, "sha256").hexdigest()
        audit[str(path.relative_to(ROOT.parents[1]))] = {
            "sha256": digest,
            "start": selected_windows[0].end_inclusive.isoformat(),
            "end": selected_windows[-1].end_inclusive.isoformat(),
            "weeks": len(choice),
            "covered_symbol_windows": covered,
            "asset_weeks_with_cutoff_eligible_news": int(news[choice, :, -1].sum()),
            **audit_stored_revisions(store, selected_windows, evidence.symbols),
        }
        print(
            f"Loaded {covered} covered symbol-weeks from {path.parent.parent.name}",
            flush=True,
        )
    if not np.array_equal(news[:, :, -1].astype(bool), news[:, :, 2] > 0):
        raise ValueError("news presence disagrees with article count")
    np.savez_compressed(
        ROOT / "news_cache.npz",
        asset=news.astype(np.float32),
        market=globals_,
        dates=[str(w.cutoff.date()) for w in weeks],
        symbols=evidence.symbols,
    )
    (ROOT / "news_coverage.json").write_text(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
