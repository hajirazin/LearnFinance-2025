"""Train price-state PPO ablations and replay them with the exact broker cost model."""

import argparse
import json
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from scipy.stats import rankdata, spearmanr
from torch import nn

from brain_api.core.hrp import compute_hrp_weights
from brain_api.core.ppo_discovery.config import PPODiscoveryConfig
from brain_api.core.ppo_discovery.diagnostics import (
    compute_portfolio_transition_diagnostics,
)
from brain_api.core.ppo_discovery.environment import _post_rebalance_weights
from brain_api.core.ppo_discovery.evaluator import evaluate_policy_weeks
from brain_api.core.ppo_discovery.policy import PPODiscoveryActorCritic
from brain_api.core.ppo_discovery.rewards import ppo_discovery_reward
from brain_api.core.ppo_discovery.rollout import RolloutStep
from brain_api.core.ppo_discovery.schemas import CanonicalPPOState
from brain_api.core.ppo_discovery.set_encoder import PPODiscoverySetEncoder
from brain_api.core.ppo_discovery.trainer import train_ppo_discovery

from analysis_utils import Normalizer, add_holm, paired_blocks
from data import ASSET, GLOBAL, ROOT, load_evidence, split
from market import REGIME, market_features
from news import NEWS_ASSET, NEWS_GLOBAL

ASSET_INPUTS = ASSET + (
    "universe_beta_126d",
    "universe_correlation_126d",
    "current_weight",
)
GLOBAL_INPUTS = GLOBAL + ("current_cash",)
BASE = (
    "momentum_5d",
    "momentum_20d",
    "momentum_12_1",
    "volatility_20d",
    "current_weight",
    "current_cash",
)
GROUPS = {
    "momentum": BASE[:3],
    "risk": ASSET_INPUTS[3:7] + ASSET_INPUTS[10:12],
    "liquidity": ASSET_INPUTS[7:10],
    "market": GLOBAL,
    "holdings": BASE[-2:],
}
FULL = ASSET_INPUTS + GLOBAL_INPUTS
ARMS = {
    "price_control": BASE,
    "full": FULL,
    **{
        f"full_minus_{g}": tuple(c for c in FULL if c not in cols)
        for g, cols in GROUPS.items()
    },
}


CANONICAL_NEWS = NEWS_ASSET[:4] + NEWS_GLOBAL
CANONICAL = BASE + CANONICAL_NEWS + (GLOBAL[0],) + REGIME[:3]
MARKET_ASSETS = ASSET_INPUTS[:-1] + NEWS_ASSET + ("current_weight",)
MARKET_GLOBALS = GLOBAL + NEWS_GLOBAL + REGIME + ("current_cash",)
MARKET_FULL = MARKET_ASSETS + MARKET_GLOBALS
MARKET_GROUPS = {
    **{g: columns for g, columns in GROUPS.items() if g != "market"},
    "breadth": GLOBAL,
    "regime": REGIME,
    "news": NEWS_ASSET + NEWS_GLOBAL,
    "news_tone": NEWS_ASSET[:2] + NEWS_GLOBAL[:1],
    "news_attention": NEWS_ASSET[2:4] + NEWS_ASSET[5:] + NEWS_GLOBAL[1:],
    "news_rank": NEWS_ASSET[:1],
    "news_raw": NEWS_ASSET[1:2],
}
MARKET_ARMS = {
    "canonical_inputs": CANONICAL,
    "full": MARKET_FULL,
    **{
        f"full_minus_{g}": tuple(c for c in MARKET_FULL if c not in cols)
        for g, cols in MARKET_GROUPS.items()
    },
}


class ResearchPolicy(PPODiscoveryActorCritic):
    """Use the real PPO heads with precomputed, fixed temporal embeddings."""

    def __init__(self, config, active, embedding_width, asset_names, global_names):
        super().__init__(config)
        self.temporal = nn.Identity()
        self.register_buffer(
            "asset_active", torch.tensor([c in active for c in asset_names])
        )
        self.register_buffer(
            "global_active", torch.tensor([c in active for c in global_names])
        )
        self.global_projection = (
            nn.Linear(len(global_names), 7, bias=False)
            if len(global_names) > 7
            else None
        )
        self.set_encoder = PPODiscoverySetEncoder(
            token_width=embedding_width + len(asset_names),
            n_layers=config.set_layers,
            ffn_dim=config.set_ff,
            dropout=config.dropout,
            n_globals=7,  # Preserve the production actor and critic head shapes.
        )

    def encode(
        self, history, asset_features, globals_, asset_mask, temporal_embeddings=None
    ):
        embeddings = history if temporal_embeddings is None else temporal_embeddings
        global_inputs = globals_ * self.global_active
        if self.global_projection is None:
            global_inputs = nn.functional.pad(
                global_inputs, (0, 7 - global_inputs.shape[-1])
            )
        else:
            global_inputs = self.global_projection(global_inputs)
        tokens = torch.cat([embeddings, asset_features * self.asset_active], dim=-1)
        encoded, pooled, _ = self.set_encoder(tokens, asset_mask, global_inputs)
        return encoded, pooled


@dataclass
class ReplayWeek:
    week: object
    features: np.ndarray
    globals: np.ndarray
    embeddings: np.ndarray
    closes: np.ndarray
    symbols: tuple[str, ...]
    index: dict[str, int]


def raw_signals(evidence, week):
    out = week.signals[week.eligible].astype(float)
    rank = (rankdata(out[:, :4], axis=0) - 1) / (len(out) - 1)
    out[:, :4] = rank
    returns = evidence.daily[
        week.anchor - 125 : week.anchor + 1, week.eligible, 0
    ].astype(float)
    # Leave each asset out of its market proxy to avoid mechanical self-correlation.
    market = (returns.sum(axis=1, keepdims=True) - returns) / (returns.shape[1] - 1)
    centered = returns - returns.mean(axis=0)
    market -= market.mean(axis=0)
    cov = (centered * market).mean(axis=0)
    market_scale = market.std(axis=0)
    beta = np.divide(
        cov, market_scale**2, out=np.zeros_like(cov), where=market_scale > 0
    )
    denom = centered.std(axis=0) * market_scale
    corr = np.divide(cov, denom, out=np.zeros_like(cov), where=denom > 0)
    return np.column_stack([out, beta, corr])


def prepare(evidence, train, dev, test, cache, *, use_market=False):
    weeks = train + dev + test
    expected = [str(w.cutoff.date()) for w in weeks]
    if list(cache["dates"]) != expected or tuple(cache["symbols"]) != evidence.symbols:
        raise ValueError("temporal encoder cache does not match the replay archive")
    embeddings = cache["embeddings"]
    rows = [raw_signals(evidence, w) for w in weeks]
    all_globals = np.stack([w.market for w in weeks])
    asset_names, global_names = ASSET_INPUTS, GLOBAL_INPUTS
    benchmark, hmm_cutoff = None, None
    if use_market:
        asset_names, global_names = MARKET_ASSETS, MARKET_GLOBALS
        with np.load(ROOT / "news_cache.npz") as news:
            if (
                list(news["dates"]) != expected
                or tuple(news["symbols"]) != evidence.symbols
            ):
                raise ValueError("news cache does not match the replay archive")
            rows = [
                np.column_stack([row, news_asset[w.eligible]])
                for w, row, news_asset in zip(weeks, rows, news["asset"], strict=True)
            ]
            regime, benchmark, hmm_cutoff = market_features(train, weeks)
            all_globals = np.column_stack([all_globals, news["market"], regime])
    prices = np.concatenate(rows[: len(train)])
    globals_ = all_globals[: len(train)]
    price_encodings = np.concatenate(
        [
            enc[w.eligible]
            for w, enc in zip(train, embeddings[: len(train)], strict=True)
        ]
    )
    asset_scaler, global_scaler, embedding_scaler = map(
        Normalizer.fit, (prices, globals_, price_encodings)
    )
    audit = {
        "asset_features": {
            "names": asset_names[:-1],
            **asset_scaler.audit(prices),
        },
        "global_features": {
            "names": global_names[:-1],
            **global_scaler.audit(globals_),
        },
        "embeddings": embedding_scaler.audit(price_encodings),
        "hmm_train_end": hmm_cutoff,
        "dynamic": {
            "current_weight": "log1p(15 * weight) / log(16)",
            "current_cash": "cash / portfolio value, already a unit share",
        },
    }
    correlations = spearmanr(prices, axis=0).statistic
    audit["asset_spearman"] = sorted(
        [
            {"first": a, "second": b, "rho": float(correlations[i, j])}
            for i, a in enumerate(asset_names[:-1])
            for j, b in enumerate(asset_names[:-1])
            if j > i
        ],
        key=lambda p: -abs(p["rho"]),
    )
    index = {s: i for i, s in enumerate(evidence.symbols)}
    result = []
    for w, price, enc, signals in zip(
        weeks, rows, embeddings, all_globals, strict=True
    ):
        features = np.zeros((len(index), len(asset_names)), dtype=np.float32)
        features[w.eligible, :-1] = asset_scaler.apply(price)
        embedded = np.zeros_like(enc)
        embedded[w.eligible] = embedding_scaler.apply(enc[w.eligible])
        gl = np.zeros(len(global_names), dtype=np.float32)
        gl[:-1] = global_scaler.apply(signals[None, :])[0]
        cutoff_returns = evidence.daily[w.anchor - 249 : w.anchor + 1, :, 0]
        result.append(
            ReplayWeek(
                w, features, gl, embedded, cutoff_returns, evidence.symbols, index
            )
        )
    spy = None if benchmark is None else benchmark[-len(test) :]
    return (
        result[: len(train)],
        result[-len(test) :],
        audit,
        (asset_names, global_names),
        spy,
    )


def state_with_book(row, book):
    features = row.features.copy()
    globals_ = row.globals.copy()
    holdings = tuple(s for s, weight in book.items() if s != "CASH" and weight > 0)
    for s in holdings:
        i = row.index[s]
        if not row.week.eligible[i]:
            raise ValueError(f"{s} became ineligible on {row.week.start.date()}")
        features[i, -1] = np.log1p(15 * book[s]) / np.log(16)
    globals_[-1] = book["CASH"]
    return CanonicalPPOState(
        symbols=row.symbols,
        asset_mask=row.week.eligible,
        price_history=row.embeddings,
        asset_features=features,
        globals=globals_,
        current_weights=book,
        news_by_symbol={},
        audit_news={},
        exclusions={},
        universe_snapshot=None,
        evidence_manifest={},
        state_digest="",
        as_of=str(row.week.cutoff.date()),
        held_symbols=holdings,
    )


def execute(row, prior, target, config):
    symbols = (set(prior) | set(target)) - {"CASH"}
    prices = {s: row.week.opens[row.index[s]] for s in symbols}
    returns = {s: row.week.returns[row.index[s]] for s in symbols}
    if any(not np.isfinite(r) for r in returns.values()):
        raise ValueError(
            f"missing realized marks for held stocks on {row.week.start.date()}"
        )
    reward, _, cost, net_log = ppo_discovery_reward(
        prior_weights=prior,
        target_weights=target,
        symbol_returns=returns,
        symbol_prices=prices,
        nav_usd=config.training_nav_usd,
        config=config,
    )
    post = _post_rebalance_weights(target, returns, prices, cost)
    movement = compute_portfolio_transition_diagnostics(
        prior, target, transaction_cost_fraction=cost
    )
    return post, reward, net_log, movement


def episode(policy, cache, rows, config):
    prior = {"CASH": 1.0}
    rollout = []
    policy.eval()
    for i, row in enumerate(rows):
        state = state_with_book(row, prior)
        with torch.no_grad():
            action, value, logp = policy.sample_action_value_log_prob(
                state, temporal_embeddings=cache.get(state)
            )
        prior, reward, net, movement = execute(
            row, prior, action.percentage_weights, config
        )
        rollout.append(
            RolloutStep(
                state,
                action,
                reward,
                value,
                logp,
                i == len(rows) - 1,
                net,
                movement,
            )
        )
    return rollout


def reweight(row, target, kind):
    names = [s for s in target if s != "CASH"]
    if not names:
        return {"CASH": 1.0}
    if kind == "equal":
        weights = np.ones(len(names))
    elif kind == "inverse_volatility":
        vols = row.week.signals[
            [row.index[s] for s in names], ASSET.index("volatility_20d")
        ]
        weights = 1.0 / np.maximum(vols, 1e-6)
    elif kind == "hrp":
        returns = pd.DataFrame(
            row.closes[:, [row.index[s] for s in names]], columns=names
        )
        # A 250-bar price-encoder window supplies these trailing risk-model observations.
        hrp = compute_hrp_weights(returns)
        weights = np.array([hrp[s] for s in names])
    else:
        raise ValueError(f"unknown comparator {kind}")
    weights = weights / weights.sum() * (1 - target["CASH"])
    return {**dict(zip(names, weights, strict=True)), "CASH": target["CASH"]}


def evaluate(policy, rows, config, *, comparators=False):
    names = (
        ("policy", "equal", "inverse_volatility", "hrp") if comparators else ("policy",)
    )
    books = {name: {"CASH": 1.0} for name in names}
    outcomes = {name: [] for name in names}
    for row in rows:
        state = state_with_book(row, books["policy"])
        target = policy.infer_weights(state)
        for name in names:
            chosen = target if name == "policy" else reweight(row, target, name)
            books[name], _, net, movement = execute(row, books[name], chosen, config)
            outcomes[name].append(
                {
                    "net_log": net,
                    "turnover": movement.turnover,
                    "cost": movement.transaction_cost_fraction,
                    "count": len(chosen) - 1,
                    "cash": chosen["CASH"],
                }
            )
    return {name: pd.DataFrame(records) for name, records in outcomes.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=520)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 123])
    parser.add_argument(
        "--market",
        action="store_true",
        help="Include canonical news and SPY/VIX evidence.",
    )
    subset = parser.add_mutually_exclusive_group()
    subset.add_argument(
        "--budget-check",
        action="store_true",
        help="Run the canonical, full and no-news presets at the specified larger budget.",
    )
    subset.add_argument(
        "--tone-check",
        action="store_true",
        help="Refit the news-tone ablation for paired comparison with the full budget check.",
    )
    args = parser.parse_args()
    if (args.budget_check or args.tone_check) and not args.market:
        parser.error("Allocation subsets require --market")
    torch.set_num_threads(3)
    evidence = load_evidence()
    folds = split(evidence.weeks)
    with np.load(ROOT / "encoder_cache.npz") as cache:
        train, test, audit, fields, spy = prepare(
            evidence, *folds, cache, use_market=args.market
        )
    arms = MARKET_ARMS if args.market else ARMS
    control = next(iter(arms))
    output = "allocation_market" if args.market else "allocation"
    if args.budget_check:
        arms = {
            name: arms[name] for name in ("canonical_inputs", "full", "full_minus_news")
        }
        output = "allocation_budget"
    if args.tone_check:
        arms = {"full_minus_news_tone": arms["full_minus_news_tone"]}
        output = "allocation_tone"
    config = PPODiscoveryConfig(
        set_layers=1,
        set_ff=128,
        total_timesteps=args.steps,
        freeze_encoder_updates=10**8,
        ppo_epochs=2,
        minibatch_size=16,
        ppo_microbatch_size=4,
    )
    results = {"budget": vars(args), "normalization_audit": audit, "arms": {}}
    outcomes = {}
    if spy is not None:
        results["spy_benchmark"] = evaluate_policy_weeks(spy)
    for name, active in arms.items():
        outcomes[name] = []
        for seed in args.seeds:
            print(f"allocation {name}, seed {seed}", flush=True)
            torch.manual_seed(seed)
            policy = ResearchPolicy(
                config, active, train[0].embeddings.shape[1], *fields
            )
            training = train_ppo_discovery(
                policy,
                lambda p, cache: episode(p, cache, train, config),
                config=config,
                seed=seed,
            )
            evaluated = evaluate(policy, test, config, comparators=(name == control))
            outcomes[name].append(evaluated.pop("policy"))
            for arm, value in evaluated.items():
                outcomes.setdefault(arm, []).append(value)
            print(
                f"  {name}, seed {seed}, steps={training['timesteps']:.0f} completed",
                flush=True,
            )
        results["arms"][name] = {"active_features": active}
        (ROOT / f"{output}_partial.json").write_text(
            json.dumps(
                {
                    **results,
                    "net_returns": {
                        key: [frame.net_log.tolist() for frame in frames]
                        for key, frames in outcomes.items()
                    },
                },
                allow_nan=False,
            )
        )
    for name, frames in outcomes.items():
        reports = [
            {
                **evaluate_policy_weeks(frame.net_log),
                **frame.drop(columns="net_log").mean().to_dict(),
            }
            for frame in frames
        ]
        results["arms"].setdefault(name, {}).update(
            {
                "mean_metrics": pd.DataFrame(reports).mean().to_dict(),
                "by_seed": dict(zip(args.seeds, reports, strict=True)),
            }
        )
    average = {
        name: np.mean([frame.net_log for frame in frames], axis=0)
        for name, frames in outcomes.items()
    }
    contrasts = {
        "full": control,
        **{name: "full" for name in arms if name.startswith("full_minus_")},
    }
    results["paired_net"] = {
        f"{name}_vs_{control}": paired_blocks(average[name] - average[control])
        for name, control in contrasts.items()
        if name in average and control in average
    }
    add_holm(results["paired_net"])
    results["matched_baskets"] = {
        f"{name}_vs_equal": paired_blocks(average[name] - average["equal"])
        for name in (control, "inverse_volatility", "hrp")
        if "equal" in average
    }
    add_holm(results["matched_baskets"])
    (ROOT / f"{output}_results.json").write_text(
        json.dumps(results, indent=2, allow_nan=False)
    )
    pd.DataFrame(
        {
            "start": [row.week.start.date() for row in test],
            **average,
            **({"spy": spy} if spy is not None else {}),
        }
    ).to_csv(ROOT / f"{output}_weekly.csv", index=False)


if __name__ == "__main__":
    main()
