"""Rank-band migration and first-device behavior through real allocation routes."""

import sqlite3
from concurrent.futures import ThreadPoolExecutor

import pytest
from fastapi.testclient import TestClient

from brain_api.core.strategy_partitions import (
    ALL_PARTITIONS,
    DOUBLE_HRP_LEGACY_PARTITIONS,
)
from brain_api.main import app
from brain_api.storage.sticky_history import (
    StickyHistoryRepository,
    WeightRow,
    get_sticky_history_repo,
)

PARTITIONS = [
    ("halal_new", "halal_new_double_hrp_rank_band", ""),
    ("halal_india_double_hrp", "halal_india_double_hrp_rank_band", ".NS"),
]


def seed(repo, partition, week="202648", suffix="", completed=True):
    rows = [
        WeightRow(
            universe=partition,
            year_week=week,
            as_of_date="2026-11-23",
            stock=f"S{i:02}{suffix}",
            stage1_rank=i,
            initial_allocation_pct=4.0 if i == 25 else 0.5,
            final_allocation_pct=50.0 if completed and i in (25, 26) else None,
            selected_in_final=i in (25, 26),
            selection_reason="sticky",
            run_id="paper:2026-11-23",
        )
        for i in range(1, 31)
    ]
    repo.persist_stage1(rows)
    return rows


@pytest.fixture
def repo(tmp_path):
    return StickyHistoryRepository(tmp_path / "new-device" / "sticky.db")


@pytest.fixture
def client(repo):
    app.dependency_overrides[get_sticky_history_repo] = lambda: repo
    with TestClient(app) as test_client:
        yield test_client
    app.dependency_overrides.pop(get_sticky_history_repo, None)


def request(client, partition, suffix="", **overrides):
    payload = {
        "universe": partition,
        "year_week": "202649",
        "as_of_date": "2026-11-30",
        "run_id": "paper:2026-11-30",
        "top_n": 15,
        "hold_threshold": 25,
        "current_scores": {f"S{i:02}{suffix}": (31 - i) / 100 for i in range(1, 31)},
    }
    payload.update(overrides)
    return client.post("/allocation/rank-band-top-n", json=payload)


@pytest.mark.parametrize(("legacy", "partition", "suffix"), PARTITIONS)
def test_bootstrap_keeps_rank25_despite_large_move_and_evicts_rank26(
    client, repo, legacy, partition, suffix
):
    original = seed(repo, legacy, suffix=suffix)
    seed(repo, legacy, week="202649", suffix=suffix)
    response = request(client, partition, suffix)
    assert response.status_code == 200
    body = response.json()
    assert body["previous_year_week_used"] == "202648"
    assert body["kept_count"] == 1
    assert body["fillers_count"] == 14
    assert f"S25{suffix}" in body["selected"]
    assert body["evicted_from_previous"] == {f"S26{suffix}": "rank_out_of_hold"}
    assert len(body["selected"]) == 15
    copied = repo.read_week(partition, "202648")
    assert len(copied) == len(original)
    for before, after in zip(original, copied, strict=True):
        assert after.run_id == before.run_id
        assert after.as_of_date == before.as_of_date
        assert after.initial_allocation_pct == before.initial_allocation_pct
        assert after.final_allocation_pct == before.final_allocation_pct
        if before.final_allocation_pct is not None:
            assert after.selection_reason == "bootstrap_previous_final"
    assert repo.read_week(legacy, "202648") == original
    current = repo.read_week(partition, "202649")
    assert all(r.signal_score is None for r in current)
    assert {r.stock: r.initial_allocation_pct for r in current} == {
        f"S{i:02}{suffix}": (31 - i) / 100 for i in range(1, 31)
    }
    assert request(client, partition, suffix).json() == body
    assert repo.read_week(partition, "202648") == copied
    prior = client.get(
        "/allocation/previous-final-allocation",
        params={"universe": partition, "current_year_week": "202649"},
    ).json()
    assert prior["final_weights_pct"] == {f"S25{suffix}": 50, f"S26{suffix}": 50}


@pytest.mark.parametrize(("legacy", "partition", "suffix"), PARTITIONS)
def test_fresh_device_and_incomplete_legacy_are_cold_starts(
    client, repo, legacy, partition, suffix
):
    seed(repo, legacy, suffix=suffix, completed=False)
    body = request(client, partition, suffix).json()
    assert body["previous_year_week_used"] is None
    assert body["kept_count"] == 0
    assert body["fillers_count"] == 15
    assert body["selected"] == [f"S{i:02}{suffix}" for i in range(1, 16)]
    assert repo.read_week(partition, "202648") == []


def test_new_device_without_any_history(client):
    body = request(client, PARTITIONS[0][1]).json()
    assert body["previous_year_week_used"] is None
    assert body["kept_count"] == 0
    assert len(body["selected"]) == body["fillers_count"] == 15


def test_bootstrap_skips_incomplete_week_and_never_overwrites_destination(repo):
    legacy, partition, _ = PARTITIONS[0]
    seed(repo, legacy, week="202647")
    seed(repo, legacy, completed=False)
    assert repo.bootstrap_from_legacy(legacy, partition, "202649") == "202647"
    copied = repo.read_week(partition, "202647")
    seed(repo, legacy)
    assert repo.bootstrap_from_legacy(legacy, partition, "202649") is None
    assert repo.read_week(partition, "202647") == copied
    assert repo.read_week(partition, "202648") == []


def test_existing_incomplete_destination_is_not_replaced(repo):
    legacy, partition, _ = PARTITIONS[0]
    seed(repo, legacy)
    seed(repo, partition, week="202649", completed=False)
    assert repo.bootstrap_from_legacy(legacy, partition, "202649") is None
    assert repo.read_week(partition, "202648") == []


def test_concurrent_bootstrap_copies_once(repo):
    legacy, partition, _ = PARTITIONS[0]
    seed(repo, legacy)
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(
            pool.map(
                lambda _: repo.bootstrap_from_legacy(legacy, partition, "202649"),
                range(2),
            )
        )
    assert sorted(results, key=str) == ["202648", None]
    assert len(repo.read_week(partition, "202648")) == 30


def test_database_errors_propagate(repo):
    repo.db_path.write_bytes(b"not a SQLite database")
    with pytest.raises(sqlite3.DatabaseError):
        repo.bootstrap_from_legacy(*PARTITIONS[0][:2], "202649")


def test_alpha_scores_still_use_signal_column(client, repo):
    assert request(client, "halal_new_alpha").status_code == 200
    rows = repo.read_week("halal_new_alpha", "202649")
    assert all(r.initial_allocation_pct is None for r in rows)
    assert all(r.signal_score is not None for r in rows)


def test_invalid_scores_do_not_bootstrap(client, repo):
    legacy, partition, _ = PARTITIONS[0]
    seed(repo, legacy)
    response = request(client, partition, current_scores={})
    assert response.status_code == 400
    assert repo.read_week(partition, "202648") == []


def test_failed_bootstrap_rolls_back(repo):
    legacy, partition, _ = PARTITIONS[0]
    original = seed(repo, legacy)
    with sqlite3.connect(repo.db_path) as conn:
        conn.execute(
            """
            CREATE TRIGGER reject_seed BEFORE INSERT ON stage1_weight_history
            WHEN NEW.universe = 'halal_new_double_hrp_rank_band'
            BEGIN SELECT RAISE(ABORT, 'test failure'); END
            """
        )
    with pytest.raises(sqlite3.IntegrityError, match="test failure"):
        repo.bootstrap_from_legacy(legacy, partition, "202649")
    assert repo.read_week(partition, "202648") == []
    assert repo.read_week(legacy, "202648") == original


def test_restored_database_preserves_carry_set(repo, tmp_path):
    legacy, partition, _ = PARTITIONS[0]
    seed(repo, legacy)
    repo.bootstrap_from_legacy(legacy, partition, "202649")
    backup_path = tmp_path / "restored.db"
    with (
        sqlite3.connect(repo.db_path) as source,
        sqlite3.connect(backup_path) as backup,
    ):
        source.backup(backup)
    restored = StickyHistoryRepository(backup_path)
    assert restored.read_previous_final_set(partition, "202649") == (
        repo.read_previous_final_set(partition, "202649")
    )


def test_corrupt_database_constructor_fails(tmp_path):
    path = tmp_path / "corrupt.db"
    path.write_bytes(b"not a SQLite database")
    with pytest.raises(sqlite3.DatabaseError):
        StickyHistoryRepository(path)


@pytest.mark.parametrize(("legacy", "partition", "suffix"), PARTITIONS)
def test_successor_partitions_are_registered_and_isolated(legacy, partition, suffix):
    assert partition in ALL_PARTITIONS
    assert DOUBLE_HRP_LEGACY_PARTITIONS[partition] == legacy
    assert partition != legacy
    assert len(ALL_PARTITIONS) == len(set(ALL_PARTITIONS))


@pytest.mark.parametrize(
    "error", [PermissionError("denied"), sqlite3.OperationalError("locked")]
)
def test_unreadable_history_is_not_a_cold_start(client, repo, monkeypatch, error):
    def fail_connect():
        raise error

    monkeypatch.setattr(repo, "_connect", fail_connect)
    with pytest.raises(type(error), match=str(error)):
        request(client, PARTITIONS[0][1])
