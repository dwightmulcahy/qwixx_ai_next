"""Regression coverage for player career persistence and result calculations."""
from types import SimpleNamespace
import json
import sqlite3
import time

import pytest

from qwixx_ai.core import Board, Game
from qwixx_ai.player_stats import PlayerStats


def completed(scores, penalties=0, turns=19):
    return SimpleNamespace(
        done=True,
        scores=lambda: scores,
        boards=[SimpleNamespace(penalties=penalties, row_scores=lambda locks: [0, 0, 0, 0])],
        locks=set(),
        turn=turns,
    )


def test_profiles_and_completed_results_survive_restart(tmp_path):
    path = tmp_path / "players.sqlite3"
    store = PlayerStats(path)
    player = store.create_profile("Dice Master")
    with pytest.raises(ValueError, match="already exists"):
        store.create_profile("dice master")
    assert store.profiles() == [player]
    assert not store.record("unfinished", player["id"], "champion", SimpleNamespace(done=False))
    assert store.record("one", player["id"], "champion", completed([70, 60, 55, 42], 1))
    assert not store.record("one", player["id"], "champion", completed([70, 60, 55, 42], 1))
    assert store.record("two", player["id"], "beginner", completed([35, 80, 70, 60], 2))
    assert store.record("three", player["id"], "champion", completed([80, 80, 60, 40], 0))
    assert store.record("four", player["id"], "champion", completed([90, 55, 70, 65], 0))
    stats = store.stats(player["id"])
    assert (stats["games"], stats["wins"], stats["losses"], stats["ties"]) == (4, 2, 1, 1)
    assert stats["win_rate"] == 50.0
    assert stats["average_score"] == 68.8
    assert stats["average_place"] == 1.75
    assert stats["highest_score"] == 90
    assert stats["lowest_score"] == 35
    assert stats["current_win_streak"] == 1
    assert stats["longest_win_streak"] == 1
    assert len(stats["recent"]) == 4
    assert [g["place"] for g in stats["recent"]] == [1, 1, 4, 1]
    champion = store.stats(player["id"], difficulty="champion")
    assert champion["games"] == 3
    assert champion["average_place"] == 1.0
    assert champion["by_difficulty"]["champion"]["average_place"] == 1.0
    assert stats["by_difficulty"]["beginner"]["average_place"] == 4.0
    store.db.close()
    reopened = PlayerStats(path)
    assert reopened.stats(player["id"])["games"] == 4
    reopened.db.close()


def test_existing_results_are_migrated_and_places_backfilled(tmp_path):
    path = tmp_path / "legacy.sqlite3"
    db = sqlite3.connect(path)
    db.execute("CREATE TABLE players (id TEXT PRIMARY KEY, name TEXT NOT NULL UNIQUE COLLATE NOCASE, created REAL NOT NULL, email TEXT)")
    db.execute("""CREATE TABLE results (
        session_id TEXT PRIMARY KEY, player_id TEXT NOT NULL, difficulty TEXT NOT NULL,
        score INTEGER NOT NULL, penalties INTEGER NOT NULL, turns INTEGER NOT NULL,
        scores TEXT NOT NULL, result TEXT NOT NULL, created REAL NOT NULL)""")
    db.execute("CREATE TABLE auth_codes (email TEXT PRIMARY KEY, digest TEXT NOT NULL, expires REAL NOT NULL, attempts INTEGER NOT NULL, sent REAL NOT NULL, name TEXT)")
    db.execute("CREATE TABLE auth_sessions (token_hash TEXT PRIMARY KEY, player_id TEXT NOT NULL, expires REAL NOT NULL)")
    db.execute("INSERT INTO players VALUES (?,?,?,?)", ("p1","Legacy",time.time(),"legacy@example.com"))
    db.execute("INSERT INTO results VALUES (?,?,?,?,?,?,?,?,?)",
               ("g1","p1","champion",55,0,20,json.dumps([55,80,50,40]),"loss",time.time()))
    db.execute("INSERT INTO results VALUES (?,?,?,?,?,?,?,?,?)",
               ("g2","p1","champion",80,0,20,json.dumps([80,80,50,40]),"tie",time.time()+1))
    db.commit();db.close()

    store = PlayerStats(path)
    columns = {row[1] for row in store.db.execute("PRAGMA table_info(results)")}
    assert "place" in columns
    assert "ai_names" in columns
    assert "highest_row_score" in columns
    assert store.db.execute("SELECT highest_row_score FROM results").fetchall() == [(None,), (None,)]
    assert store.leaderboard()["rankings"]["highest_row_score"] == []
    assert store.leaderboard()["rankings"]["highest_score"][0]["highest_score"] == 80
    assert store.db.execute("SELECT place FROM results ORDER BY created").fetchall() == [(2,), (1,)]
    assert store.stats("p1")["average_place"] == 1.5
    store.db.close()


def test_ai_stats_are_derived_from_saved_score_arrays(tmp_path):
    store = PlayerStats(tmp_path / "players.sqlite3")
    player = store.create_profile("Human")
    assert store.record("g1", player["id"], "champion", completed([100, 90, 80, 70]))
    assert store.record("g2", player["id"], "champion", completed([50, 90, 80, 70]))
    assert store.record("g3", player["id"], "champion", completed([50, 90, 90, 70]))

    stats = store.ai_stats()
    assert stats["games"] == 3
    assert stats["difficulty"] == "all"
    assert [p["name"] for p in stats["players"]] == [
        "AI-Sir Rolls-a-Lot", "AI-Dicey McDiceface", "AI-Count von Qwixx"
    ]
    sir, dicey, count = stats["players"]
    assert (sir["wins"], sir["ties"], sir["losses"]) == (1, 1, 1)
    assert sir["win_rate"] == 33.3
    assert sir["average_score"] == 90.0
    assert sir["average_place"] == 1.33
    assert sir["highest_score"] == 90
    assert sir["lowest_score"] == 90
    assert sir["longest_win_streak"] == 1
    assert (dicey["wins"], dicey["ties"], dicey["losses"]) == (0, 1, 2)
    assert dicey["average_place"] == 2.0
    assert count["wins"] == 0
    assert count["average_place"] == 3.33

    empty = store.ai_stats("beginner")
    assert empty["games"] == 0
    assert all(p["games"] == 0 for p in empty["players"])
    with pytest.raises(ValueError):
        store.ai_stats("impossible")
    store.db.close()


def test_ai_stats_follow_ai_identity_after_seat_shuffle(tmp_path):
    store = PlayerStats(tmp_path / "players.sqlite3")
    player = store.create_profile("Human")
    shuffled = ["AI-Count von Qwixx", "AI-Sir Rolls-a-Lot", "AI-Dicey McDiceface"]
    assert store.record("shuffle", player["id"], "champion", completed([40, 90, 80, 70]), shuffled)

    stats = {p["name"]: p for p in store.ai_stats()["players"]}
    assert stats["AI-Count von Qwixx"]["average_score"] == 90.0
    assert stats["AI-Sir Rolls-a-Lot"]["average_score"] == 80.0
    assert stats["AI-Dicey McDiceface"]["average_score"] == 70.0
    with pytest.raises(ValueError, match="Invalid AI seating"):
        store.record("bad", player["id"], "champion", completed([40, 90, 80, 70]), ["A", "B", "C"])
    store.db.close()


def test_rejects_invalid_players_and_difficulties(tmp_path):
    store = PlayerStats(tmp_path / "players.sqlite3")
    with pytest.raises(ValueError):
        store.create_profile(" ")
    with pytest.raises(ValueError):
        store.stats("unknown")
    player = store.create_profile("Tester")
    with pytest.raises(ValueError):
        store.stats(player["id"], difficulty="impossible")
    store.db.close()


def test_leaderboard_only_verified_players_and_ranking_filters(tmp_path):
    store = PlayerStats(tmp_path / "players.sqlite3")
    registered = store.create_profile("Registered")
    second = store.create_profile("Second")
    guest = store.create_profile("Guest")
    with store.lock:
        store.db.execute("UPDATE players SET email=? WHERE id=?", ("registered@example.com", registered["id"]))
        store.db.execute("UPDATE players SET email=? WHERE id=?", ("second@example.com", second["id"]))
        store.db.commit()
    for i in range(5):
        assert store.record(f"r-{i}", registered["id"], "champion", completed([70+i, 30, 20, 10]))
    store.record("s-1", second["id"], "beginner", completed([100, 20, 10, 5]))
    for i in range(2,6):
        store.record(f"s-{i}", second["id"], "beginner", completed([50+i, 70, 40, 30]))
    store.record("guest", guest["id"], "champion", completed([150, 20, 10, 5]))
    result = store.leaderboard()
    assert result["registered_players"] == 2
    assert [p["name"] for p in result["rankings"]["most_wins"]] == ["Registered", "Second"]
    assert result["rankings"]["highest_score"][0]["name"] == "Second"
    assert [p["name"] for p in result["rankings"]["win_rate"]] == ["Registered", "Second"]
    assert result["rankings"]["average_score"][0]["name"] == "Registered"
    assert [p["name"] for p in result["rankings"]["average_place"]] == ["Registered", "Second"]
    assert result["rankings"]["average_place"][0]["average_place"] == 1.0
    assert result["rankings"]["average_place"][1]["average_place"] == 1.8
    assert [p["name"] for p in result["rankings"]["longest_win_streak"]] == ["Registered", "Second"]
    assert result["rankings"]["longest_win_streak"][0]["longest_win_streak"] == 5
    assert result["rankings"]["longest_win_streak"][1]["longest_win_streak"] == 1
    champion = store.leaderboard("champion")
    assert [p["name"] for p in champion["rankings"]["most_wins"]] == ["Registered"]
    assert champion["rankings"]["longest_win_streak"][0]["longest_win_streak"] == 5
    assert "email" not in str(result)
    with pytest.raises(ValueError):
        store.leaderboard("impossible")
    store.db.close()


def test_challenge_champion_stats_and_leaderboard_are_separate(tmp_path):
    store = PlayerStats(tmp_path / "players.sqlite3")
    player = store.create_profile("Challenger")
    with store.lock:
        store.db.execute("UPDATE players SET email=? WHERE id=?", ("challenger@example.com", player["id"]))
        store.db.commit()

    assert store.record("standard", player["id"], "champion",
                        completed([60, 50, 40, 30]), game_mode="standard")
    assert store.record("challenge-1", player["id"], "champion",
                        completed([75, 70]), ["AI-Champion"], "challenge_champion")
    assert store.record("challenge-2", player["id"], "champion",
                        completed([55, 80]), ["AI-Champion"], "challenge_champion")

    stats = store.stats(player["id"])
    assert stats["games"] == 1
    assert stats["wins"] == 1
    assert stats["challenge_champion"] == {
        "games": 2, "wins": 1, "losses": 1, "ties": 0,
        "win_rate": 50.0, "average_score": 65.0,
        "highest_score": 75, "longest_win_streak": 1,
    }

    standard = store.leaderboard("champion")
    challenge = store.leaderboard("champion", game_mode="challenge_champion")
    assert standard["game_mode"] == "standard"
    assert standard["rankings"]["most_games"][0]["games"] == 1
    assert challenge["game_mode"] == "challenge_champion"
    assert challenge["rankings"]["most_games"][0]["games"] == 2
    assert challenge["rankings"]["most_wins"][0]["wins"] == 1
    store.db.close()


@pytest.mark.parametrize("difficulty,mode,scores", [
    ("invalid", "standard", [60, 50, 40, 30]),
    ("beginner", "challenge_champion", [60, 50]),
    ("advanced", "challenge_champion", [60, 50]),
])
def test_invalid_ranked_difficulty_cannot_pollute_results(tmp_path, difficulty, mode, scores):
    store = PlayerStats(tmp_path / "players.sqlite3")
    player = store.create_profile("Tester")
    try:
        with pytest.raises(ValueError):
            store.record("invalid", player["id"], difficulty, completed(scores), game_mode=mode)
        assert store.db.execute("SELECT COUNT(*) FROM results").fetchone()[0] == 0
    finally:
        store.db.close()


def test_duplicate_challenge_result_cannot_change_winner(tmp_path):
    store = PlayerStats(tmp_path / "players.sqlite3")
    player = store.create_profile("Tester")
    try:
        assert store.record("same", player["id"], "champion", completed([40, 70]), game_mode="challenge_champion")
        assert not store.record("same", player["id"], "champion", completed([100, 10]), game_mode="challenge_champion")
        stats = store.stats(player["id"])["challenge_champion"]
        assert stats["games"] == 1
        assert stats["wins"] == 0
        assert stats["losses"] == 1
    finally:
        store.db.close()


def test_row_scoring_matches_game_total_and_counts_only_earned_lock_bonus():
    board = Board(rows=[list(range(2, 13)), list(range(2, 12)),
                        [12, 11, 9, 8, 5, 2], []], penalties=2)
    assert board.row_scores({0, 1, 2, 3}) == [78, 55, 28, 0]
    assert board.score({0, 1, 2, 3}) == 151
    assert board.row_scores(set()) == [66, 55, 21, 0]


def test_highest_row_leaderboard_persists_filters_and_excludes_unknown(tmp_path):
    path = tmp_path / "rows.sqlite3"
    store = PlayerStats(path)

    def player(name, registered=True):
        pid = store.create_profile(name)["id"]
        if registered:
            store.db.execute("UPDATE players SET email=? WHERE id=?", (name + "@example.com", pid))
            store.db.commit()
        return pid

    def game(marks, *, locked=False, n=4):
        g = Game(n=n, seed=1)
        g.boards[0].rows[0] = list(range(2, 2 + marks))
        if locked:
            g.boards[0].rows[0][-1] = 12
            g.locks.add(0)
        g.boards[0].penalties = 2
        # Another player's full row must not be included in the human ranking.
        g.boards[1].rows[2] = list(range(12, 1, -1))
        g.locks.add(2)
        g.boards[1].penalties = 4
        assert g.done
        return g

    alice, bob, old, guest = (player("Alice"), player("Bob"),
                              player("Legacy"), player("Guest", False))
    assert store.record("alice-1", alice, "champion", game(10, locked=True))
    assert store.record("alice-2", alice, "champion", game(5))
    assert store.record("bob-1", bob, "champion", game(10))
    assert not store.record("bob-1", bob, "champion", game(11, locked=True))
    assert store.record("legacy", old, "champion", game(11, locked=True))
    store.db.execute("UPDATE results SET highest_row_score=NULL WHERE session_id='legacy'")
    store.db.commit()
    assert store.record("guest", guest, "champion", game(11, locked=True))
    assert store.record("bob-beginner", bob, "beginner", game(11, locked=True))
    assert store.record("bob-challenge", bob, "champion", game(11, locked=True, n=2),
                        game_mode="challenge_champion")
    # Zero is a known score, not an unknown historical result.
    zero = player("Zero")
    assert store.record("zero", zero, "champion", game(0))
    store.db.close()

    store = PlayerStats(path)
    try:
        ranking = store.leaderboard("champion")["rankings"]["highest_row_score"]
        assert [(p["name"], p["highest_row_score"]) for p in ranking] == [
            ("Alice", 66), ("Bob", 55), ("Zero", 0)]
        assert store.leaderboard("champion", limit=1)["rankings"]["highest_row_score"] == ranking[:1]
        assert store.leaderboard("beginner")["rankings"]["highest_row_score"][0]["highest_row_score"] == 78
        assert store.leaderboard("champion", game_mode="challenge_champion")["rankings"]["highest_row_score"][0]["highest_row_score"] == 78
        assert store.leaderboard()["rankings"]["highest_row_score"][0]["name"] == "Bob"
        assert any(p["name"] == "Legacy" for p in store.leaderboard("champion")["rankings"]["highest_score"])
        assert "email" not in str(ranking)
        for i in range(12):
            pid = player(f"Extra{i:02}")
            assert store.record(f"extra-{i}", pid, "champion", game(1))
        limited = store.leaderboard("champion", limit=99)["rankings"]["highest_row_score"]
        assert len(limited) == 10
        assert [p["name"] for p in limited[2:]] == [f"Extra{i:02}" for i in range(8)]
    finally:
        store.db.close()
