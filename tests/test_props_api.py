"""Prop endpoints respond, never show anytime TD, and rate every card."""
import pytest
from sqlalchemy import text


@pytest.mark.parametrize("path", ["/api/props/today", "/api/props/passing", "/api/props/rushing", "/api/props/receiving"])
def test_prop_endpoints(client, path):
    r = client.get(path)
    assert r.status_code == 200
    body = r.json()
    assert body["count"] >= len(body["props"])
    assert all(p["prop_type"] != "anytime_td" for p in body["props"])


def test_play_of_the_week_responds(client):
    # 404 is the documented answer when too few plays are Optimal.
    assert client.get("/api/props/play-of-the-week").status_code in (200, 404)


def test_odds_credits_without_key(client):
    assert client.get("/api/odds/credits").json() == {"configured": False}


def test_cards_for_a_week_with_predictions(db):
    """Builds cards for the latest week that has predictions in the bundled database."""
    from backend.api.routes.props import _build_prop_cards

    season, week = db.execute(text("""
        SELECT g.season, g.week FROM predictions p JOIN games g ON g.id = p.game_id
        GROUP BY g.season, g.week ORDER BY g.season DESC, g.week DESC LIMIT 1
    """)).one()
    gids = [r[0] for r in db.execute(text("SELECT id FROM games WHERE season = :s AND week = :w"), {"s": season, "w": week})]
    cards = _build_prop_cards(db, gids, None)
    assert cards, f"no prop cards built for {season} week {week}"
    assert all(c.prop_type != "anytime_td" for c in cards)
    assert {c.play_rating for c in cards} <= {"optimal", "lean", "not_optimal"}


def test_props_filters_and_paging(client):
    full = client.get("/api/props/today", params={"sort_by": "kickoff"}).json()
    if not full["props"]:
        pytest.skip("no current-week props in the bundled database")
    page = client.get("/api/props/today", params={"sort_by": "kickoff", "limit": 5, "offset": 5}).json()
    assert page["count"] == full["count"] and page["offset"] == 5
    assert [p["player"]["id"] for p in page["props"]] == [p["player"]["id"] for p in full["props"][5:10]]

    gid = full["props"][0]["game"]["id"]
    one_game = client.get("/api/props/today", params={"game_id": gid}).json()
    assert one_game["props"] and all(p["game"]["id"] == gid for p in one_game["props"])

    opt = client.get("/api/props/today", params={"rating": "optimal"}).json()
    assert all(p["play_rating"] == "optimal" for p in opt["props"])

    name = full["props"][0]["player"]["full_name"]
    found = client.get("/api/props/today", params={"q": name.lower()}).json()
    assert any(p["player"]["full_name"] == name for p in found["props"])

    g = full["props"][0]["game"]
    assert "home_team_id" in g and "away_team_id" in g


def test_schedule_matches_props(client):
    sched = client.get("/api/props/schedule").json()
    props = client.get("/api/props/today").json()
    assert sched["prop_count"] == props["count"]
    assert sched["optimal_count"] == sum(1 for p in props["props"] if p["play_rating"] == "optimal")
    for g in sched["games"]:
        assert isinstance(g["started"], bool)
        assert g["prop_count"] > 0
