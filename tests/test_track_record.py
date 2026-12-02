"""Pick track record: grading rules, no-hindsight backfill, and the endpoint."""
from datetime import datetime, timedelta

import pytest

from backend.models.track_record import _tally, grade, kickoff_utc


@pytest.fixture(autouse=True, scope="module")
def _tables():
    # CI doesn't run the app's startup, which is what creates new tables.
    from backend.db.database import init_db
    init_db()


def test_grade_rules():
    assert grade("over", 54.5, 60) == "hit"
    assert grade("over", 54.5, 40) == "miss"
    assert grade("under", 54.5, 40) == "hit"
    assert grade("under", 54.5, 60) == "miss"
    assert grade("over", 5.0, 5.0) == "push"
    assert grade("yes", 0.5, 1) == "hit"
    assert grade("yes", 0.5, 0) == "miss"


def test_tally_excludes_pushes_from_hit_rate():
    class R:
        def __init__(self, result):
            self.result = result
    t = _tally([R("hit"), R("hit"), R("miss"), R("push")])
    assert (t["hits"], t["misses"], t["pushes"], t["picks"]) == (2, 1, 1, 4)
    assert abs(t["hit_rate"] - 2 / 3) < 1e-4


def test_kickoff_is_converted_from_eastern_to_utc():
    class G:
        kickoff_time = datetime(2026, 9, 13, 13, 0)  # 1 PM EDT
    assert kickoff_utc(G()) == datetime(2026, 9, 13, 17, 0)


def test_backfill_never_uses_predictions_made_after_kickoff(db):
    """Every backfilled pick must come from a prediction made before its game started."""
    from backend.db.models import Game, PickResult, Prediction
    from backend.models.track_record import backfill_picks

    backfill_picks(db)
    for pick in db.query(PickResult).filter(PickResult.source == "backfill").all():
        game = db.get(Game, pick.game_id)
        assert pick.locked_at < kickoff_utc(game)

    # Backdate one final game's predictions and it gets picked up and graded.
    game = (
        db.query(Game).join(Prediction, Prediction.game_id == Game.id)
        .filter(Game.status == "final", Game.kickoff_time.isnot(None))
        .outerjoin(PickResult, PickResult.game_id == Game.id)
        .filter(PickResult.id.is_(None)).first()
    )
    if game is None:
        return
    before = kickoff_utc(game) - timedelta(days=2)
    db.query(Prediction).filter(Prediction.game_id == game.id).update({"prediction_created_at": before})
    db.flush()
    assert backfill_picks(db) > 0
    assert db.query(PickResult).filter(PickResult.game_id == game.id).count() > 0


def test_track_record_endpoint(client):
    r = client.get("/api/model/track-record")
    assert r.status_code == 200
    d = r.json()
    for key in ("overall", "by_market", "by_rating", "by_side", "by_confidence", "by_week", "recent", "breakeven_rate"):
        assert key in d
    assert client.get("/api/model/track-record?real_lines_only=true&prop_type=receptions").status_code == 200
