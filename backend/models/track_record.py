"""
PROPCAST – Pick track record: how often the model's picks actually hit.

The metrics page already reports MAE / RMSE (how far projections land from
the result), but that doesn't answer the question a user has: "when the
model says Over 54.5, how often is it right?" This module answers it.

  record_picks()   freeze the pick each card shows (side, line, rating) while
                   its game is still upcoming; rows stop changing at kickoff
  backfill_picks() games that finished before tracking existed: rebuild the
                   card from the last prediction (and line) made before
                   kickoff, so nothing is graded with hindsight
  grade_picks()    once a game is final, compare each pick with the box score
  summarize()      hit / miss / push counts by market, rating, side, week,
                   model confidence and line source, plus recent results

A push (result exactly on the line) and a void (player didn't play) don't
count toward the hit rate, same as a sportsbook.
"""
from __future__ import annotations

import logging
import threading
import time
from collections import defaultdict
from datetime import datetime, timezone
from typing import Any, Dict, Iterable, List, Optional, Tuple
from zoneinfo import ZoneInfo

from sqlalchemy import func
from sqlalchemy.orm import Session, joinedload

from backend.db.models import Game, MarketLine, PickResult, Player, PlayerGameStat, Prediction

logger = logging.getLogger(__name__)

_EASTERN = ZoneInfo("America/New_York")

# Win rate needed to break even at standard -110 juice.
BREAKEVEN_RATE = 110 / 210

# prop_type -> PlayerGameStat column (None: computed specially)
ACTUAL_COLUMN = {
    "passing_yards": "passing_yards",
    "passing_tds": "passing_tds",
    "rushing_yards": "rushing_yards",
    "rushing_attempts": "carries",
    "receiving_yards": "receiving_yards",
    "receptions": "receptions",
    "anytime_td": None,
}

# Model confidence (its probability for the side it picked) buckets.
CONFIDENCE_BUCKETS = [(0.0, 0.55, "50–55%"), (0.55, 0.60, "55–60%"), (0.60, 0.65, "60–65%"), (0.65, 1.01, "65%+")]


def kickoff_utc(game: Game) -> Optional[datetime]:
    """Kickoff times are naive US-Eastern; prediction/line timestamps are naive UTC."""
    if game is None or game.kickoff_time is None:
        return None
    return game.kickoff_time.replace(tzinfo=_EASTERN).astimezone(timezone.utc).replace(tzinfo=None)


def _side_odds(card) -> Optional[int]:
    if card.play_side == "under":
        return card.under_odds
    return card.over_odds


def _side_probability(card) -> Optional[float]:
    if card.over_probability is None:
        return None
    return card.under_probability if card.play_side == "under" else card.over_probability


def _row_values(card, source: str, now: datetime) -> Optional[Dict[str, Any]]:
    if not card.play_side or card.market_line is None or card.game is None or card.player is None:
        return None
    return dict(
        player_id=card.player.id,
        game_id=card.game.id,
        prop_type=card.prop_type,
        season=card.game.season,
        week=card.game.week,
        player_name=card.player.full_name,
        position=card.player.position,
        side=card.play_side,
        line=float(card.market_line),
        projection=card.projection,
        side_probability=_side_probability(card),
        odds=_side_odds(card),
        book=card.book,
        # Cards fall back to a model-made "Consensus" line when no sportsbook
        # has posted one; those are tracked but reported separately.
        real_line=bool(card.book) and card.book != "Consensus",
        rating=card.play_rating,
        play_score=card.play_score,
        source=source,
        locked_at=now,
    )


# ---------------------------------------------------------------------------
# Recording
# ---------------------------------------------------------------------------

def record_picks(db: Session, cards: Iterable[Any]) -> int:
    """
    Upsert the pick shown on each card whose game hasn't kicked off. Called
    whenever the dashboard's cards are rebuilt, so the stored pick is the
    last one users saw before the game started. Returns rows written.
    """
    from backend.api.routes.props import _game_started

    now = datetime.utcnow()
    values = []
    for c in cards:
        if _game_started(c.game):
            continue
        v = _row_values(c, "live", now)
        if v:
            values.append(v)
    if not values:
        return 0

    game_ids = {v["game_id"] for v in values}
    existing = {
        (r.player_id, r.game_id, r.prop_type): r
        for r in db.query(PickResult).filter(PickResult.game_id.in_(game_ids)).all()
    }
    written = 0
    for v in values:
        row = existing.get((v["player_id"], v["game_id"], v["prop_type"]))
        if row is None:
            db.add(PickResult(**v))
            written += 1
        elif row.result is None:
            changed = False
            for k, val in v.items():
                if getattr(row, k) != val and k != "locked_at":
                    setattr(row, k, val)
                    changed = True
            if changed:
                row.locked_at = now
                written += 1
    db.commit()
    return written


def backfill_picks(db: Session, season: Optional[int] = None) -> int:
    """
    Rebuild and store picks for final games that have none, using only the
    predictions and sportsbook lines that existed before each kickoff.
    Predictions generated after a game started (e.g. a backfilled week) are
    never used: grading those would flatter the model.
    """
    from backend.api.routes.props import _build_prop_cards

    q = db.query(Game).filter(Game.status == "final", Game.kickoff_time.isnot(None))
    if season is not None:
        q = q.filter(Game.season == season)
    has_picks = db.query(PickResult.game_id).distinct().subquery()
    games = q.filter(Game.id.notin_(db.query(has_picks.c.game_id))).all()
    if not games:
        return 0

    by_id = {g.id: g for g in games}
    kick = {g.id: kickoff_utc(g) for g in games}

    preds = (
        db.query(Prediction)
        .options(joinedload(Prediction.player).joinedload(Player.team), joinedload(Prediction.game))
        .filter(Prediction.game_id.in_(list(by_id)))
        .all()
    )
    latest: Dict[Tuple[int, int, str], Prediction] = {}
    for p in preds:
        k = kick[p.game_id]
        if p.prediction_created_at is None or k is None or p.prediction_created_at >= k:
            continue
        # Same as the dashboard: only players on one of the two teams.
        g = by_id[p.game_id]
        if p.player is None or p.player.team_id not in (g.home_team_id, g.away_team_id):
            continue
        key = (p.player_id, p.game_id, p.prop_type)
        cur = latest.get(key)
        if cur is None or p.prediction_created_at > cur.prediction_created_at:
            latest[key] = p
    if not latest:
        return 0

    lines = [
        ml for ml in db.query(MarketLine).filter(MarketLine.game_id.in_(list(by_id))).all()
        if ml.fetched_at is not None and kick[ml.game_id] is not None and ml.fetched_at < kick[ml.game_id]
    ]
    game_ids = sorted({p.game_id for p in latest.values()})
    cards = _build_prop_cards(db, game_ids, predictions=list(latest.values()), market_lines=lines)

    now = datetime.utcnow()
    written = 0
    for c in cards:
        v = _row_values(c, "backfill", now)
        if v:
            v["locked_at"] = latest[(v["player_id"], v["game_id"], v["prop_type"])].prediction_created_at
            db.add(PickResult(**v))
            written += 1
    db.commit()
    logger.info("Backfilled %d picks across %d final games.", written, len(game_ids))
    return written


# ---------------------------------------------------------------------------
# Grading
# ---------------------------------------------------------------------------

def actual_value(prop_type: str, stat: PlayerGameStat) -> Optional[float]:
    if prop_type == "anytime_td":
        return 1.0 if ((stat.rushing_tds or 0) + (stat.receiving_tds or 0)) > 0 else 0.0
    col = ACTUAL_COLUMN.get(prop_type)
    if col is None:
        return None
    return float(getattr(stat, col) or 0)


def grade(side: str, line: float, actual: float) -> str:
    if side == "yes":
        return "hit" if actual >= 1 else "miss"
    if actual == line:
        return "push"
    went_over = actual > line
    return "hit" if went_over == (side == "over") else "miss"


def grade_picks(db: Session) -> Dict[str, int]:
    """Grade every ungraded pick whose game is final and has a box score."""
    rows = (
        db.query(PickResult)
        .join(Game, Game.id == PickResult.game_id)
        .filter(PickResult.result.is_(None), Game.status == "final")
        .all()
    )
    if not rows:
        return {"graded": 0}

    game_ids = list({r.game_id for r in rows})
    stats = db.query(PlayerGameStat).filter(PlayerGameStat.game_id.in_(game_ids)).all()
    stat_map = {(s.player_id, s.game_id): s for s in stats}
    games_with_stats = {s.game_id for s in stats}

    now = datetime.utcnow()
    counts: Dict[str, int] = defaultdict(int)
    for r in rows:
        if r.game_id not in games_with_stats:
            continue  # box score not ingested yet; try again next run
        stat = stat_map.get((r.player_id, r.game_id))
        if stat is None:
            r.result = "void"  # didn't play: no action, like a sportsbook
        else:
            r.actual = actual_value(r.prop_type, stat)
            if r.actual is None:
                continue
            r.result = grade(r.side, r.line, r.actual)
        r.graded_at = now
        counts[r.result] += 1
    db.commit()
    counts["graded"] = sum(v for k, v in counts.items() if k != "graded")
    return dict(counts)


_refresh_lock = threading.Lock()
_last_refresh = {"at": float("-inf")}
REFRESH_SECONDS = 600


def refresh_track_record(db: Session, force: bool = False) -> Dict[str, Any]:
    """Backfill the current season and grade anything newly final (throttled)."""
    with _refresh_lock:
        if not force and time.monotonic() - _last_refresh["at"] < REFRESH_SECONDS:
            return {"status": "skipped"}
        _last_refresh["at"] = time.monotonic()
    season = db.query(func.max(Game.season)).filter(Game.status == "final").scalar()
    out: Dict[str, Any] = {"season": season}
    try:
        out["backfilled"] = backfill_picks(db, season) if season else 0
    except Exception as exc:  # never let backfill block grading
        db.rollback()
        logger.error("Pick backfill failed: %s", exc)
        out["backfill_error"] = str(exc)
    out.update(grade_picks(db))
    return out


# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------

def _tally(rows: List[PickResult]) -> Dict[str, Any]:
    hits = sum(1 for r in rows if r.result == "hit")
    misses = sum(1 for r in rows if r.result == "miss")
    pushes = sum(1 for r in rows if r.result == "push")
    decided = hits + misses
    return {
        "hits": hits,
        "misses": misses,
        "pushes": pushes,
        "picks": decided + pushes,
        "hit_rate": round(hits / decided, 4) if decided else None,
    }


def _group(rows: List[PickResult], key_fn, order: Optional[List[Any]] = None) -> List[Dict[str, Any]]:
    groups: Dict[Any, List[PickResult]] = defaultdict(list)
    for r in rows:
        k = key_fn(r)
        if k is not None:
            groups[k].append(r)
    keys = [k for k in (order or []) if k in groups] + sorted(
        (k for k in groups if not order or k not in order), key=lambda k: (str(type(k)), k)
    )
    return [{"key": k, **_tally(groups[k])} for k in keys]


def _confidence_bucket(r: PickResult) -> Optional[str]:
    p = r.side_probability
    if p is None:
        return None
    for lo, hi, label in CONFIDENCE_BUCKETS:
        if lo <= p < hi:
            return label
    return None


def summarize(
    db: Session,
    season: Optional[int] = None,
    prop_type: Optional[str] = None,
    real_lines_only: bool = False,
    recent: int = 40,
) -> Dict[str, Any]:
    if season is None:
        season = db.query(func.max(PickResult.season)).filter(PickResult.result.isnot(None)).scalar()
    q = db.query(PickResult).filter(PickResult.result.in_(("hit", "miss", "push")))
    if season is not None:
        q = q.filter(PickResult.season == season)
    if prop_type:
        q = q.filter(PickResult.prop_type == prop_type)
    if real_lines_only:
        q = q.filter(PickResult.real_line.is_(True))
    rows = q.all()

    seasons = [s for (s,) in db.query(PickResult.season).filter(PickResult.result.isnot(None)).distinct().order_by(PickResult.season.desc())]
    pending = db.query(func.count(PickResult.id)).filter(
        PickResult.result.is_(None), PickResult.season == season
    ).scalar() if season is not None else 0

    newest = sorted(rows, key=lambda r: (r.week, r.graded_at or datetime.min, r.id), reverse=True)[:recent]
    return {
        "season": season,
        "seasons": seasons,
        "breakeven_rate": round(BREAKEVEN_RATE, 4),
        "overall": _tally(rows),
        "pending": pending or 0,
        "by_market": _group(rows, lambda r: r.prop_type),
        "by_rating": _group(rows, lambda r: r.rating, ["optimal", "lean", "not_optimal"]),
        "by_side": _group(rows, lambda r: r.side, ["over", "under", "yes"]),
        "by_confidence": _group(rows, _confidence_bucket, [b[2] for b in CONFIDENCE_BUCKETS]),
        "by_line_source": _group(rows, lambda r: "sportsbook" if r.real_line else "model", ["sportsbook", "model"]),
        "by_week": _group(rows, lambda r: r.week),
        "recent": [
            {
                "player_name": r.player_name,
                "position": r.position,
                "prop_type": r.prop_type,
                "week": r.week,
                "side": r.side,
                "line": r.line,
                "projection": r.projection,
                "actual": r.actual,
                "rating": r.rating,
                "real_line": r.real_line,
                "result": r.result,
            }
            for r in newest
        ],
    }
