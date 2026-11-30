"""
GCSE topic progress and revision recommendations. Pure functions: no database, no network.

Progress is derived from data Ciquis already stores. A quiz generated for a GCSE topic is titled with that topic, and its
submitted score (a percentage) is kept on the existing quiz attempt, so the topic's progress is the history of those scores.
No new tables.
"""
from __future__ import annotations

from typing import Iterable

TIERS = ("foundation", "higher")
SECURE_AT = 80          # latest score at or above this: secure
IMPROVING_AT = 50       # at or above this (and below SECURE_AT): improving; below: needs work
MAX_RECOMMENDATIONS = 5


def topic_status(latest_score: float | None) -> str:
    """not_started (never submitted a quiz), needs_work (<50), improving (50 to 79), secure (80 or more), from the latest score."""
    if latest_score is None:
        return "not_started"
    if latest_score >= SECURE_AT:
        return "secure"
    return "improving" if latest_score >= IMPROVING_AT else "needs_work"


def in_tier(topic: dict, tier: str | None) -> bool:
    """Higher-only topics are hidden from Foundation students. No tier chosen yet means everything is shown."""
    return not (topic.get("tiers") == "higher" and tier == "foundation")


def norm(title: str | None) -> str:
    return " ".join((title or "").lower().split())


def build_subject(module_id: str, title: str, meta: dict, attempts: Iterable[dict], tier: str | None) -> dict:
    """
    `meta` is module_metadata["gcse"] (topics and areas); `attempts` are this student's submitted quizzes for the module, newest first,
    each {"title", "score", "at"}.
    """
    by_title: dict[str, list[dict]] = {}
    for a in attempts:
        if a.get("score") is not None:
            by_title.setdefault(norm(a.get("title")), []).append(a)

    areas, started, secure, total = [], 0, 0, 0
    area_titles = {a["id"]: a["title"] for a in meta.get("areas", [])}
    grouped: dict[str, list[dict]] = {}
    for t in sorted(meta.get("topics", []), key=lambda t: t.get("order", 0)):
        rows = by_title.get(norm(t["title"]), [])
        latest = rows[0]["score"] if rows else None
        visible = in_tier(t, tier)
        status = topic_status(latest)
        entry = {
            "id": t["id"], "title": t["title"], "tiers": t.get("tiers", "both"), "in_tier": visible, "status": status,
            "attempts": len(rows), "latest_score": latest, "best_score": max((r["score"] for r in rows), default=None),
            "last_attempt_at": rows[0].get("at") if rows else None,
        }
        grouped.setdefault(t.get("area", ""), []).append(entry)
        if visible:
            total += 1
            started += status != "not_started"
            secure += status == "secure"
    for area_id, topics in grouped.items():
        areas.append({"id": area_id, "title": area_titles.get(area_id, area_id), "topics": topics})
    return {
        "module_id": module_id, "title": title, "subject": meta.get("subject"), "spec_code": meta.get("spec_code"),
        "topics_total": total, "topics_started": started, "topics_secure": secure, "areas": areas,
    }


def recommend(subjects: list[dict], limit: int = MAX_RECOMMENDATIONS) -> list[dict]:
    """
    What to revise next, across the student's subjects. Needs-work topics first (lowest score first), then topics never tried
    (curriculum order), then topics that are improving (lowest first). Secure topics are not recommended. Hidden (other-tier) topics are skipped.
    """
    needs, fresh, improving = [], [], []
    order = 0
    for s in subjects:
        for area in s["areas"]:
            for t in area["topics"]:
                order += 1
                if not t["in_tier"]:
                    continue
                item = {"module_id": s["module_id"], "subject": s["title"], "topic_id": t["id"], "topic": t["title"], "status": t["status"], "_o": order}
                if t["status"] == "needs_work":
                    item.update(reason=f"Your last quiz on this was {round(t['latest_score'])}%. Go over the notes, then try again.", _k=t["latest_score"])
                    needs.append(item)
                elif t["status"] == "not_started":
                    item.update(reason="You haven't tried this topic yet.", _k=0)
                    fresh.append(item)
                elif t["status"] == "improving":
                    item.update(reason=f"You scored {round(t['latest_score'])}%. One more go could make it secure.", _k=t["latest_score"])
                    improving.append(item)
    needs.sort(key=lambda i: (i["_k"], i["_o"]))
    fresh.sort(key=lambda i: i["_o"])
    improving.sort(key=lambda i: (i["_k"], i["_o"]))
    out = (needs + fresh + improving)[:limit]
    for i in out:
        i.pop("_k", None); i.pop("_o", None)
    return out
