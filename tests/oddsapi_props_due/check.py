"""Fix 2 (2026-12-09) acceptance: the morning pull fires only on its own slate's ET date, and a day-early morning row in the
ledger does not lock the slate. Injected clock + saved listings + a temp ledger: no Odds API call, no credits, no pull written.

  python tests/oddsapi_props_due/check.py

Listings carry only what due() reads (commence_time). Tip times are the real ones for 2026-12-10 / 12-11 as listed on 2026-12-09."""
import csv, datetime as dt, sys, tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import oddsapi_props as op  # noqa: E402

for name in ("requests",):      # belt and braces: any network use in this file is a failure
    setattr(sys.modules[name], "get", lambda *a, **k: (_ for _ in ()).throw(AssertionError("network call in a simulated test")))


def T(s):
    return dt.datetime.fromisoformat(s.replace("Z", "+00:00"))


def listing(*tips):
    return [{"id": f"e{i}", "commence_time": t, "home_team": f"H{i}", "away_team": f"A{i}"} for i, t in enumerate(tips)]


def ledger(rows):
    p = Path(tempfile.mkdtemp()) / "ledger.csv"
    with open(p, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=op.LEDGER_FIELDS); w.writeheader()
        for r in rows:
            w.writerow({**{c: "" for c in op.LEDGER_FIELDS}, **r})
    op.LEDGER = p


DEC10 = ["2026-12-11T00:10:00Z", "2026-12-11T00:10:00Z", "2026-12-11T00:40:00Z", "2026-12-11T01:10:00Z", "2026-12-11T01:10:00Z", "2026-12-11T02:10:00Z", "2026-12-11T03:10:00Z"]
DEC11 = ["2026-12-12T00:10:00Z", "2026-12-12T00:40:00Z", "2026-12-12T03:10:00Z"]
EARLY = {"pulled_at": "2026-12-09T18:53:52Z", "label": "morning", "slate_date": "2026-12-10", "games_requested": 7, "credits": 23, "status": "ok"}
fails = []


def check(name, got, want_label, must_say=None):
    label, why = got
    ok = label == want_label and (must_say is None or must_say in why)
    print(("PASS" if ok else "FAIL"), name, "->", label, "|", why)
    if not ok:
        fails.append(name)


# Sim 1: no-game day (Dec 9), earliest future game Dec 10, inside the 15-19Z window, nothing in the ledger -> nothing due
ledger([])
check("sim1 no-game day 2026-12-09T18:53Z", op.due(listing(*DEC10, *DEC11), T("2026-12-09T18:53:00Z"), "push"), None, "only on its own slate's date")
# Sim 2: Dec 10 morning; the day-early Dec 9 row is in the ledger and must not block
ledger([EARLY])
check("sim2 2026-12-10T15:10Z, early row on file", op.due(listing(*DEC10, *DEC11), T("2026-12-10T15:10:00Z"), "push"), "morning")
check("sim2b same, schedule trigger", op.due(listing(*DEC10, *DEC11), T("2026-12-10T16:40:00Z"), "schedule"), "morning")
# ... and once the real morning pull is in the ledger, the lock holds (one morning pull per slate)
ledger([EARLY, {**EARLY, "pulled_at": "2026-12-10T15:10:30Z", "games_requested": 13, "credits": 60}])
check("sim2c real morning row on file", op.due(listing(*DEC10, *DEC11), T("2026-12-10T15:40:00Z"), "push"), None, "morning done")
# Sim 3: 23:30Z on a game day after its early games tipped, earliest future game tomorrow -> nothing due for tomorrow
ledger([])
AFTERNOON = ["2026-12-13T18:10:00Z", "2026-12-13T20:40:00Z", "2026-12-13T23:10:00Z"]      # all tipped by 23:30Z
NEXT = ["2026-12-15T00:10:00Z", "2026-12-15T00:40:00Z"]                                   # tomorrow (ET 2026-12-14)
check("sim3 2026-12-13T23:30Z, today's games tipped", op.due(listing(*AFTERNOON, *NEXT), T("2026-12-13T23:30:00Z"), "push"), None)
# Sim 3b: the same shape INSIDE the morning window (a noon-ET slate fully tipped by 18:30Z): the old `<=` test pulled tomorrow here
NOON = ["2026-12-13T17:10:00Z", "2026-12-13T17:40:00Z"]
check("sim3b 2026-12-13T18:30Z, today's games tipped", op.due(listing(*NOON, *NEXT), T("2026-12-13T18:30:00Z"), "push"), None, "only on its own slate's date")
# Unchanged behaviour: an ordinary game-day morning still pulls; pretip still pulls inside 90 minutes
check("normal morning 2026-12-11T15:05Z", op.due(listing(*DEC11), T("2026-12-11T15:05:00Z"), "schedule"), "morning")
check("pretip 2026-12-11T23:00Z", op.due(listing(*DEC11), T("2026-12-11T23:00:00Z"), "push"), "pretip")
# Readers: a day-early record is never "the morning pull"
recs = [{"label": "morning", "slate_date": "2026-12-10", "captured_at": "2026-12-09T18:53:52Z"}, {"label": "morning", "slate_date": "2026-12-10", "captured_at": "2026-12-10T15:10:30Z"},
        {"label": "pretip", "slate_date": "2026-12-10", "captured_at": "2026-12-10T22:50:00Z"}]
m = op.morning_record(recs, "2026-12-10"); ok = m is not None and m["captured_at"] == "2026-12-10T15:10:30Z" and op.morning_record(recs[:1], "2026-12-10") is None
print("PASS" if ok else "FAIL", "reader: morning_record skips the day-early record"); fails += [] if ok else ["reader"]
sys.exit(f"{len(fails)} FAILED: {fails}" if fails else 0)
