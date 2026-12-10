"""Nightly Double-Double Pair Board (spec v1, final 2026-12-10) and its calibration backtest.

  python dd_board.py board    [--date YYYY-MM-DD] [--pull PATH] [--data-repo DIR] [--no-write]
  python dd_board.py backtest [--out PATH]

A pair = a player's PrizePicks demon 0.5 Double-Double leg + the same player's REB or AST demon line, the offered line with the
smallest ceil(line) that is >= 9. Rate at the exact line: stat >= ceil(line) AND a double-double (10+ in 2+ of
pts/reb/ast/stl/blk), over games with minutes > 0.

Inputs (repo files only): data/player_games.csv, data/player_games_history.csv, data/positions.csv, docs/data/projections.json (slate, injury status),
<data-repo>/pp_raw/prizepicks-nba-YYYYMMDD-HHMM.json (HHMM Pacific), <data-repo>/dd/dd-payout-log.csv (PRIVATE: stake, placed
and result are never copied into anything this script publishes).
Outputs: docs/data/dd_board.json (public) and <data-repo>/dd/dd_board_YYYY-MM-DD.md (private copy for the chat).
No spreads source exists in the repo (the feed was removed 2026-11-12), so the blowout flag is reported as unavailable.
"""
import argparse
import csv
import datetime as dt
import glob
import itertools
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import DATA_DIR, SITE_DATA, norm_name  # noqa: E402
from teams import team_abbr  # noqa: E402

SHRINK_K = 30            # games of career rate blended into the season rate. 30 = lowest 2025-26 log loss in the history-lens rerun (CEO ruling 2026-12-10, Round 2 item A; v1 shipped 15)
PESS_K = 15              # the pessimistic rate keeps the spec's prior weight of 15 (CEO ruling 2026-12-10, Round 3 item B); changing it needs its own written spec
EXCLUDE_DD_RATE = 0.60   # season double-double rate at or above this: excluded entirely
ONE_LEG = 0.80           # career P(DD | stat hit) at or above this: ONE-LEG
BAND = (0.25, 0.45)      # IN BAND
SLIP_FLOOR = 0.25        # a suggested slip never holds a pair under this blended rate
SLIP_POOL = 6            # 3-pair round robin: top 6 qualifying pairs, at most C(6,3) = 20 slips
MARGIN = 1.25            # placement-bar margin, LOCKED by the CEO 2026-12-10 (revisit at 30 logged slips)
# Calibration labels (reviewer edits 2026-12-10, Round 2 item B): only rates under 15% keep "calibrated"; 15-25% and 25%+ each carry a failed flag.
CAL_OK = "calibrated"
CAL_FAILED_MID = "FAILED CALIBRATION 2026-12-10 - this season's rates in this range have hit about 4 points lower"
CAL_FAILED = "FAILED CALIBRATION 2026-12-10 - rates in this range have hit about 5 points lower"
CAL_MID, CAL_SPLIT = 0.15, 0.25
CENTER_OVERRIDES = DATA_DIR / "dd_center_overrides.csv"   # starting centers positions.csv lists at another position; read by this script only
STATS = {"Rebounds": "reb", "Assists": "ast"}
DEFAULT_DATA_REPO = Path(os.environ.get("ARC_LAB_DATA_DIR") or Path.home() / "arc-lab-data")
OUT_JSON = SITE_DATA / "dd_board.json"
CALIBRATION_FILE = DATA_DIR / "dd_calibration_history.json"   # written by `backtest --out`; the board attaches each rate range's verdict from it


# ---------------- game log ----------------
def load_log(history=False):
    """history=True prepends data/player_games_history.csv (2023-24, 2024-25) so the career lens reaches back before 2025-26."""
    df = pd.read_csv(DATA_DIR / "player_games.csv", dtype={"player_id": str, "event_id": str})
    if history:
        df = pd.concat([pd.read_csv(DATA_DIR / "player_games_history.csv", dtype={"player_id": str, "event_id": str}), df], ignore_index=True)
    df["date"] = pd.to_datetime(df["date"])
    df = df[df["min"] > 0].copy()
    df["dd"] = ((df[["pts", "reb", "ast", "stl", "blk"]] >= 10).sum(axis=1) >= 2).astype(int)
    pos = pd.read_csv(DATA_DIR / "positions.csv", dtype={"player_id": str}).set_index("player_id")["pos"]   # the log's own pos column is corrupt
    df["pos"] = df["player_id"].map(pos)
    return df.sort_values(["player_id", "date"]).reset_index(drop=True)


def cal_label(rate):
    return CAL_FAILED if rate >= CAL_SPLIT else (CAL_FAILED_MID if rate >= CAL_MID else CAL_OK)


def center_overrides():
    if not CENTER_OVERRIDES.exists():
        return set()
    return {r["player_id"] for r in csv.DictReader(open(CENTER_OVERRIDES, encoding="utf-8", newline=""))}


def wilson_lower(k, n, z=1.96):
    if n <= 0:
        return 0.0
    p = k / n
    return max(0.0, (p + z * z / (2 * n) - z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))) / (1 + z * z / n))


def pair_rates(g, stat, need, season, k=None):
    """g: one player's games (minutes > 0), any order. Returns the three rates with their n's, or None with no games."""
    if len(g) == 0:
        return None
    k = SHRINK_K if k is None else k
    hit = (g[stat] >= need)
    joint = hit & (g.dd == 1)
    s = g.season == season
    sn, sj, cn, cj = int(s.sum()), int((joint & s).sum()), len(g), int(joint.sum())
    career = cj / cn
    return {"season_n": sn, "season_joints": sj, "season_rate": sj / sn if sn else None, "career_n": cn, "career_joints": cj, "career_rate": career,
            "blended": (sj + k * career) / (sn + k), "conditional": (cj / int(hit.sum())) if hit.sum() else None,
            "pess_rate": wilson_lower(sj + PESS_K * career, sn + PESS_K), "season_dd_rate": float(g.dd[s].mean()) if sn else None}


# ---------------- generosity (shrunk this-season position x stat ranks, the v2 method) ----------------
def generosity(df, season, k_min=None):
    from build_model import K_MIN_DVP
    k_min = K_MIN_DVP if k_min is None else k_min
    d = df[(df.season == season) & df.pos.notna()]
    out = {}
    for stat in ("reb", "ast"):
        lg = d.groupby("pos")[[stat, "min"]].sum()
        agg = d.groupby(["opp", "pos"])[[stat, "min"]].sum()
        f = {(t, p): ((r[stat] + k_min * lg.loc[p, stat] / lg.loc[p, "min"]) / (r["min"] + k_min)) / (lg.loc[p, stat] / lg.loc[p, "min"]) for (t, p), r in agg.iterrows()}
        for p in lg.index:
            order = sorted((t for (t, pp) in f if pp == p), key=lambda t: -f[(t, p)])
            for i, t in enumerate(order, 1):
                out[(t, p, stat)] = {"rank": i, "of": len(order), "factor": round(float(f[(t, p)]), 3)}
    return out


# ---------------- PrizePicks pull ----------------
def find_pull(data_repo, date):
    """The latest pull on file whose name is dated `date` (Pacific), or the day before it after 9 PM (an early pull for the next slate)."""
    files = sorted(glob.glob(str(Path(data_repo) / "pp_raw" / f"prizepicks-nba-{date.replace('-', '')}-*.json")))
    return files[-1] if files else None


def slate_date(start_time):
    """PrizePicks start_time carries an ET offset; the slate date is the ET calendar date."""
    return dt.datetime.fromisoformat(start_time).astimezone(dt.timezone(dt.timedelta(hours=-5))).date().isoformat()


def read_pull(path, date):
    j = json.load(open(path, encoding="utf-8"))
    players = {r["id"]: r["attributes"] for r in j["included"] if r["type"] == "new_player"}
    legs = {}
    for row in j["data"]:
        a = row["attributes"]
        if a.get("odds_type") != "demon" or a.get("stat_type") not in ("Double-Double", *STATS):
            continue
        if (a.get("league_ppid") or "NBA") != "NBA" or slate_date(a["start_time"]) != date:
            continue
        pid = row["relationships"]["new_player"]["data"]["id"]
        p = players.get(pid)
        if not p or p.get("combo"):
            continue
        e = legs.setdefault(pid, {"name": p["name"], "team": team_abbr(p.get("team")) or p.get("team"), "dd": False, "reb": [], "ast": [], "start": a["start_time"]})
        if a["stat_type"] == "Double-Double":
            e["dd"] = e["dd"] or float(a["line_score"]) == 0.5
        else:
            e[STATS[a["stat_type"]]].append(float(a["line_score"]))
    return j.get("fetched_at"), legs


def pair_line(lines):
    """The offered line with the smallest ceil(line) that is >= 9."""
    ok = [x for x in lines if math.ceil(x) >= 9]
    return min(ok, key=lambda x: (math.ceil(x), x)) if ok else None


# ---------------- board ----------------
def payout_rows(data_repo, date):
    path = Path(data_repo) / "dd" / "dd-payout-log.csv"
    if not path.exists():
        return []
    return [r for r in csv.DictReader(open(path, encoding="utf-8", newline="")) if r["date"] == date]


def leg_key(player, stat, line):
    return (norm_name(player), stat.upper(), float(line))


def parse_legs(text):
    out = []
    for part in text.split(";"):
        name, rest = part.strip().split(" DD+")
        stat, line = rest.split()
        out.append(leg_key(name, stat, line))
    return frozenset(out)


def num(text):
    try:
        return float(text)
    except (TypeError, ValueError):
        return None


def build_board(date, pull_path, data_repo, df=None):
    df = load_log(history=True) if df is None else df   # career lens = 2023-24 onward, the lens K = 30 was chosen and calibrated on (Round 3 item A)
    df = df[df.date < pd.Timestamp(date)]
    season = int(df.season.max())
    proj = json.load(open(SITE_DATA / "projections.json", encoding="utf-8"))
    slate_ok = proj.get("date") == date
    status = {norm_name(p["name"]): p.get("status") for p in proj["players"]} if slate_ok else {}
    opp_of = {}
    for g in (proj["games"] if slate_ok else []):
        opp_of[g["home"]] = (g["away"], f"{g['away']}@{g['home']}")
        opp_of[g["away"]] = (g["home"], f"{g['away']}@{g['home']}")
    fetched_at, legs = read_pull(pull_path, date)
    gen = generosity(df, season)
    cur = df[df.season == season]
    by_name = {}
    for pid, g in df.groupby("player_id"):
        by_name.setdefault(norm_name(g.player.iloc[-1]), []).append((pid, g))
    team_now = cur.sort_values("date").groupby("player_id").team.last()

    def out_names(team):
        return {n for n, s in status.items() if s == "OUT"} & {norm_name(x) for x in cur[cur.player_id.isin(team_now[team_now == team].index)].player.unique()}

    centers = center_overrides()

    def usual_center(team):
        c = cur[(cur.player_id.isin(team_now[team_now == team].index)) & ((cur.pos == "C") | cur.player_id.isin(centers)) & (cur.starter == 1)]
        return c.groupby("player").size().idxmax() if len(c) else None

    pairs, dropped, ctx = [], [], {}
    for e in legs.values():
        if not e["dd"]:
            continue
        nm = norm_name(e["name"])
        cands = by_name.get(nm) or []
        cands = [c for c in cands if c[1].team.iloc[-1] == e["team"]] or cands
        if not cands:
            dropped.append({"player": e["name"], "why": "not in the game log"})
            continue
        pid, g = max(cands, key=lambda c: c[1].date.max())
        st = status.get(nm)
        if st == "OUT":
            dropped.append({"player": e["name"], "why": "Out"})
            continue
        gs = g[g.season == season].sort_values("date")
        ctx[nm] = {"g": g, "name": e["name"], "game": opp_of.get(e["team"], (None, None))[1]}
        for stat in ("reb", "ast"):
            line = pair_line(e[stat])
            if line is None:
                continue
            need = math.ceil(line)
            r = pair_rates(g, stat, need, season)
            if r["season_dd_rate"] is not None and r["season_dd_rate"] >= EXCLUDE_DD_RATE:
                dropped.append({"player": e["name"], "why": f"season double-double rate {r['season_dd_rate']:.3f} >= {EXCLUDE_DD_RATE:.2f}"})
                continue
            pos = g.pos.iloc[-1] if isinstance(g.pos.iloc[-1], str) else None
            opp, game = opp_of.get(e["team"], (None, None))
            last5, before = gs.tail(5), gs.iloc[:-5]
            season_min = float(gs["min"].mean()) if len(gs) else None
            l5_min = float(last5["min"].mean()) if len(last5) else None
            starter = bool(len(last5) and last5.starter.mean() >= 0.5)
            flags, tags, notes = [], [], []
            if not starter:
                flags.append("non-starter")
            if season_min and l5_min is not None and abs(l5_min - season_min) > 0.15 * season_min:
                flags.append(f"unstable ({'up' if l5_min > season_min else 'down'}: last 5 {l5_min:.1f} min vs season {season_min:.1f})")
            if st in ("QUESTIONABLE", "DOUBTFUL"):
                flags.append(st.capitalize())
            # who's out
            outs = out_names(e["team"])
            if outs:
                mates = cur[cur.player_id.isin(team_now[team_now == e["team"]].index)].groupby("player")[stat].mean().sort_values(ascending=False).head(3)
                bump = [m for m in mates.index if norm_name(m) in outs and norm_name(m) != nm]
                if bump:
                    tags.append("ROLE BUMP")
                    notes.append("out: " + ", ".join(bump) + f" (top 3 {stat.upper()} on team)")
            if stat == "reb" and opp:
                oc = usual_center(opp)
                if oc and status.get(norm_name(oc)) == "OUT":
                    notes.append("opp C out (+~5pp on 10+ REB — flag, not settled)")
            if (len(last5) == 5 and len(before) and last5.starter.mean() >= 0.8 and before.starter.mean() < 0.5) or (season_min is not None and l5_min is not None and l5_min >= season_min + 5):
                tags.append("NEW ROLE")
            if r["conditional"] is not None and r["conditional"] >= ONE_LEG:
                tags.append("ONE-LEG")
            if pos in ("PG", "SG", "SF") or stat == "ast":
                tags.append("PROFILE")
            l10 = g.sort_values("date").tail(10)[stat]
            if len(l10) and line <= float(l10.median()):
                tags.append("LINE ≤ TYPICAL")
            if BAND[0] <= r["blended"] <= BAND[1]:
                tags.append("IN BAND")
            if stat == "reb" and (pos == "C" or pid in centers) and starter:
                tags.append("CENTER REB")
            m = gen.get((opp, pos, stat)) if opp and pos else None
            pairs.append({"player": e["name"], "player_id": pid, "team": e["team"], "opp": opp, "game": game, "pos": pos, "stat": stat.upper(), "line": line, "needs": need,
                          "blended": round(r["blended"], 4), "season_rate": None if r["season_rate"] is None else round(r["season_rate"], 4), "season_n": r["season_n"],
                          "season_joints": r["season_joints"], "career_rate": round(r["career_rate"], 4), "career_n": r["career_n"], "career_joints": r["career_joints"],
                          "conditional": None if r["conditional"] is None else round(r["conditional"], 4), "pess_rate": round(r["pess_rate"], 4),
                          "calibration": cal_label(r["blended"]),
                          "tags": tags, "flags": flags, "whos_out": notes, "matchup": m, "_b": r["blended"], "_p": r["pess_rate"]})
    pairs.sort(key=lambda p: -p["_b"])
    for i in range(len(pairs) - 1):   # matchup is a tiebreaker only: adjacent pairs within 1 point, more generous opponent first
        a, b = pairs[i], pairs[i + 1]
        if a["_b"] - b["_b"] < 0.01 and a["matchup"] and b["matchup"] and b["matchup"]["rank"] < a["matchup"]["rank"]:
            pairs[i], pairs[i + 1] = b, a
    for i, p in enumerate(pairs, 1):
        p["rank"] = i

    # ---- suggested slips ----
    half = math.ceil(len(pairs) / 2)
    qual = [p for p in pairs if p["rank"] <= half and p["_b"] >= SLIP_FLOOR]
    logged = {}
    for row in payout_rows(data_repo, date):
        try:
            logged[parse_legs(row["slip_legs"])] = row
        except ValueError:
            continue

    def slip(combo):
        comb = math.prod(p["_b"] for p in combo)
        pess = math.prod(p["_p"] for p in combo)
        row = logged.get(frozenset(leg_key(p["player"], p["stat"], p["line"]) for p in combo))
        row = row if row and len(row["slip_legs"].split(";")) == len(combo) else None
        return {"pairs": [f"{p['player']} DD+{p['stat']} {p['line']:g}" for p in combo], "ranks": [p["rank"] for p in combo],
                "combined_rate": round(comb, 6), "fair": round(1 / comb, 1), "pess_fair": round(1 / pess, 1) if pess else None,
                "tags": sorted({t for p in combo for t in p["tags"] if t == "CENTER REB"}),
                "calibration": cal_label(max(p["_b"] for p in combo)),
                "pp_payout": num(row["pp_payout"]) if row else None,
                "kalshi_combo": (num(row["kalshi_combo"]) if num(row["kalshi_combo"]) is not None else (row["kalshi_combo"] or None)) if row else None,
                "kalshi_legs": (row["kalshi_legs"] or None) if row else None}

    def combos(pool, n):
        out = [slip(c) for c in itertools.combinations(pool, n) if None not in {p["game"] for p in c} and len({p["game"] for p in c}) == n]
        return sorted(out, key=lambda s: -s["combined_rate"])

    def off_board(key):
        """A logged leg at a line other than the pair's line: same arithmetic at the exact line logged."""
        nm, stat, line = key
        c = ctx.get(nm)
        if c is None:
            return None
        r = pair_rates(c["g"], stat.lower(), math.ceil(line), season)
        return {"player": c["name"], "stat": stat, "line": line, "game": c["game"], "rank": None, "tags": [], "_b": r["blended"], "_p": r["pess_rate"], "off_board": True}

    two = combos(qual, 2)[:5]
    three = combos(qual[:SLIP_POOL], 3)
    listed = {frozenset(s["pairs"]) for s in three}
    by_key = {leg_key(p["player"], p["stat"], p["line"]): p for p in pairs}
    priced = []
    for legs_key, row in logged.items():
        combo = [by_key.get(k) or off_board(k) for k in legs_key]
        if any(c is None for c in combo):
            priced.append({"pairs": [x.strip() for x in row["slip_legs"].split(";")], "note": "a leg is not a pair on this board", "pp_payout": num(row["pp_payout"]),
                           "kalshi_combo": num(row["kalshi_combo"]) if num(row["kalshi_combo"]) is not None else (row["kalshi_combo"] or None), "kalshi_legs": row["kalshi_legs"] or None})
            continue
        s = slip(sorted(combo, key=lambda p: p["rank"] or 10 ** 6))
        s["on_suggested_list"] = frozenset(s["pairs"]) in listed
        off = [f"{p['player']} {p['stat']} {p['line']:g}" for p in combo if p.get("off_board")]
        if off:
            s["note"] = "priced at a line other than the board's pair line: " + "; ".join(off)
        priced.append(s)
    cal = json.load(open(CALIBRATION_FILE, encoding="utf-8")) if CALIBRATION_FILE.exists() else None
    ranges = None
    if cal:
        ranges = [{"range": a["bucket"], "this_season": {k: a.get(k) for k in ("n", "predicted", "actual", "gap_pts", "verdict")},
                   "pooled": {k: b.get(k) for k in ("n", "predicted", "actual", "gap_pts", "verdict")}}
                  for a, b in zip(cal["all_pairs"][str(season)], cal["all_pairs"]["pooled"])]
    for p in pairs:
        if ranges:
            i = next(i for i, (lo, hi, _) in enumerate(BUCKETS) if lo <= p["_b"] < hi)
            p["range"] = ranges[i]["range"]
            p["range_verdict"] = ranges[i]["this_season"]["verdict"] if ranges[i]["this_season"]["verdict"] != "too thin" else f"too thin this season; pooled {ranges[i]['pooled']['verdict']}"
        for k in ("_b", "_p", "player_id"):
            p.pop(k, None)
    return {
        "date": date, "generated": dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z"),
        "calibration": f"rates under 15%: {CAL_OK}; rates 15-25%: {CAL_FAILED_MID}; rates 25%+: {CAL_FAILED}",
        "calibration_labels": {"under_15": CAL_OK, "15_to_25": CAL_FAILED_MID, "25_plus": CAL_FAILED}, "shrink_k": SHRINK_K, "pess_k": PESS_K, "career_lens": "data/player_games_history.csv (2023-24, 2024-25) + data/player_games.csv", "season": season,
        "calibration_backtest": None if not cal else {"run": cal.get("run"), "bar": "each range within 3 points of its prediction, n >= 200", "line_used": cal["line"],
                                                      "frozen_k": cal["frozen_k"], "ranges": ranges},
        "pull": {"file": os.path.basename(pull_path), "fetched_at": fetched_at},
        "game_log_through": df.date.max().date().isoformat(),
        "status_source": "docs/data/projections.json players[].status" + ("" if slate_ok else f" (NOT USED: that file is dated {proj.get('date')})"),
        "blowout_flag": "unavailable",
        "pair_count": len(pairs), "pairs": pairs, "excluded": dropped,
        "slip_rule": {"top_half_rank": half, "floor": SLIP_FLOOR, "pool": SLIP_POOL, "qualifying_pairs": len(qual)},
        "slips_2": two, "slips_3": three, "priced_slips": priced,
    }


def pct(x):
    return "–" if x is None else f"{100 * x:.1f}%"


def markdown(b, data_repo):
    """Private copy for the chat: adds the placement bar (higher of our pessimistic fair and Kalshi's combo multiple, times the margin)."""
    L = [f"# Double-double pair board — {b['date']}", "",
         f"Rates: **{b['calibration']}** (K = {b['shrink_k']}). Pull {b['pull']['file']} (fetched {b['pull']['fetched_at']}). Game log through {b['game_log_through']}. "
         f"Blowout flag {b['blowout_flag']}.", "",
         *([] if not b.get("calibration_backtest") else ["Calibration backtest by rate range (this season | pooled): " + "; ".join(
             f"{r['range']} {r['this_season']['verdict']} | {r['pooled']['verdict']}" for r in b["calibration_backtest"]["ranges"]) + ".", ""]),
         "| # | Player | Team | Opp | Stat + line | Blended | Season (n) | Career (n) | Cond. | Calibration | Tags | Minutes flags | Who's out | Matchup |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for p in b["pairs"]:
        m = p["matchup"]
        L.append(f"| {p['rank']} | {p['player']} | {p['team']} | {p['opp'] or '–'} | {p['stat']} {p['line']:g} | {pct(p['blended'])} | {pct(p['season_rate'])} ({p['season_n']}) | "
                 f"{pct(p['career_rate'])} ({p['career_n']}) | {pct(p['conditional'])} | {p['calibration']} | {', '.join(p['tags'])} | {'; '.join(p['flags'])} | {'; '.join(p['whos_out'])} | "
                 f"{'–' if not m else str(m['rank']) + '/' + str(m['of'])} |")

    def table(title, slips, bar=False):
        L.extend(["", f"## {title}", "", "| Pairs | Combined | Fair | Pess. fair | PP payout | Kalshi | Tags | Calibration |" + (" Bar | Clears |" if bar else ""), "|---|---|---|---|---|---|---|---|" + ("---|---|" if bar else "")])
        for s in slips:
            row = f"| {'; '.join(s['pairs'])} | {pct(s.get('combined_rate'))} | {s.get('fair', '–')}x | {s.get('pess_fair', '–')}x | {s.get('pp_payout') or ''} | {s.get('kalshi_combo') or ''} | {', '.join(s.get('tags', []))} | {s.get('calibration', '')} |"
            if bar:
                k = s.get("kalshi_combo") if isinstance(s.get("kalshi_combo"), float) else None
                if s.get("pess_fair"):
                    bar_x = MARGIN * max(s["pess_fair"], k or 0)
                    row += f" {bar_x:.1f}x{'' if k else ' (no numeric Kalshi price)'} | {'' if not s.get('pp_payout') else ('yes' if s['pp_payout'] > bar_x else 'no')} |"
                else:
                    row += " – | |"
            L.append(row)

    table("Top 2-pair combos (reference)", b["slips_2"])
    table(f"3-pair round robin (top {b['slip_rule']['pool']} qualifying pairs)", b["slips_3"], bar=True)
    table("Slips priced tonight (payout log)", b["priced_slips"], bar=True)
    L.extend(["", "## Not on the board", ""] + [f"- {x['player']}: {x['why']}" for x in b["excluded"]])
    path = Path(data_repo) / "dd" / f"dd_board_{b['date']}.md"
    path.write_text("\n".join(L) + "\n", encoding="utf-8")
    return path


# ---------------- calibration backtest ----------------
BUCKETS = [(0, .15, "<15%"), (.15, .25, "15–25%"), (.25, .35, "25–35%"), (.35, .45, "35–45%"), (.45, 1.01, "45%+")]
MIN_N = 200


def walk_forward(df, need=10):
    """One row per player-game x stat with the pre-game counts (games before that date only)."""
    rows = []
    d = df.sort_values(["player_id", "date"])
    grp = d.groupby("player_id")
    sgrp = d.groupby(["player_id", "season"])
    for stat in ("reb", "ast"):
        joint = ((d[stat] >= need) & (d.dd == 1)).astype(int)
        x = pd.DataFrame({"player_id": d.player_id, "date": d.date, "season": d.season, "stat": stat, "y": joint,
                          "cn": grp.cumcount(), "cj": joint.groupby(d.player_id).cumsum() - joint,
                          "sn": sgrp.cumcount(), "sj": joint.groupby([d.player_id, d.season]).cumsum() - joint,
                          "sdd": d.dd.groupby([d.player_id, d.season]).cumsum() - d.dd})
        rows.append(x)
    x = pd.concat(rows, ignore_index=True)
    x = x[x.cn > 0].copy()                                               # no rate without a game behind it
    x["excluded"] = (x.sn > 0) & (x.sdd / x.sn.where(x.sn > 0, 1) >= EXCLUDE_DD_RATE)
    return x


def blended(x, k):
    return (x.sj + k * (x.cj / x.cn)) / (x.sn + k)


def log_loss(p, y):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean())


def bucket_table(x, p, rng):
    out = []
    for lo, hi, label in BUCKETS:
        m = (p >= lo) & (p < hi)
        n = int(m.sum())
        if n == 0:
            out.append({"bucket": label, "n": 0, "verdict": "too thin"})
            continue
        sub = pd.DataFrame({"pid": x.player_id[m], "p": p[m], "y": x.y[m]})
        g = sub.groupby("pid").agg(n=("y", "size"), y=("y", "sum"), p=("p", "sum"))
        idx = rng.integers(0, len(g), size=(2000, len(g)))
        ys, ns, ps = g.y.values[idx].sum(1), g.n.values[idx].sum(1), g.p.values[idx].sum(1)
        act, pred = sub.y.mean(), sub.p.mean()
        lo_a, hi_a = np.percentile(ys / ns, [2.5, 97.5])
        lo_d, hi_d = np.percentile(ys / ns - ps / ns, [2.5, 97.5])
        out.append({"bucket": label, "n": n, "players": len(g), "predicted": round(float(pred), 4), "actual": round(float(act), 4), "gap_pts": round(100 * float(act - pred), 2),
                    "actual_ci95": [round(float(lo_a), 4), round(float(hi_a), 4)], "gap_ci95_pts": [round(100 * float(lo_d), 2), round(100 * float(hi_d), 2)],
                    "verdict": "too thin" if n < MIN_N else ("within 3" if abs(act - pred) <= 0.03 else "MISS")})
    return out


def backtest(history=False):
    """history=True (rerun approved by the CEO 2026-12-10): the career lens counts the 2023-24 and 2024-25 logs too, games before each
    date only. Graded rows stay 2025-26 and 2026-27. K is chosen by lowest log loss on 2025-26 alone."""
    df = load_log(history)
    x = walk_forward(df)
    x = x[~x.excluded & (x.season >= 2026)].copy()
    res = {"run": dt.date.today().isoformat(), "career_lens": "player_games_history.csv (2024, 2025) + player_games.csv" if history else "player_games.csv only", "game_log_through": df.date.max().date().isoformat(), "rows": len(x), "line": "ceil = 10 for REB and AST on every date (no PrizePicks pull on file for any graded date)", "k": {}}
    for k in (5, 15, 30):
        p = blended(x, k)
        res["k"][k] = {"log_loss_2026": log_loss(p[x.season == 2026], x.y[x.season == 2026]), "log_loss_2027": log_loss(p[x.season == 2027], x.y[x.season == 2027])}
    ll = {k: v["log_loss_2026"] for k, v in res["k"].items()}
    best = min(ll.values())
    tied = [k for k, v in ll.items() if abs(v - best) < 1e-12]
    res["frozen_k"] = SHRINK_K if len(tied) > 1 and SHRINK_K in tied else tied[0]
    res["k_tied_on_2026"] = tied
    k = res["frozen_k"]
    x["p"] = blended(x, k)
    # the board's own picks: top half of that date's pairs AND >= 25%
    x["rk"] = x.groupby("date").p.rank(ascending=False, method="first")
    x["half"] = np.ceil(x.groupby("date").p.transform("size") / 2)
    picks = x[(x.rk <= x.half) & (x.p >= SLIP_FLOOR)]
    rng = np.random.default_rng(20261210)
    res["all_pairs"], res["board_picks"] = {}, {}
    for name, sel in (("2026", lambda d: d.season == 2026), ("2027", lambda d: d.season == 2027), ("pooled", lambda d: d.season > 0)):
        a = x[sel(x)]
        b = picks[sel(picks)]
        res["all_pairs"][name] = bucket_table(a, a.p, rng)
        res["board_picks"][name] = bucket_table(b, b.p, rng)
    res["k_2027_tables"] = {kk: bucket_table(x[x.season == 2027], blended(x[x.season == 2027], kk), rng) for kk in (5, 30)}
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("board")
    b.add_argument("--date")
    b.add_argument("--pull")
    b.add_argument("--data-repo", default=str(DEFAULT_DATA_REPO))
    b.add_argument("--no-write", action="store_true")
    t = sub.add_parser("backtest")
    t.add_argument("--out")
    t.add_argument("--history", action="store_true", help="career lens includes data/player_games_history.csv")
    a = ap.parse_args()
    if a.cmd == "backtest":
        res = backtest(a.history)
        text = json.dumps(res, indent=1)
        if a.out:
            Path(a.out).write_text(text, encoding="utf-8")
        print(text)
        return 0
    date = a.date or json.load(open(SITE_DATA / "projections.json", encoding="utf-8"))["date"]
    pull = a.pull or find_pull(a.data_repo, date)
    if not pull:
        print(f"[dd-board] no PrizePicks pull on file for {date} in {a.data_repo}/pp_raw: board not built")
        return 1
    board = build_board(date, pull, a.data_repo)
    if not a.no_write:
        OUT_JSON.write_text(json.dumps(board, ensure_ascii=False, indent=1, allow_nan=False) + "\n", encoding="utf-8")
        md = markdown(board, a.data_repo)
        print(f"[dd-board] {date}: {board['pair_count']} pairs, {len(board['slips_3'])} three-pair slips -> {OUT_JSON} and {md}")
    else:
        print(json.dumps(board, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
