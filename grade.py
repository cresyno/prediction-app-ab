"""
grade.py  -  how accurate is the AI on REAL games it predicted before kick-off?

Reads predictions_log.csv (written by daily_run.py), finds the real results on football-data.co.uk,
and writes scorecard.json for the page. It shows, with real numbers:
  * for each kind of pick: what the AI said vs how often it happened
  * how often its very sure picks (80%+, 90%+) really came in
  * what would have happened to accumulators built from its safest picks
"""
import os, csv, json, datetime as dt
import numpy as np
import pandas as pd
import football_ai as fa

LOG = os.path.join(fa.HERE, "predictions_log.csv")
OUT = os.path.join(fa.HERE, "scorecard.json")
CODE = {v: k for k, v in fa.LEAGUES.items()}

EVENTS = [
    ("Home win", "p_home", lambda h, a: h > a),
    ("Draw", "p_draw", lambda h, a: h == a),
    ("Away win", "p_away", lambda h, a: a > h),
    ("Over 0.5 goals", "p_over05", lambda h, a: h + a >= 1),
    ("Over 1.5 goals", "p_over15", lambda h, a: h + a >= 2),
    ("Over 2.5 goals", "p_over25", lambda h, a: h + a >= 3),
    ("Both teams score", "p_btts_yes", lambda h, a: h >= 1 and a >= 1),
    ("Home team scores 1+", "p_home_o05", lambda h, a: h >= 1),
    ("Away team scores 1+", "p_away_o05", lambda h, a: a >= 1),
]
TEAM_SCORES = {"Home team scores 1+", "Away team scores 1+"}
BUCKETS = [(0, .5, "under 50%"), (.5, .6, "50-60%"), (.6, .7, "60-70%"), (.7, .8, "70-80%"), (.8, .9, "80-90%"), (.9, 1.01, "90%+")]


def load_results(codes):
    idx = {}
    for code in codes:
        df = fa.load_results(code, True)
        if df is None:
            continue
        for r in df.itertuples():
            idx.setdefault((r.HomeTeam, r.AwayTeam), []).append((r.Date, int(r.FTHG), int(r.FTAG)))
    return idx


def rate(items):
    n = len(items)
    return {"n": n, "said": round(float(np.mean([p for p, _ in items])), 3) if n else None,
            "actual": round(float(np.mean([h for _, h in items])), 3) if n else None}


def main():
    if not os.path.exists(LOG):
        print("No predictions_log.csv yet. Run daily_run.py first.")
        json.dump({"generated": dt.datetime.now().isoformat(timespec="seconds"), "graded": 0}, open(OUT, "w"))
        return
    rows = list(csv.DictReader(open(LOG, encoding="utf-8")))
    codes = sorted({CODE[r["league"]] for r in rows if r["league"] in CODE})
    idx = load_results(codes)
    today = pd.Timestamp(dt.date.today())
    games, pending, missing = [], 0, 0
    for r in rows:
        d = pd.Timestamp(r["date"])
        res = None
        for rd, h, a in idx.get((r["home"], r["away"]), []):
            if abs((rd - d).days) <= 1:
                res = (h, a)
                break
        if res is None:
            if d < today - pd.Timedelta(days=3):
                missing += 1                      # old enough that a result should exist (postponed, or a name problem)
            else:
                pending += 1
            continue
        ev = []
        for name, col, f in EVENTS:
            try:
                ev.append((name, float(r[col]), bool(f(*res))))
            except (KeyError, ValueError, TypeError):
                pass
        games.append({"date": r["date"], "league": r["league"], "ev": ev})

    out = {"generated": dt.datetime.now().isoformat(timespec="seconds"), "graded": len(games), "pending": pending, "missing": missing}
    if not games:
        json.dump(out, open(OUT, "w"), indent=1)
        print("Nothing to grade yet: %d games are still waiting for results." % pending)
        return
    out["from"], out["to"] = min(g["date"] for g in games), max(g["date"] for g in games)

    by = {}
    for g in games:
        for name, p, hit in g["ev"]:
            by.setdefault(name, []).append((p, hit))
    out["markets"] = [dict(rate(by[name]), name=name) for name, _, _ in EVENTS if name in by]

    allev = [(p, hit) for g in games for _, p, hit in g["ev"]]
    out["buckets"] = [dict(rate([e for e in allev if lo <= e[0] < hi]), label=lab) for lo, hi, lab in BUCKETS]
    team = [(p, hit) for g in games for n, p, hit in g["ev"] if n in TEAM_SCORES]
    out["team_hi"] = {"p80": rate([e for e in team if e[0] >= .8]), "p90": rate([e for e in team if e[0] >= .9])}

    pl = {}
    for g in games:
        for n, p, hit in g["ev"]:
            if n in TEAM_SCORES:
                pl.setdefault(g["league"], []).append((p, hit))
    out["by_league"] = sorted([dict(rate(v), name=k, games=len(v) // 2) for k, v in pl.items() if len(v) >= 20], key=lambda x: -x["n"])

    # accumulators: each day, one pick per game (the most likely one), take the k safest across games
    def accas(allowed):
        res = []
        for k in (2, 3, 5):
            days = {}
            for g in games:
                legs = [(p, hit) for n, p, hit in g["ev"] if allowed is None or n in allowed]
                if legs:
                    days.setdefault(g["date"], []).append(max(legs))
            wins, said, n = 0, [], 0
            for legs in days.values():
                if len(legs) < k:
                    continue
                top = sorted(legs, reverse=True)[:k]
                n += 1
                wins += all(h for _, h in top)
                said.append(float(np.prod([p for p, _ in top])))
            if n:
                act = wins / n
                res.append({"legs": k, "days": n, "won": wins, "said": round(float(np.mean(said)), 3), "actual": round(act, 3),
                            "breakeven": round(1 / act, 2) if act > 0 else None})
        return res
    out["accas_any"] = accas(None)
    out["accas_team"] = accas(TEAM_SCORES)

    json.dump(out, open(OUT, "w"), indent=1)
    print("Graded %d games (%s to %s); %d waiting for results; %d with no result found." % (len(games), out["from"], out["to"], pending, missing))
    print("\nWhat the AI said vs what happened")
    for m in out["markets"]:
        print("  %-22s %4d picks   said %2d%%   happened %2d%%" % (m["name"], m["n"], round(m["said"] * 100), round(m["actual"] * 100)))
    print("\nVery sure 'team scores 1+' picks")
    for k, lab in (("p80", "80%+"), ("p90", "90%+")):
        v = out["team_hi"][k]
        if v["n"]:
            print("  %s: %d picks, happened %d%% (said %d%%)" % (lab, v["n"], round(v["actual"] * 100), round(v["said"] * 100)))
    for key, title in (("accas_any", "Accumulators of the safest pick per game"), ("accas_team", "Accumulators of the safest 'team scores 1+' picks")):
        print("\n" + title)
        for a in out[key]:
            print("  %d legs: won %d of %d days (%d%%), AI expected %d%%. Break-even odds %s" % (a["legs"], a["won"], a["days"], round(a["actual"] * 100), round(a["said"] * 100), a["breakeven"]))


if __name__ == "__main__":
    main()
      
