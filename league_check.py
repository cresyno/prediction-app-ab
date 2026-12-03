"""
league_check.py  -  which leagues can the model be trusted on?

For every league it replays about 18 months of past games. For each game the model only sees
games played BEFORE it (it is re-fitted every 45 days), exactly like a real prediction. Then it
compares what the model said with what happened and saves league_report.json for the page.

A league is marked:
  ok         the model beat plain guessing on results AND its "team scores 1+" picks at 75%+ came in
             about as often as it said
  weak       it did not beat guessing, or its 75%+ picks came in clearly less often than it said
  unchecked  not enough games to tell

Run:  python league_check.py            (all leagues, takes a while)
      python league_check.py E0 SP1     (only these)
"""
import os, sys, json, time, datetime as dt
import numpy as np
import pandas as pd
import football_ai as fa

TEST_DAYS = int(os.environ.get("TEST_DAYS", 548))
STEP_DAYS = int(os.environ.get("STEP_DAYS", 45))
MIN_TRAIN = 300
HI = 0.75
OUT = os.path.join(fa.HERE, "league_report.json")


def replay(df, today, weight):
    fa.XG_WEIGHT = weight
    rows, unseen = [], 0
    cut = today - pd.Timedelta(days=TEST_DAYS)
    while cut < today:
        end = cut + pd.Timedelta(days=STEP_DAYS)
        train, test = df[df.Date < cut], df[(df.Date >= cut) & (df.Date < end)]
        if len(train) >= MIN_TRAIN and len(test):
            fa.TODAY = cut
            model = fa.fit_league(train)
            for r in test.itertuples():
                if r.HomeTeam not in model["idx"] or r.AwayTeam not in model["idx"]:
                    unseen += 1
                    continue
                S = fa.analyse(model, r.HomeTeam, r.AwayTeam)["sections"]
                tg = S["Team Goals"]
                rows.append((S["Result"]["Home Win"], S["Result"]["Draw"], S["Result"]["Away Win"],
                             tg[r.HomeTeam + " Over 0.5"], tg[r.AwayTeam + " Over 0.5"], S["Total Goals"]["Over 1.5"],
                             0 if r.FTHG > r.FTAG else 1 if r.FTHG == r.FTAG else 2, int(r.FTHG), int(r.FTAG)))
        cut = end
    return rows, unseen


def hi_slice(p, hit):
    m = p >= HI
    n = int(m.sum())
    return {"n": n, "said": round(float(p[m].mean()), 3) if n else None, "actual": round(float(hit[m].mean()), 3) if n else None}


def score(rows):
    """Lower is better: log-loss on results + on 'team scores 1+' + on 'over 1.5'."""
    a = np.array(rows, dtype=float)
    n = len(a)
    ll = lambda p, hit: float(-np.mean(np.log(np.clip(np.where(hit > 0, p, 1 - p), 1e-9, 1))))
    res = float(-np.mean(np.log(np.clip(a[np.arange(n), a[:, 6].astype(int)], 1e-9, 1))))
    team = ll(np.concatenate([a[:, 3], a[:, 4]]), np.concatenate([(a[:, 7] >= 1), (a[:, 8] >= 1)]).astype(float))
    o15 = ll(a[:, 5], ((a[:, 7] + a[:, 8]) >= 2).astype(float))
    return res + team + o15


def summarise(rows, unseen):
    a = np.array(rows, dtype=float)
    n = len(a)
    P, y, hg, ag = a[:, 0:3], a[:, 6].astype(int), a[:, 7], a[:, 8]
    model_ll = float(-np.mean(np.log(np.clip(P[np.arange(n), y], 1e-9, 1))))
    freq = np.bincount(y, minlength=3) / n
    base_ll = float(-np.mean(np.log(freq[y])))
    team_p = np.concatenate([a[:, 3], a[:, 4]])
    team_hit = np.concatenate([(hg >= 1), (ag >= 1)]).astype(float)
    th = hi_slice(team_p, team_hit)
    o15 = hi_slice(a[:, 5], ((hg + ag) >= 2).astype(float))
    gain = base_ll - model_ll
    if n < 150:
        trust, why = "unchecked", "Only %d games could be replayed." % n
    elif gain <= 0.003:
        trust, why = "weak", "Did not beat plain guessing on match results (gain %.3f)." % gain
    elif th["n"] >= 40 and th["actual"] < th["said"] - 0.04:
        trust, why = "weak", "Its 75%%+ 'team scores' picks happened %d%% of the time but it said %d%% (%d picks)." % (round(th["actual"] * 100), round(th["said"] * 100), th["n"])
    else:
        trust = "ok"
        why = "Beat plain guessing on results (gain %.3f)." % gain
        if th["n"] >= 40:
            why += " Its 75%%+ 'team scores' picks happened %d%% of the time; it said %d%% (%d picks)." % (round(th["actual"] * 100), round(th["said"] * 100), th["n"])
    return {"n": n, "unseen": unseen, "gain": round(gain, 4), "team_hi": th, "over15_hi": o15, "trust": trust, "why": why}


def main():
    wanted = [c.upper() for c in sys.argv[1:]] or list(fa.ACTIVE)
    today = fa.TODAY
    report = {"generated": dt.datetime.now().isoformat(timespec="seconds"),
              "method": "Replayed about %d months of past games per league; the model only saw earlier games." % round(TEST_DAYS / 30.4),
              "leagues": {}}
    if os.path.exists(OUT) and len(sys.argv) > 1:                       # keep other leagues when re-checking a few
        try: report["leagues"] = json.load(open(OUT, encoding="utf-8")).get("leagues", {})
        except Exception: pass
    for code in wanted:
        t0 = time.time()
        fa.TODAY = today
        df = fa.load_results(code)
        name = fa.LEAGUES.get(code, code)
        if df is None or len(df) < MIN_TRAIN + 100:
            report["leagues"][code] = {"name": name, "n": 0, "trust": "unchecked", "why": "Not enough past results downloaded."}
            print("%-4s %-22s unchecked (no data)" % (code, name)); continue
        has_shots = int(df.HST.notna().sum()) >= 100
        weights = [0.0, 0.5] if has_shots else [0.0]
        runs = {}
        for w in weights:
            runs[w] = replay(df, today, w)
        fa.TODAY = today
        usable = {w: r for w, r in runs.items() if len(r[0]) >= 30}
        if not usable:
            res = {"n": max(len(r[0]) for r in runs.values()), "trust": "unchecked", "why": "Only a few games could be replayed."}
        else:
            scores = {w: score(r[0]) for w, r in usable.items()}
            best = 0.0
            if 0.5 in scores and scores[0.5] < scores[0.0] - 0.001:
                best = 0.5
            res = summarise(*usable[best])
            res["xg_weight"] = best
            res["compare"] = {("%.1f" % w): round(v, 4) for w, v in scores.items()}
        res["name"] = name
        report["leagues"][code] = res
        print("%-4s %-22s %-9s n=%-4d gain=%s shots-weight=%s  %.0fs" % (code, name, res["trust"], res["n"], res.get("gain"), res.get("xg_weight"), time.time() - t0))
        report["generated"] = dt.datetime.now().isoformat(timespec="seconds")
        with open(OUT, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=1)
    print("\nSaved league_report.json")
    c = {}
    for v in report["leagues"].values(): c[v["trust"]] = c.get(v["trust"], 0) + 1
    print("Summary:", c)


if __name__ == "__main__":
    main()
              
