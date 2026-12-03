"""
daily_run.py  (version 2: 22 leagues)

What it does every morning:
  1. Downloads past results for 22 leagues (football-data.co.uk) and fits one goals model per league.
  2. Gets the next few days of fixtures:
       - football-data.co.uk fixtures.csv: all 22 leagues, team names identical to the results, no API key.
       - football-data.org free API (only if you have a key): confirmed kick-off times for 8 of the leagues.
  3. Writes predictions.json (for the page) and appends each game's first prediction to predictions_log.csv.

Nothing fails silently: skipped games, failed downloads and old data are printed and saved in
predictions.json under "skipped" and "warnings".
"""
import os, re, csv, json, time, difflib, unicodedata, urllib.request, urllib.error
import datetime as dt
import numpy as np
import pandas as pd
import football_ai as fa

RUN = list(fa.ACTIVE)                       # 22 main leagues + 14 extra leagues
DAYS_AHEAD = 7
THIN_GAMES = 20                             # a team with fewer league games than this in the last ~13 months = "thin data"
DEFAULT_WEIGHT = 0.0                        # shots weight until league_check.py has picked one for a league
HERE = fa.HERE
FIX_URL = "https://www.football-data.co.uk/fixtures.csv"
FREE_API = {"E0": "PL", "E1": "ELC", "SP1": "PD", "D1": "BL1", "N1": "DED", "I1": "SA", "F1": "FL1", "P1": "PPL"}
WAT_HOURS = 1                               # Nigeria = UTC+1, no daylight saving


def now_utc():
    return dt.datetime.now(dt.timezone.utc).replace(tzinfo=None)


# --------------------------------------------------------------------------- names (only used for API rows)
def norm(s):
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode().lower()
    s = re.sub(r"[^a-z0-9 ]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()


DROP = {"fc", "afc", "cf", "ac", "sc", "sv", "ssc", "as", "us", "rc", "rcd", "cd", "ud", "calcio"}


def key(s):
    return " ".join(t for t in norm(s).split() if t not in DROP and not (t.isdigit() and len(t) <= 4))


ALIAS_RAW = {
    "Manchester City": "Man City", "Manchester United": "Man United", "Nottingham Forest": "Nott'm Forest",
    "Wolverhampton Wanderers": "Wolves", "Tottenham Hotspur": "Tottenham", "Paris Saint-Germain": "Paris SG",
    "FC Bayern München": "Bayern Munich", "Borussia Mönchengladbach": "M'gladbach",
    "Club Atlético de Madrid": "Ath Madrid", "Athletic Club": "Ath Bilbao", "Real Sociedad de Fútbol": "Sociedad",
    "Real Betis Balompié": "Betis", "RC Celta de Vigo": "Celta", "Rayo Vallecano de Madrid": "Vallecano",
    "Deportivo Alavés": "Alaves", "FC Internazionale Milano": "Inter", "1. FC Köln": "FC Koln",
    "1. FC Union Berlin": "Union Berlin", "Eintracht Frankfurt": "Ein Frankfurt", "Borussia Dortmund": "Dortmund",
    "Bayer 04 Leverkusen": "Leverkusen", "Hamburger SV": "Hamburg", "Stade Rennais FC 1901": "Rennes",
    "Stade Brestois 29": "Brest", "RC Strasbourg Alsace": "Strasbourg", "Olympique de Marseille": "Marseille",
    "Olympique Lyonnais": "Lyon", "AS Monaco FC": "Monaco", "Lille OSC": "Lille", "ACF Fiorentina": "Fiorentina",
    "AC Milan": "Milan", "Parma Calcio 1913": "Parma", "US Sassuolo Calcio": "Sassuolo", "Como 1907": "Como",
    "Bologna FC 1909": "Bologna", "Hellas Verona FC": "Verona", "Genoa CFC": "Genoa", "OGC Nice": "Nice",
    "Angers SCO": "Angers", "FC Lorient": "Lorient", "Toulouse FC": "Toulouse", "Le Havre AC": "Le Havre",
    "AJ Auxerre": "Auxerre", "FC Metz": "Metz", "FC Nantes": "Nantes",
    "Queens Park Rangers": "QPR", "West Bromwich Albion": "West Brom", "Blackburn Rovers": "Blackburn",
    "Birmingham City": "Birmingham", "Stoke City": "Stoke", "Derby County": "Derby", "Leeds United": "Leeds",
    "Coventry City": "Coventry", "Preston North End": "Preston", "Norwich City": "Norwich",
    "Charlton Athletic": "Charlton", "Swansea City": "Swansea", "Cardiff City": "Cardiff", "Hull City": "Hull",
    "Ipswich Town": "Ipswich", "Sheffield Wednesday": "Sheffield Weds", "Oxford United": "Oxford",
    "Leicester City": "Leicester", "Newcastle United": "Newcastle", "West Ham United": "West Ham",
    "Brighton & Hove Albion": "Brighton", "AFC Bournemouth": "Bournemouth", "Real Madrid CF": "Real Madrid",
    "FC Barcelona": "Barcelona", "RCD Espanyol de Barcelona": "Espanyol", "RCD Mallorca": "Mallorca",
    "CA Osasuna": "Osasuna", "SV Werder Bremen": "Werder Bremen", "VfB Stuttgart": "Stuttgart",
    "VfL Wolfsburg": "Wolfsburg", "TSG 1899 Hoffenheim": "Hoffenheim", "1. FSV Mainz 05": "Mainz",
    "SC Freiburg": "Freiburg", "FC St. Pauli 1910": "St Pauli", "1. FC Heidenheim 1846": "Heidenheim",
    "AFC Ajax": "Ajax", "Feyenoord Rotterdam": "Feyenoord", "FC Twente '65": "Twente", "SC Heerenveen": "Heerenveen",
    "NEC Nijmegen": "Nijmegen", "PEC Zwolle": "Zwolle", "Fortuna Sittard": "For Sittard", "Heracles Almelo": "Heracles",
    "Sport Lisboa e Benfica": "Benfica", "Sporting Clube de Portugal": "Sp Lisbon", "FC Porto": "Porto",
    "Sporting Clube de Braga": "Sp Braga", "Vitória SC": "Guimaraes", "Vitória Sport Clube": "Guimaraes",
}
ALIAS = {key(k): v for k, v in ALIAS_RAW.items()}


def match_team(api_names, model_teams):
    teams = set(model_teams)
    by_key = {}
    for t in model_teams:
        by_key.setdefault(key(t), []).append(t)
    names = [n for n in api_names if n]
    for n in names:
        if n in teams:
            return n
    for n in names:
        t = ALIAS.get(key(n))
        if t in teams:
            return t
    for n in names:
        c = by_key.get(key(n), [])
        if len(c) == 1:
            return c[0]
    best = []
    for n in names:
        kn = key(n)
        for k, c in by_key.items():
            if len(c) == 1:
                best.append((difflib.SequenceMatcher(None, kn, k).ratio(), c[0]))
    best.sort(reverse=True)
    if best and best[0][0] >= 0.88 and (len(best) == 1 or best[0][0] - best[1][0] >= 0.05):
        return best[0][1]
    return None


# --------------------------------------------------------------------------- models
def league_weights():
    p = os.path.join(HERE, "league_report.json")
    try:
        d = json.load(open(p, encoding="utf-8")).get("leagues", {})
        return {c: float(v["xg_weight"]) for c, v in d.items() if "xg_weight" in v}
    except Exception:
        return {}


def build_models(warnings):
    W = league_weights()
    models = {}
    for code in RUN:
        fa.XG_WEIGHT = W.get(code, DEFAULT_WEIGHT)
        df = fa.load_results(code, True)
        if df is None or len(df) < 100:
            warnings.append("%s (%s): no usable results downloaded, league skipped" % (fa.LEAGUES.get(code, code), code))
            continue
        models[code] = fa.fit_league(df)
        print("  %-22s %5d games, %2d teams, shots weight %.1f" % (fa.LEAGUES.get(code, code), len(df), len(models[code]["teams"]), fa.XG_WEIGHT))
    return models, W


def stale_warnings(codes):
    out = []
    season = fa.season_codes()[0]
    for c in codes:
        p = os.path.join(fa.DATA_DIR, ("%s_extra.csv" % c) if c in fa.EXTRA else ("%s_%s.csv" % (c, season)))
        if not os.path.exists(p):
            out.append("%s: no results file for the current season (%s), ratings use older seasons only" % (fa.LEAGUES.get(c, c), season))
        elif (time.time() - os.path.getmtime(p)) / 3600 > 30:
            out.append("%s: results data is %.0f hours old, the download probably failed" % (fa.LEAGUES.get(c, c), (time.time() - os.path.getmtime(p)) / 3600))
    return out


# --------------------------------------------------------------------------- fixtures
def uk_to_wat(date, hhmm):
    """football-data.co.uk times are UK local time. Returns Nigerian time as a Timestamp."""
    try:
        h, m = [int(x) for x in str(hhmm).strip().split(":")[:2]]
    except Exception:
        return None
    naive = dt.datetime(date.year, date.month, date.day, h, m)
    try:
        from zoneinfo import ZoneInfo
        utc = naive.replace(tzinfo=ZoneInfo("Europe/London")).astimezone(dt.timezone.utc).replace(tzinfo=None)
    except Exception:
        utc = naive - dt.timedelta(hours=1 if 4 <= date.month <= 10 else 0)       # rough BST/GMT fallback
    return pd.Timestamp(utc + dt.timedelta(hours=WAT_HOURS))


def csv_fixtures(models, warnings, t0, t1):
    raw = None
    for _ in range(3):
        try:
            req = urllib.request.Request(FIX_URL, headers={"User-Agent": "Mozilla/5.0"})
            raw = urllib.request.urlopen(req, timeout=30).read()
            if len(raw) > 100:
                os.makedirs(fa.DATA_DIR, exist_ok=True)
                open(os.path.join(fa.DATA_DIR, "fixtures.csv"), "wb").write(raw)
                break
            raw = None
        except Exception:
            time.sleep(2)
    if raw is None:
        p = os.path.join(fa.DATA_DIR, "fixtures.csv")
        if os.path.exists(p):
            raw = open(p, "rb").read()
            warnings.append("fixtures.csv could not be downloaded, so an older saved copy was used")
        else:
            warnings.append("fixtures.csv could not be downloaded and there is no saved copy")
            return []
    df = fa.parse_csv(raw)
    for c in ("Div", "Date", "HomeTeam", "AwayTeam"):
        if c not in df.columns:
            warnings.append("fixtures.csv has no %s column, so it could not be used" % c)
            return []
    df = df.dropna(subset=["Div", "Date", "HomeTeam", "AwayTeam"]).copy()
    df["Date"] = fa.parse_dates(df["Date"])
    df = df.dropna(subset=["Date"])
    rows = []
    for r in df.to_dict("records"):
        div = str(r["Div"]).strip()
        if div not in models:
            continue
        ko = uk_to_wat(r["Date"], r.get("Time")) if "Time" in df.columns else None
        day = (ko.normalize() if ko is not None else r["Date"])
        if day < t0 or day > t1:
            continue
        if ko is not None and ko < pd.Timestamp(now_utc() + dt.timedelta(hours=WAT_HOURS)) - pd.Timedelta(minutes=5):
            continue                                              # already kicked off
        rows.append({"div": div, "home": str(r["HomeTeam"]).strip(), "away": str(r["AwayTeam"]).strip(),
                     "date": day, "time": ko.strftime("%H:%M") if ko is not None else ""})
    return rows


def get_key():
    k = os.environ.get("FOOTBALL_DATA_API_KEY", "").strip()
    if k:
        return k
    p = os.path.join(HERE, "api_key.txt")
    if os.path.exists(p):
        return open(p).read().strip()
    return ""


def api_fixtures(models, warnings, t0, t1):
    k = get_key()
    if not k:
        warnings.append("No football-data.org API key was found (GitHub secret FOOTBALL_DATA_API_KEY). Only games in fixtures.csv are used, and that file usually lacks the weekend until late in the week, so expect few games.")
        return []
    d1, d2 = (t0 - pd.Timedelta(days=1)).strftime("%Y-%m-%d"), (t1 + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    rows, first = [], True
    for code, comp in FREE_API.items():
        if code not in models:
            continue
        if not first:
            time.sleep(6.5)                                       # free plan: 10 calls per minute
        first = False
        url = "https://api.football-data.org/v4/competitions/%s/matches?dateFrom=%s&dateTo=%s" % (comp, d1, d2)
        data = None
        for attempt in range(2):
            try:
                req = urllib.request.Request(url, headers={"X-Auth-Token": k})
                with urllib.request.urlopen(req, timeout=30) as r:
                    data = json.loads(r.read().decode())
                break
            except urllib.error.HTTPError as e:
                if e.code == 429 and attempt == 0:
                    time.sleep(60)
                    continue
                warnings.append("%s (%s): kick-off times API error %s" % (fa.LEAGUES.get(code, code), comp, e.code))
                break
            except Exception as e:
                warnings.append("%s (%s): kick-off times API %s" % (fa.LEAGUES.get(code, code), comp, type(e).__name__))
                break
        for m in (data or {}).get("matches", []):
            if m.get("status") not in ("SCHEDULED", "TIMED"):
                continue
            ko = pd.to_datetime(m["utcDate"]).tz_convert("UTC").tz_localize(None) + pd.Timedelta(hours=WAT_HOURS)
            teams = list(models[code]["idx"].keys())
            h = match_team([m["homeTeam"].get("name"), m["homeTeam"].get("shortName")], teams)
            a = match_team([m["awayTeam"].get("name"), m["awayTeam"].get("shortName")], teams)
            if h and a:
                rows.append({"div": code, "home": h, "away": a, "date": ko.normalize(), "time": ko.strftime("%H:%M")})
    return rows


# --------------------------------------------------------------------------- API-Football (api-football.com)
APIF_IDS = {"E0": 39, "E1": 40, "E2": 41, "E3": 42, "EC": 43, "SC0": 179, "SC1": 180, "SC2": 183, "SC3": 184,
            "D1": 78, "D2": 79, "I1": 135, "I2": 136, "SP1": 140, "SP2": 141, "F1": 61, "F2": 62,
            "N1": 88, "B1": 144, "P1": 94, "T1": 203, "G1": 197,
            "AUT": 218, "SWZ": 207, "DNK": 119, "POL": 106, "ROU": 283, "NOR": 103, "SWE": 113, "FIN": 244,
            "IRL": 357, "BRA": 71, "ARG": 128, "MEX": 262, "USA": 253, "JPN": 98}


def get_apif_key():
    k = os.environ.get("APIFOOTBALL_KEY", "").strip()
    if k:
        return k
    p = os.path.join(HERE, "apifootball_key.txt")
    return open(p).read().strip() if os.path.exists(p) else ""


def apif_fixtures(models, warnings, t0, t1):
    """One call per day returns every league's games that day. Optional: skipped quietly when there is no key."""
    k = get_apif_key()
    if not k:
        print("  API-Football: no key (APIFOOTBALL_KEY), skipped")
        return []
    by_id = {v: c for c, v in APIF_IDS.items() if c in models}
    rows, unmatched, calls, first = [], set(), 0, True
    day = t0 - pd.Timedelta(days=1)
    while day <= t1:
        if not first:
            time.sleep(6.5)                                           # free plan: 10 calls per minute
        first = False
        url = "https://v3.football.api-sports.io/fixtures?date=%s" % day.strftime("%Y-%m-%d")
        day += pd.Timedelta(days=1)
        data = None
        for attempt in range(2):
            try:
                req = urllib.request.Request(url, headers={"x-apisports-key": k})
                with urllib.request.urlopen(req, timeout=30) as r:
                    data = json.loads(r.read().decode())
                break
            except urllib.error.HTTPError as e:
                if e.code == 429 and attempt == 0:
                    time.sleep(60)
                    continue
                warnings.append("API-Football: error %s" % e.code)
                break
            except Exception as e:
                warnings.append("API-Football: %s" % type(e).__name__)
                break
        if data is None:
            break
        errs = data.get("errors")
        if errs:                                                      # a plan or request-limit message
            msg = "; ".join(str(v) for v in (errs.values() if isinstance(errs, dict) else errs))
            warnings.append("API-Football said: " + msg[:200])
            break
        calls += 1
        for m in data.get("response", []):
            code = by_id.get((m.get("league") or {}).get("id"))
            fx = m.get("fixture") or {}
            if not code or (fx.get("status") or {}).get("short") != "NS":
                continue
            ko = pd.to_datetime(fx["date"], utc=True).tz_localize(None) + pd.Timedelta(hours=WAT_HOURS)
            teams = list(models[code]["idx"].keys())
            hn, an = m["teams"]["home"].get("name"), m["teams"]["away"].get("name")
            h, a = match_team([hn], teams), match_team([an], teams)
            if h and a:
                rows.append({"div": code, "home": h, "away": a, "date": ko.normalize(), "time": ko.strftime("%H:%M")})
            else:
                unmatched.add("%s (%s)" % (hn if not h else an, code))
    if unmatched:
        warnings.append("API-Football: could not match %d team name(s), so those games were left out: %s" % (len(unmatched), ", ".join(sorted(unmatched)[:8])))
    print("  API-Football: %d call(s), %d games" % (calls, len(rows)))
    return rows


# --------------------------------------------------------------------------- log
LOG = os.path.join(HERE, "predictions_log.csv")
LOG_COLS = ["logged_at", "date", "league", "home", "away", "xg_home", "xg_away", "p_home", "p_draw", "p_away",
            "p_over05", "p_over15", "p_over25", "p_btts_yes", "p_home_o05", "p_away_o05"]


def log_predictions(matches):
    seen = set()
    if os.path.exists(LOG):
        with open(LOG, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                seen.add((r["date"], r["home"], r["away"]))
    new = [m for m in matches if (m["date"], m["home"], m["away"]) not in seen]
    if not new:
        return 0
    head = not os.path.exists(LOG)
    with open(LOG, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if head:
            w.writerow(LOG_COLS)
        for m in new:
            S, tg = m["markets"], m["markets"]["Team Goals"]
            w.writerow([dt.datetime.now().isoformat(timespec="seconds"), m["date"], m["league"], m["home"], m["away"],
                        m["xg_home"], m["xg_away"], round(S["Result"]["Home Win"], 4), round(S["Result"]["Draw"], 4),
                        round(S["Result"]["Away Win"], 4), round(S["Total Goals"]["Over 0.5"], 4), round(S["Total Goals"]["Over 1.5"], 4),
                        round(S["Total Goals"]["Over 2.5"], 4), round(S["BTTS"]["Yes"], 4),
                        round(tg["%s Over 0.5" % m["home"]], 4), round(tg["%s Over 0.5" % m["away"]], 4)])
    return len(new)


# --------------------------------------------------------------------------- main
def run_automated():
    warnings, skipped = [], []
    print("Building models for %d leagues..." % len(RUN))
    models, W = build_models(warnings)
    if not models:
        print("!! No models could be built (results download failed?). Nothing written.")
        return
    warnings += stale_warnings(list(models))

    t0 = pd.Timestamp(now_utc() + dt.timedelta(hours=WAT_HOURS)).normalize()
    t1 = t0 + pd.Timedelta(days=DAYS_AHEAD - 1)
    print("Fetching fixtures...")
    fx = {}
    for r in csv_fixtures(models, warnings, t0, t1):
        fx[(r["div"], r["home"], r["away"])] = r
    n_csv = len(fx)
    for r in api_fixtures(models, warnings, t0, t1):
        k = (r["div"], r["home"], r["away"])
        if k in fx:
            fx[k].update(date=r["date"], time=r["time"])          # the API has the confirmed date and time
        elif t0 <= r["date"] <= t1:
            fx[k] = r
    n_fd = len(fx)
    for r in apif_fixtures(models, warnings, t0, t1):
        k = (r["div"], r["home"], r["away"])
        if k in fx:
            fx[k].update(date=r["date"], time=r["time"])
        elif t0 <= r["date"] <= t1:
            fx[k] = r
    print("  %d from fixtures.csv, %d after football-data.org (key %s), %d after API-Football" % (n_csv, n_fd, "found" if get_key() else "NOT FOUND", len(fx)))

    out_matches = []
    for (div, h, a), r in sorted(fx.items(), key=lambda kv: (kv[1]["date"], kv[1]["time"], kv[0][0])):
        m = models[div]
        miss = [t for t in (h, a) if t not in m["idx"]]
        if miss:
            skipped.append("%s: %s v %s, no history for %s (new team?)" % (fa.LEAGUES.get(div, div), h, a, " and ".join(miss)))
            continue
        try:
            res = fa.analyse(m, h, a)
        except Exception as e:
            skipped.append("%s: %s v %s, %s" % (fa.LEAGUES.get(div, div), h, a, e))
            continue
        out_matches.append({
            "league": fa.LEAGUES.get(div, div), "div": div, "date": r["date"].strftime("%Y-%m-%d"), "time": r["time"],
            "home": res["home"], "away": res["away"],
            "xg_home": round(res["xg_h"], 2), "xg_away": round(res["xg_a"], 2),
            "markets": res["sections"], "form_home": res["form_h"], "form_away": res["form_a"],
            "thin_home": m["recent"].get(h, 0) < THIN_GAMES, "thin_away": m["recent"].get(a, 0) < THIN_GAMES,
        })

    if not out_matches:
        print("!! No games to predict in the next %d days. predictions.json was not changed." % DAYS_AHEAD)
        for w in warnings:
            print("  WARNING:", w)
        return
    out = {"generated": dt.datetime.now().isoformat(timespec="seconds"), "times": "Nigerian time (WAT)",
           "leagues": len(models), "matches": out_matches, "skipped": skipped, "warnings": warnings,
           "shots_weight": {c: W.get(c, DEFAULT_WEIGHT) for c in models}}
    with open(os.path.join(HERE, "predictions.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1, ensure_ascii=False)
    added = log_predictions(out_matches)
    per = {}
    for m in out_matches:
        per[m["league"]] = per.get(m["league"], 0) + 1
    print("\n=== Saved %d games in %d leagues (%d new rows in predictions_log.csv) ===" % (len(out_matches), len(per), added))
    for k_, v in sorted(per.items(), key=lambda kv: -kv[1]):
        print("  %-22s %d" % (k_, v))
    if skipped:
        print("\nSKIPPED (%d), shown so nothing is hidden:" % len(skipped))
        for s in skipped:
            print("  -", s)
    for w in warnings:
        print("WARNING:", w)


if __name__ == "__main__":
    run_automated()
  
