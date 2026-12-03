import os, io, json, time, datetime as dt, urllib.request, urllib.error
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import poisson

# --- THE 22 LEAGUES football-data.co.uk covers (results for training + upcoming fixtures) ---
LEAGUES = {
    "E0": "Premier League", "E1": "Championship", "E2": "League One", "E3": "League Two", "EC": "National League",
    "SC0": "Scottish Premiership", "SC1": "Scottish Championship", "SC2": "Scottish League One", "SC3": "Scottish League Two",
    "D1": "Bundesliga", "D2": "2. Bundesliga", "I1": "Serie A", "I2": "Serie B",
    "SP1": "La Liga", "SP2": "La Liga 2", "F1": "Ligue 1", "F2": "Ligue 2",
    "N1": "Eredivisie", "B1": "Belgian Pro League", "P1": "Primeira Liga", "T1": "Turkish Super Lig", "G1": "Greek Super League",
}

# --- EXTRA leagues: football-data.co.uk keeps one file per league (all seasons) in /new/. No shots data there. ---
EXTRA = {
    "AUT": "Austrian Bundesliga", "SWZ": "Swiss Super League", "DNK": "Danish Superliga", "POL": "Polish Ekstraklasa",
    "ROU": "Romanian Liga 1", "NOR": "Norwegian Eliteserien", "SWE": "Swedish Allsvenskan", "FIN": "Finnish Veikkausliiga",
    "IRL": "Irish Premier Division", "BRA": "Brazil Serie A", "ARG": "Argentina Liga", "MEX": "Mexico Liga MX",
    "USA": "MLS", "JPN": "Japan J1 League",
}
EXTRA_URL = "https://www.football-data.co.uk/new/{c}.csv"
LEAGUES.update(EXTRA)
ACTIVE = list(LEAGUES)

SEASONS_BACK = 4; XI = 0.0019; SHRINK = 2.0; MAX_GOALS = 10
XG_WEIGHT = 0.5     # how much shots-on-target count as goals (league_check picks 0 or 0.5 per league)
FOOTBALL_DATA_API_KEY = os.environ.get("FOOTBALL_DATA_API_KEY", "")   # set as a GitHub secret, never written here
BASE_URL = "https://www.football-data.co.uk/mmz4281/{s}/{c}.csv"
try: HERE = os.path.dirname(os.path.abspath(__file__))
except NameError: HERE = os.getcwd()
DATA_DIR = os.path.join(HERE, "fb_data")
TODAY = pd.Timestamp(dt.date.today())

def get(url, name, max_age_h=None, force=False):
    os.makedirs(DATA_DIR, exist_ok=True)
    path = os.path.join(DATA_DIR, name)
    have = os.path.exists(path)
    fresh = have and (max_age_h is None or (time.time() - os.path.getmtime(path)) < max_age_h * 3600)
    if max_age_h is not None and force: fresh = False
    if not fresh:
        for attempt in range(3):
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
                raw = urllib.request.urlopen(req, timeout=30).read()
                if len(raw) > 200:
                    with open(path, "wb") as f: f.write(raw)
                    have = True
                break
            except urllib.error.HTTPError as e:
                if e.code == 404: break          # that season file does not exist
                time.sleep(2)
            except Exception:
                time.sleep(2)
        else:
            print("  download failed after 3 tries: " + name + (" (using an older saved copy)" if have else ""))
    if have:
        with open(path, "rb") as f: return f.read()
    return None

def parse_csv(raw):
    text = raw.decode("utf-8-sig", errors="replace")
    try: return pd.read_csv(io.StringIO(text), on_bad_lines="skip")
    except: return pd.read_csv(io.StringIO(text), error_bad_lines=False)

def parse_dates(s):
    s = s.astype(str).str.strip()
    d = pd.to_datetime(s, format="%d/%m/%Y", errors="coerce")
    return d.fillna(pd.to_datetime(s, format="%d/%m/%y", errors="coerce"))

def season_codes():
    start = TODAY.year if TODAY.month >= 7 else TODAY.year - 1
    return ["%02d%02d" % (s % 100, (s + 1) % 100) for s in range(start, start - SEASONS_BACK, -1)]

def load_extra(code, force=False):
    """One file per league. Column names are matched loosely because these files differ a little from the main ones."""
    raw = get(EXTRA_URL.format(c=code), "%s_extra.csv" % code, 6, force)
    if raw is None: return None
    df = parse_csv(raw)
    low = {str(c).strip().lower(): c for c in df.columns}
    pick = lambda *names: next((low[n] for n in names if n in low), None)
    cols = [pick("date"), pick("home", "hometeam"), pick("away", "awayteam"), pick("hg", "fthg"), pick("ag", "ftag")]
    if any(c is None for c in cols): return None
    out = pd.DataFrame({"Date": parse_dates(df[cols[0]]), "HomeTeam": df[cols[1]].astype(str).str.strip(),
                        "AwayTeam": df[cols[2]].astype(str).str.strip(),
                        "FTHG": pd.to_numeric(df[cols[3]], errors="coerce"), "FTAG": pd.to_numeric(df[cols[4]], errors="coerce")})
    out["HST"] = np.nan; out["AST"] = np.nan
    out = out.dropna(subset=["Date", "FTHG", "FTAG"])
    out = out[out["Date"] >= TODAY - pd.Timedelta(days=365 * SEASONS_BACK)]
    if out.empty: return None
    out = out.sort_values("Date").reset_index(drop=True)
    out["FTHG"], out["FTAG"] = out["FTHG"].astype(int), out["FTAG"].astype(int)
    return out

def load_results(code, force=False):
    if code in EXTRA: return load_extra(code, force)
    frames = []
    seasons = season_codes()
    base = ["Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG"]
    for i, sc in enumerate(seasons):
        age = 6 if i == 0 else None
        raw = get(BASE_URL.format(s=sc, c=code), "%s_%s.csv" % (code, sc), age, force)
        if raw is None: continue
        df = parse_csv(raw)
        if not all(c in df.columns for c in base): continue
        for c in ("HST", "AST"):
            if c not in df.columns: df[c] = np.nan
        df = df[base + ["HST", "AST"]].copy()
        df["Date"] = parse_dates(df["Date"])
        for c in ["FTHG", "FTAG", "HST", "AST"]: df[c] = pd.to_numeric(df[c], errors="coerce")
        frames.append(df.dropna(subset=base))
    if not frames: return None
    out = pd.concat(frames).sort_values("Date").reset_index(drop=True)
    out["FTHG"], out["FTAG"] = out["FTHG"].astype(int), out["FTAG"].astype(int)
    return out

def clean_name(name):
    for suffix in [" FC", " AFC", " CF", " AC", " SC", " SV", " 04", "1900", "1901", "1907", "1909", "1913", " 07", " 29", " 65"]:
        name = name.replace(suffix, "")
    return name.strip()

def load_fixtures(force=False):
    # Updated API codes for the 10 leagues (Free tier might block E2, D2, SC0)
    api_codes = {"E0": "PL", "E1": "ELC", "E2": "EL1", "SP1": "PD", "D1": "BL1", "D2": "BL2", "N1": "DED", "B1": "BSA", "T1": "TSL", "SC0": "SPL"}
    today_str = TODAY.strftime('%Y-%m-%d')
    end_date_str = (TODAY + pd.Timedelta(days=7)).strftime('%Y-%m-%d')
    all_matches = []
    
    for league_code in ACTIVE:
        comp_code = api_codes.get(league_code)
        if not comp_code: continue
        url = f"https://api.football-data.org/v4/competitions/{comp_code}/matches?dateFrom={today_str}&dateTo={end_date_str}&status=SCHEDULED"
        req = urllib.request.Request(url, headers={'X-Auth-Token': FOOTBALL_DATA_API_KEY})
        try:
            with urllib.request.urlopen(req, timeout=30) as response:
                data = json.loads(response.read().decode())
            for m in data.get('matches', []):
                match_date = pd.to_datetime(m['utcDate']).tz_convert('UTC').tz_localize(None)
                match_time = match_date.strftime('%H:%M')
                h_name = clean_name(m['homeTeam']['name'])
                a_name = clean_name(m['awayTeam']['name'])
                all_matches.append({
                    "Div": league_code, "Date": match_date, "Time": match_time, 
                    "HomeTeam": h_name, "AwayTeam": a_name
                })
        except Exception as e: print(f"API Error {comp_code}: {e}")
        time.sleep(6) # Prevent API Ban

    if not all_matches: return None
    df = pd.DataFrame(all_matches)
    df["Date"] = pd.to_datetime(df["Date"])
    return df.sort_values(["Date", "Time"]).reset_index(drop=True)

def get_team_form(df, team, n=5):
    """Calculates deep form stats (FTS, CS, BTTS) over the last N games"""
    # Filter matches where the team played
    team_df = df[(df['HomeTeam'] == team) | (df['AwayTeam'] == team)].copy()
    team_df = team_df.sort_values('Date', ascending=False).head(n)
    
    if len(team_df) == 0: return {"fts": 0, "cs": 0, "btts": 0}
    
    fts, cs, btts = 0, 0, 0
    for _, row in team_df.iterrows():
        is_home = row['HomeTeam'] == team
        scored = row['FTHG'] if is_home else row['FTAG']
        conceded = row['FTAG'] if is_home else row['FTHG']
        
        if scored == 0: fts += 1
        if conceded == 0: cs += 1
        if scored > 0 and conceded > 0: btts += 1
        
    return {
        "fts": round((fts / len(team_df)) * 100, 1),
        "cs": round((cs / len(team_df)) * 100, 1),
        "btts": round((btts / len(team_df)) * 100, 1)
    }

def fit_league(df):
    teams = sorted(set(df.HomeTeam) | set(df.AwayTeam))
    idx = {t: i for i, t in enumerate(teams)}
    n = len(teams)
    hi, ai = df.HomeTeam.map(idx).to_numpy(), df.AwayTeam.map(idx).to_numpy()
    x, y = df.FTHG.to_numpy(), df.FTAG.to_numpy()
    hst, ast = df.HST.to_numpy(dtype=float), df.AST.to_numpy(dtype=float)
    ok = ~(np.isnan(hst) | np.isnan(ast))
    conv = float((x[ok].sum() + y[ok].sum()) / max(1.0, hst[ok].sum() + ast[ok].sum())) if ok.sum() >= 100 else None
    wgt = XG_WEIGHT if conv else 0.0            # no shots data -> goals only
    y_h, y_a = x.astype(float), y.astype(float)
    if conv:
        y_h = np.where(ok, x * (1 - wgt) + np.nan_to_num(hst) * conv * wgt, x)
        y_a = np.where(ok, y * (1 - wgt) + np.nan_to_num(ast) * conv * wgt, y)
    w = np.exp(-XI * np.clip((TODAY - df.Date).dt.days.to_numpy(), 0, None))
    m00, m01, m10, m11 = (x == 0) & (y == 0), (x == 0) & (y == 1), (x == 1) & (y == 0), (x == 1) & (y == 1)

    def nll(p):
        att, dfn = p[:n] - p[:n].mean(), p[n:2 * n] - p[n:2 * n].mean()
        c0, gam, rho = p[2 * n], p[2 * n + 1], p[2 * n + 2]
        lam = np.exp(c0 + att[hi] + dfn[ai] + gam)
        mu = np.exp(c0 + att[ai] + dfn[hi])
        tau = np.ones_like(lam)
        tau[m00], tau[m01], tau[m10], tau[m11] = 1 - lam[m00] * mu[m00] * rho, 1 + lam[m01] * rho, 1 + mu[m10] * rho, 1 - rho
        ll = y_h * np.log(lam) - lam + y_a * np.log(mu) - mu + np.log(np.maximum(tau, 1e-9))
        return -(w * ll).sum() + SHRINK * ((att ** 2).sum() + (dfn ** 2).sum())

    x0 = np.zeros(2 * n + 3)
    x0[2 * n], x0[2 * n + 1], x0[2 * n + 2] = 0.2, 0.25, -0.05
    bounds = [(-3, 3)] * (2 * n) + [(-1, 1.5), (-1, 1), (-0.3, 0.3)]
    res = minimize(nll, x0, method="L-BFGS-B", bounds=bounds, options={"maxiter": 500})
    p = res.x
    
    # Calculate form for all teams in this league
    form_data = {team: get_team_form(df, team) for team in teams}
    recent_df = df[df.Date >= TODAY - pd.Timedelta(days=400)]
    counts = pd.concat([df.HomeTeam, df.AwayTeam]).value_counts().to_dict()
    recent = pd.concat([recent_df.HomeTeam, recent_df.AwayTeam]).value_counts().to_dict()
    
    return {"teams": teams, "idx": idx, "att": p[:n] - p[:n].mean(), "dfn": p[n:2 * n] - p[n:2 * n].mean(), "c0": p[2 * n], "gam": p[2 * n + 1], "rho": p[2 * n + 2], "n_matches": len(df), "form": form_data, "counts": counts, "recent": recent, "conv": conv, "xg_weight": wgt}

def analyse(model, home, away):
    i, j = model["idx"][home], model["idx"][away]
    lam = np.exp(model["c0"] + model["att"][i] + model["dfn"][j] + model["gam"])
    mu = np.exp(model["c0"] + model["att"][j] + model["dfn"][i])
    g = np.arange(MAX_GOALS + 1)
    P = np.outer(poisson.pmf(g, lam), poisson.pmf(g, mu))
    P[0, 0] *= 1 - lam * mu * model["rho"]; P[0, 1] *= 1 + lam * model["rho"]
    P[1, 0] *= 1 + mu * model["rho"]; P[1, 1] *= 1 - model["rho"]
    P = P / P.sum()
    H, A = np.meshgrid(g, g, indexing="ij")
    tot, margin = H + A, H - A
    dh, da = P.sum(axis=1), P.sum(axis=0)
    
    S = {}
    S["Result"] = {"Home Win": P[margin > 0].sum(), "Draw": P[margin == 0].sum(), "Away Win": P[margin < 0].sum()}
    S["Total Goals"] = {f"Over {l}": P[tot > l].sum() for l in [0.5, 1.5, 2.5, 3.5]}
    S["Team Goals"] = {f"{home} Over 0.5": dh[1:].sum(), f"{home} Over 1.5": dh[2:].sum(), f"{away} Over 0.5": da[1:].sum(), f"{away} Over 1.5": da[2:].sum()}
    S["BTTS"] = {"Yes": P[(H > 0) & (A > 0)].sum(), "No": P[(H == 0) | (A == 0)].sum()}
    flat = sorted(((P[i, j], f"{i}-{j}") for i in range(4) for j in range(4)), reverse=True)[:4]
    S["Correct Score"] = {lab: p for p, lab in flat}
    
    return {
        "home": home, "away": away, "xg_h": float(lam), "xg_a": float(mu), 
        "sections": {t: {l: float(v) for l, v in d.items()} for t, d in S.items()},
        "form_h": model["form"].get(home, {}),
        "form_a": model["form"].get(away, {})
    }

def build_all(force=False):
    models = {}
    for code in ACTIVE:
        print(f"Loading {LEAGUES.get(code, code)}...")
        df = load_results(code, force)
        if df is None or len(df) < 100: continue
        models[code] = fit_league(df)
    return models
    
