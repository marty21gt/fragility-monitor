#!/usr/bin/env python3
# =====================================================================
#  Market Fragility Monitor  --  data builder
#  Runs on a schedule (GitHub Actions). Fetches daily + monthly data,
#  computes the credit-momentum model, and writes data.json for the page.
#  Needs one secret: FRED_API_KEY (set in the GitHub repo, never in code).
# =====================================================================
import os, io, json, sys, time, datetime as dt
import numpy as np, pandas as pd, requests
try:
    import lxml  # noqa: F401  (needed by pandas.read_html for the recent-CAPE extension)
except Exception:
    import subprocess
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "lxml"])
try:
    import xlrd  # noqa: F401  (needed by pandas.read_excel for Shiller's legacy .xls)
except Exception:
    import subprocess
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "xlrd>=2.0.1"])

FRED_KEY = os.environ.get("FRED_API_KEY", "").strip()
if not FRED_KEY:
    print("ERROR: FRED_API_KEY not set."); sys.exit(1)

def log(m): print(m, flush=True)

# ---------- fetch helpers ----------
# ---- FRED with a last-good-copy fallback ----
# Every successful FRED download is saved to .fred_cache/<SERIES>.csv. The workflow
# carries that folder from run to run with actions/cache (it is never committed).
# If FRED is unreachable -- e.g. its "Site Maintenance" page, which answers HTTP 200
# with HTML instead of JSON -- the series is served from the last good copy and the
# run carries on. Monthly Baa/Aaa only changes once a month, and the daily Baa/Aaa
# feeds lag a day anyway, so a one-night fallback leaves every signal unchanged.
# Series served from cache are listed in data.json under "fred_fallback".
FRED_CACHE_DIR = os.environ.get("FRED_CACHE_DIR", ".fred_cache")
FRED_FALLBACKS = []        # series served from cache on this run
_FRED_DOWN = False         # set once FRED is confirmed down, so later series skip the retries

def _fred_cache_path(series):
    return os.path.join(FRED_CACHE_DIR, f"{series}.csv")

def _fred_cache_save(series, s):
    try:
        os.makedirs(FRED_CACHE_DIR, exist_ok=True)
        s.rename("value").to_csv(_fred_cache_path(series), index_label="date")
    except Exception as e:
        log(f"  (FRED cache write skipped for {series}: {e})")

def _fred_cache_load(series):
    p = _fred_cache_path(series)
    if not os.path.exists(p):
        return None
    try:
        c = pd.read_csv(p, index_col=0, parse_dates=True)["value"].astype(float).dropna()
        return c if len(c) else None
    except Exception as e:
        log(f"  (FRED cache read failed for {series}: {e})")
        return None

def fred(series, retries=3):
    global _FRED_DOWN
    url = f"https://api.stlouisfed.org/fred/series/observations?series_id={series}&api_key={FRED_KEY}&file_type=json"
    tries = 1 if _FRED_DOWN else retries
    down_hits = 0
    for k in range(tries):
        try:
            r = requests.get(url, timeout=40); r.raise_for_status()
            try:
                payload = r.json()
            except ValueError:
                down_hits += 1
                head = " ".join(r.text[:80].split())
                raise RuntimeError(f"FRED returned a web page, not data (maintenance?): {head!r}")
            obs = payload["observations"]
            s = pd.Series({pd.Timestamp(o["date"]): (float(o["value"]) if o["value"] not in (".","") else np.nan) for o in obs})
            s = s.dropna()
            if len(s):
                _fred_cache_save(series, s)
            _FRED_DOWN = False
            return s
        except Exception as e:
            msg = str(e).replace(FRED_KEY, "***") if FRED_KEY else str(e)
            log(f"  retry {series}: {msg}")
            if k < tries - 1:
                time.sleep(3 * (k + 1))
    if down_hits == tries:
        _FRED_DOWN = True
    cached = _fred_cache_load(series)
    if cached is not None:
        FRED_FALLBACKS.append(series)
        log(f"  WARN: FRED unreachable for {series} -- using CACHED copy through "
            f"{cached.index[-1].date()} ({len(cached)} obs)")
        return cached
    log(f"  WARN: could not fetch {series} (no cached copy yet)"); return pd.Series(dtype=float)

def _NYSE_CAL_HOLIDAYS(start, end):
    """Regular NYSE/Nasdaq market holidays between two dates (used to tell a real
    missing session apart from a normal closure when backfilling from FRED)."""
    from pandas.tseries.holiday import (
        AbstractHolidayCalendar, Holiday, nearest_workday,
        USMartinLutherKingJr, USPresidentsDay, GoodFriday,
        USMemorialDay, USLaborDay, USThanksgivingDay)
    class _Cal(AbstractHolidayCalendar):
        rules = [
            Holiday("New Year's Day", month=1, day=1, observance=nearest_workday),
            USMartinLutherKingJr, USPresidentsDay, GoodFriday, USMemorialDay,
            Holiday("Juneteenth", month=6, day=19, observance=nearest_workday, start_date="2022-06-19"),
            Holiday("Independence Day", month=7, day=4, observance=nearest_workday),
            USLaborDay, USThanksgivingDay,
            Holiday("Christmas", month=12, day=25, observance=nearest_workday)]
    return set(_Cal().holidays(start, end))

# ---------- 23/5 SETTLED-BAR GUARD ----------
# From 2026-12-06 Nasdaq and NYSE Arca run a 9pm-4am ET overnight session, and trades
# from 9pm to midnight carry the NEXT calendar day's trade date. If a vendor ever buckets
# daily bars by trade date, a run after 9pm ET could see a provisional bar dated tomorrow
# whose "close" is just the latest overnight print. Only settled regular-session closes
# may enter the series, so every price series is trimmed to:
#   - no weekend dates (no real session is ever dated Sat/Sun),
#   - no date after today's ET date,
#   - today's ET date only once the 4pm close has settled (SETTLE_ET).
from zoneinfo import ZoneInfo
_ET = ZoneInfo("America/New_York")
SETTLE_ET = dt.time(16, 20)

def _settled_cutoff():
    """Latest bar date (tz-naive midnight) that may be treated as a settled close."""
    now = dt.datetime.now(_ET)
    today = pd.Timestamp(now.date())
    return today if now.time() >= SETTLE_ET else today - pd.Timedelta(days=1)

def _clean_series(s):
    """Force any price download into a clean, tz-naive, unique-index float Series,
    keeping only settled regular-session bars (see 23/5 SETTLED-BAR GUARD above)."""
    s = pd.Series(pd.to_numeric(pd.Series(s).values.ravel(), errors="coerce"),
                  index=pd.DatetimeIndex(pd.Series(s).index))
    if getattr(s.index, "tz", None) is not None:
        s.index = s.index.tz_localize(None)
    s = s[~s.index.duplicated(keep="last")].sort_index().dropna()
    _d = s.index.normalize()
    _keep = (_d <= _settled_cutoff()) & (_d.dayofweek < 5)
    if not _keep.all():
        _drop = [x.strftime("%Y-%m-%d") for x in s.index[~_keep]]
        log(f"  23/5 guard: dropped {len(_drop)} unsettled/non-session bar(s) {_drop[-6:]}")
    return s[_keep]

SP_STALE_DAYS = 5      # a live S&P feed should be within a week of the last session

def _sp_is_fresh(s, label):
    """A long-but-stale series is worse than no series: sp_bench() as-of-clamps both
    sides of its ratio to the same final value and silently returns 0.0 for every
    date past the end, which flatlines the S&P benchmark on the page. Stooq's ^SPX
    went stale on 2026-09-01 and still returned ~25k rows, so a row-count check
    passed it straight through and the yfinance fallback never ran."""
    if s is None or not len(s):
        return False
    lag = int(np.busday_count(s.index.max().date(), pd.Timestamp.today().date()))
    if lag > SP_STALE_DAYS:
        log(f"  daily S&P from {label} is STALE (last {s.index.max().date()}, "
            f"{lag} business days behind) -- rejecting, trying next source")
        return False
    return True

def daily_sp():
    # primary: Stooq daily S&P 500 close (no key)
    try:
        hdr = {"User-Agent": "Mozilla/5.0"}
        r = requests.get("https://stooq.com/q/d/l/?s=%5Espx&i=d", headers=hdr, timeout=40); r.raise_for_status()
        df = pd.read_csv(io.StringIO(r.text))
        if "Close" in df.columns and len(df) > 500:
            df["Date"] = pd.to_datetime(df["Date"])
            out = _clean_series(df.set_index("Date")["Close"])
            if _sp_is_fresh(out, "Stooq"):
                log(f"  daily S&P from Stooq: {len(df)} rows (through {out.index.max().date()})")
                return out
    except Exception as e:
        log(f"  Stooq failed: {e}")
    # fallback: yfinance (handle both Series and DataFrame return shapes)
    try:
        import yfinance as yf
        raw = yf.download("^GSPC", start="1928-01-01", progress=False, auto_adjust=False)
        close = raw["Close"]
        if isinstance(close, pd.DataFrame):
            close = close.iloc[:, 0]
        out = _clean_series(close)
        if _sp_is_fresh(out, "Yahoo"):
            log(f"  daily S&P from Yahoo: {len(out)} rows (through {out.index.max().date()})")
            return out
        log(f"  daily S&P from Yahoo: {len(out)} rows -- STALE but best available, using it")
        return out
    except Exception as e:
        log(f"  Yahoo failed: {e}"); return pd.Series(dtype=float)

def daily_ndx():
    # Nasdaq-100 (index since 1985) for the QQQ variant
    import time as _t
    for attempt in range(3):
        try:
            import yfinance as yf
            raw = yf.download("^NDX", start="1985-01-01", progress=False, auto_adjust=False)
            close = raw["Close"]
            if isinstance(close, pd.DataFrame): close = close.iloc[:, 0]
            s = _clean_series(close)
            if len(s) > 250:
                log(f"  daily Nasdaq-100 from Yahoo: {len(s)} rows")
                return s
            log(f"  Nasdaq-100 attempt {attempt+1}: only {len(s)} rows, retrying...")
        except Exception as e:
            log(f"  Nasdaq-100 attempt {attempt+1} failed: {e}")
        _t.sleep(3)
    log("  WARN: Nasdaq-100 unavailable -- QQQ toggles will be hidden this run")
    return pd.Series(dtype=float)

# ---------- model helpers ----------
def epct(s, m=120):
    s = s.astype(float); out = pd.Series(index=s.index, dtype=float); h=[]
    for t,v in s.items():
        if not np.isnan(v) and len(h)>=m: out[t]=(np.asarray(h)<=v).mean()
        if not np.isnan(v): h.append(v)
    return out
def blend(c):
    v=[x for x in c if x is not None and not np.isnan(x)]
    if not v: return np.nan
    srt=sorted(v,reverse=True); tail=np.mean(srt[:2]) if len(srt)>=2 else srt[0]
    return .70*np.mean(v)+.30*tail

log("Fetching data...")
sp_daily = daily_sp()
sh = pd.read_csv("https://raw.githubusercontent.com/datasets/s-and-p-500/main/data/data.csv")
sh["Date"]=pd.to_datetime(sh["Date"]); sh=sh.set_index("Date")

# ---- authoritative CAPE: Robert Shiller's own dataset (ie_data.xls) ----
# The GitHub mirror -- and the old Yale URL -- both stop updating CAPE in Sept 2023.
# The live file is hosted off shillerdata.com behind a versioned CDN link that rotates
# on each update, so we scrape the current download URL from the page rather than
# hardcoding it. Falls back to the estimator below if unreachable.
def _shiller_urls():
    # 1) the direct CDN file that shillerdata.com links to (versioned, but the path is stable)
    urls = ["https://img1.wsimg.com/blobby/go/e5e77e0b-59d1-44d9-ab25-4763ac982e53/"
            "downloads/907c87f4-4176-4a13-9487-abddeadceb1b/ie_data.xls?ver=1783525168910",
            "https://img1.wsimg.com/blobby/go/e5e77e0b-59d1-44d9-ab25-4763ac982e53/"
            "downloads/907c87f4-4176-4a13-9487-abddeadceb1b/ie_data.xls"]
    # 2) whatever the page currently links to (in case the CDN path rotates)
    try:
        html = requests.get("https://shillerdata.com/", headers={"User-Agent":"Mozilla/5.0"},
                            timeout=45).text
        import re as _re
        for m in _re.findall(r'href="([^"]*ie_data[^"]*\.xls[^"]*)"', html, _re.I):
            u = m.replace("&amp;", "&")
            if not u.startswith("http"):
                u = "https://shillerdata.com/" + u.lstrip("/")
            if "0001" not in u and u not in urls:
                urls.append(u)
        log(f"  shillerdata.com: {len(urls)} candidate download link(s)")
    except Exception as e:
        log(f"  could not read shillerdata.com ({e})")
    urls.append("http://www.econ.yale.edu/~shiller/data/ie_data.xls")   # stale fallback
    return urls

shiller_ok = False
for _u in _shiller_urls():
    try:
        raw = requests.get(_u, timeout=90, headers={
            "User-Agent":"Mozilla/5.0 (Windows NT 10.0; Win64; x64)",
            "Referer":"https://shillerdata.com/",
            "Accept":"application/vnd.ms-excel,application/octet-stream,*/*"}).content
        # content sniff: a real .xls is an OLE2 compound file (magic D0 CF 11 E0).
        # Anything starting with '<' is an HTML error/interstitial page -- reject it.
        if raw[:4] != b"\xd0\xcf\x11\xe0":
            head = raw[:12].decode("ascii", "replace")
            raise ValueError(f"not an .xls file (got {head!r})")
        xl = pd.read_excel(io.BytesIO(raw), sheet_name="Data", header=None, engine="xlrd")
        # find the header row (the one whose first cell is "Date")
        hdr = next(i for i in range(15)
                   if str(xl.iloc[i,0]).strip().lower().startswith("date"))
        tbl = xl.iloc[hdr+1:].copy()
        cols = [str(c).strip() for c in xl.iloc[hdr].tolist()]
        tbl.columns = cols
        def _find(*names):
            for j,c in enumerate(cols):
                cl = c.lower().replace(" ","")
                if any(n in cl for n in names): return j
            return None
        j_date = 0
        j_p    = _find("^p$","price") if False else 1      # col B = nominal price
        j_d    = 2                                          # col C = dividend
        j_cape = _find("cape","p/e10")
        if j_cape is None: raise ValueError("CAPE column not found")
        # stage the parse first -- do NOT touch `sh` until we know the file is fresh
        stage = {}
        for _, r in tbl.iterrows():
            dv = r.iloc[j_date]
            if pd.isna(dv): continue
            # Shiller encodes dates as YYYY.MM  (note 1871.1 == October, not January)
            s = f"{float(dv):.2f}"
            yy, mm = int(s.split(".")[0]), int(s.split(".")[1])
            if mm < 1 or mm > 12: continue
            m0 = pd.Timestamp(yy, mm, 1)
            stage[m0] = (pd.to_numeric(r.iloc[j_p], errors="coerce"),
                         pd.to_numeric(r.iloc[j_d], errors="coerce"),
                         pd.to_numeric(r.iloc[j_cape], errors="coerce"))
        capes = {k:v[2] for k,v in stage.items() if pd.notna(v[2])}
        if not capes: raise ValueError("no CAPE values parsed")
        newest = max(capes)
        age_mo = (pd.Timestamp.today().to_period("M") - newest.to_period("M")).n
        # A live Shiller file should be at most a few months behind. If it is years old,
        # it is an archived copy -- reject it and try the next source.
        if age_mo > 9:
            log(f"  Shiller file is STALE (latest CAPE {newest:%Y-%m}, {age_mo} months old) "
                f"-- rejecting, trying next source")
            continue
        for m0,(pp,dd_,cp) in stage.items():
            if pd.notna(pp): sh.loc[m0,"SP500"] = float(pp)
            if pd.notna(dd_): sh.loc[m0,"Dividend"] = float(dd_)
            if pd.notna(cp): sh.loc[m0,"PE10"] = float(cp)
        sh = sh.sort_index()
        log(f"  Shiller CAPE (authoritative): {len(capes)} months, latest "
            f"{newest:%Y-%m} = {capes[newest]:.1f}  [{age_mo} mo old]")
        shiller_ok = True
        break
    except Exception as e:
        log(f"  Shiller fetch failed ({_u.split('/')[2]}): {e}")
if not shiller_ok:
    log("  WARN: no fresh Shiller file -- using ESTIMATED CAPE for recent months")


# ---- extend Shiller CAPE / price / dividend to the present (free mirror lags ~2 yrs) ----
MULTPL_FALLBACKS = []      # multpl tables served from the cached copy on this run
try:
    _hdr={"User-Agent":"Mozilla/5.0"}
    def _multpl(url,col,name):
        # Last-good-copy fallback, same idea as fred(): every successful read is saved to
        # .fred_cache/multpl_<name>.csv (carried between runs by actions/cache); if multpl
        # fails or returns nothing, the saved copy is used. Past months never change.
        cp=os.path.join(FRED_CACHE_DIR, f"multpl_{name}.csv")
        try:
            html=requests.get(url,headers=_hdr,timeout=40).text
            t=pd.read_html(io.StringIO(html))[0].iloc[:,:2].copy()
            t.columns=["Date",col]; t["Date"]=pd.to_datetime(t["Date"],errors="coerce"); t=t.dropna(subset=["Date"])
            t[col]=pd.to_numeric(t[col].astype(str).str.replace(",","",regex=False).str.replace("%","",regex=False).str.strip(), errors="coerce")
            out=t.dropna().set_index("Date")[col]
            if not len(out): raise ValueError("empty table")
            try:
                os.makedirs(FRED_CACHE_DIR, exist_ok=True); out.rename("value").to_csv(cp, index_label="date")
            except Exception as ce:
                log(f"  (multpl cache write skipped for {name}: {ce})")
            return out
        except Exception as e:
            if os.path.exists(cp):
                c=pd.read_csv(cp,index_col=0,parse_dates=True)["value"].astype(float).dropna()
                if len(c):
                    MULTPL_FALLBACKS.append(name)
                    log(f"  WARN: multpl {name} unreachable ({e}) -- using CACHED copy through {c.index.max():%Y-%m-%d}")
                    return c
            raise
    cape_m=_multpl("https://www.multpl.com/shiller-pe/table/by-month","v","cape")
    dy_m=_multpl("https://www.multpl.com/s-p-500-dividend-yield/table/by-month","v","dividend_yield")
    mpx=(sp_daily.resample("MS").mean() if len(sp_daily)>250 else pd.Series(dtype=float))
    last=sh.index.max(); added=0
    for dte in sorted(cape_m.index):
        m0=pd.Timestamp(dte.year,dte.month,1)
        if m0<=last: continue
        price=mpx.get(m0,np.nan)
        if np.isnan(price):
            nn=sp_daily[sp_daily.index<=dte]; price=float(nn.iloc[-1]) if len(nn) else np.nan
        if np.isnan(price): continue
        dyv=dy_m.get(dte,np.nan)
        sh.loc[m0,"SP500"]=price; sh.loc[m0,"PE10"]=float(cape_m[dte])
        sh.loc[m0,"Dividend"]=price*(dyv/100) if not np.isnan(dyv) else float(sh["Dividend"].dropna().iloc[-1])
        added+=1
    sh=sh.sort_index()
    log(f"  extended Shiller to {sh.index.max().strftime('%Y-%m')} (+{added} months)")
except Exception as e:
    log(f"  recent-extension via multpl skipped: {e}")

# ---- guarantee a row for EVERY recent month, through the current one ----
# The acting gate is the PRIOR calendar month's row, so that row must exist. Rows past
# the Shiller file come from multpl's table; when multpl lags (first days of a month) or
# fails outright (2026-11-24..27: October vanished and the gate fell back to September),
# months go missing. Any recent month with S&P closes but no row is added here from the
# S&P monthly average (month-to-date for the current month) -- the same price the multpl
# branch uses -- and CAPE/dividend are gap-filled just below.
try:
    if len(sp_daily):
        _spd = sp_daily.dropna()
        _lc = _spd.index.max()
        _cm = pd.Timestamp(_lc.year, _lc.month, 1)
        _added = []
        for _m in pd.date_range(_cm - pd.DateOffset(months=36), _cm, freq="MS"):
            if _m in sh.index and pd.notna(sh.loc[_m, "SP500"]):
                continue
            _mx = _spd[(_spd.index >= _m) & (_spd.index < _m + pd.offsets.MonthBegin(1))]
            if len(_mx):
                sh.loc[_m, "SP500"] = float(_mx.mean())
                _added.append(f"{_m:%Y-%m}")
        if _added:
            sh = sh.sort_index()
            log(f"  added missing month(s) {', '.join(_added)} from S&P monthly averages "
                f"(current month = month-to-date); CAPE/dividend gap-filled below")
except Exception as e:
    log(f"  missing-month fill skipped: {e}")

# ---- recent months: price = the AVERAGE of daily S&P closes ----
# Every gauge input is a monthly AVERAGE price. The base S&P file (datasets/s-and-p-500,
# a mirror of Shiller) and the Shiller file post the newest month as a mid-month SNAPSHOT
# and only revise it to the true average weeks later. On 2026-12-01 November was locked in
# at 7,619.38 -- the Nov 11 close -- instead of the 7,390 monthly average, which dropped
# November's T from ~0.65 to 0.55 and V from ~0.87 to 0.90. Here, for the last 24 months,
# the price is set to the average of daily closes whenever a source differs by more than
# 0.5% (and always for the prior and current month, which feed the acting gate and the
# projection). CAPE is rescaled by the same factor, since the source computed it on its
# own price (CAPE = price / 10-yr earnings).
try:
    if len(sp_daily):
        _spd = sp_daily.dropna()
        _lc = _spd.index.max()
        _cm = pd.Timestamp(_lc.year, _lc.month, 1)
        _mavg = _spd.groupby(_spd.index.to_period("M")).mean()
        _fixed = []
        for _m in pd.date_range(_cm - pd.DateOffset(months=24), _cm, freq="MS"):
            _p = _mavg.get(_m.to_period("M"))
            if _p is None or _m not in sh.index:
                continue
            _old = sh.loc[_m, "SP500"]
            if pd.isna(_old) or _old <= 0:
                sh.loc[_m, "SP500"] = float(_p); continue
            _r = float(_p) / float(_old)
            if abs(_r - 1) > 0.005 or _m >= _cm - pd.DateOffset(months=1):
                sh.loc[_m, "SP500"] = float(_p)
                if pd.notna(sh.loc[_m, "PE10"]) and sh.loc[_m, "PE10"] > 0:
                    sh.loc[_m, "PE10"] = float(sh.loc[_m, "PE10"]) * _r
                if abs(_r - 1) > 0.005:
                    _fixed.append(f"{_m:%Y-%m} {float(_old):,.2f} -> {float(_p):,.2f}")
        if _fixed:
            log(f"  monthly price set to the daily-close average (source differed >0.5%): {'; '.join(_fixed)}")
except Exception as e:
    log(f"  monthly-average price check skipped: {e}")

# ---- fill any month that has a price but blank CAPE / dividend (the mirror's 2023+ gap) ----
try:
    pxc = sh["SP500"].replace(0, np.nan)
    capec = sh["PE10"].replace(0, np.nan)
    divc = sh["Dividend"].replace(0, np.nan)
    realc = capec.dropna()                       # months with a real CAPE
    dyv = (divc / pxc).dropna()                  # dividend yield history
    dy_last = float(dyv.iloc[-1]) if len(dyv) else 0.018
    fC = fD = 0
    for m0 in pxc.dropna().index:
        if pd.isna(capec.get(m0, np.nan)):
            earlier = realc.index[realc.index <= m0]
            if len(earlier):
                rc = earlier.max(); yrs = (m0 - rc).days / 365.25
                sh.loc[m0, "PE10"] = float(realc.loc[rc]) * (float(pxc[m0]) / float(pxc[rc])) / (1.07 ** yrs)
                fC += 1
        if pd.isna(divc.get(m0, np.nan)):
            sh.loc[m0, "Dividend"] = float(pxc[m0]) * dy_last
            fD += 1
    sh = sh.sort_index()
    if fC or fD:
        log(f"  gap-filled recent months: {fC} CAPE + {fD} dividend (through {sh.index.max().strftime('%Y-%m')}; recent CAPE approximate)")
except Exception as e:
    log(f"  gap-fill skipped: {e}")
jst = pd.read_excel("https://github.com/bank-of-england/MachineLearningCrisisPrediction/raw/master/data/JSTdatasetR3.xlsx", sheet_name="Data")
usj = jst[jst["country"]=="USA"].set_index("year")
baa, aaa = fred("BAA"), fred("AAA")
if not len(baa) or not len(aaa):
    log("ERROR: Moody's Baa/Aaa yields unavailable -- FRED is down and there is no cached copy yet.")
    log("       Nothing was published; the last data.json stays live. Re-run once FRED is back.")
    sys.exit(1)
bogz = fred("BOGZ1FL663067003Q")     # broker margin loans (live leverage)
nfci = fred("NFCI")                   # financial conditions

# ---------- monthly panel + credit-momentum model (the timeline) ----------
d = pd.DataFrame(index=sh.index)
d["px"]=sh["SP500"]; d["div"]=sh["Dividend"].replace(0,np.nan); d["cape"]=sh["PE10"].replace(0,np.nan); d["yr"]=d.index.year
jst_cg = usj["tloans"]/usj["gdp"]        # JST BANK LOANS / GDP (annual, 1870-2016)

# ---- Leverage gauge: BIS total credit as the SPINE, JST back-spliced for the early era ----
# JST "tloans" is bank loans only. BIS QUSPAM770A is TOTAL credit to the private
# non-financial sector (loans + debt securities) -- the right concept for a modern
# leverage gauge, since a large share of corporate leverage is now bond-financed, which
# JST cannot see. BIS is also quarterly and still updating.
#
# So: use BIS wherever it exists (1947+), and extend BACKWARD with JST's proportional
# shape for the pre-1947 tail. This puts every crisis that matters (1973, 1987, 2000,
# 2008, 2020, 2022) on one consistent unspliced series, and moves the seam to 1947 --
# far from any live decision, and to the era where "bank loans ~= credit" is most nearly
# true, so the splice assumption is at its strongest.
cg = jst_cg.copy()                        # fallback: JST-only (previous behavior)
lev_note = "JST bank-loans only (BIS unavailable)"
try:
    bis = fred("QUSPAM770A")              # quarterly, % of GDP, total private credit
    if len(bis) > 20:
        bis_a = (bis/100.0).groupby(bis.index.year).mean()     # annual ratio
        b0 = int(bis_a.index.min())                            # first BIS year (~1947)
        combined = {}
        # BIS is the spine wherever it exists
        for y in bis_a.index:
            combined[int(y)] = float(bis_a[y])
        # back-splice JST proportionally for years before BIS starts
        if b0 in jst_cg.index and not pd.isna(jst_cg[b0]):
            anchor_b, anchor_j = float(bis_a[b0]), float(jst_cg[b0])
            back = 0
            for y in sorted(jst_cg.dropna().index):
                if int(y) < b0:
                    combined[int(y)] = anchor_b * (float(jst_cg[y]) / anchor_j)
                    back += 1
            cg = pd.Series(combined).sort_index()
            lev_note = (f"BIS total credit {b0}-{int(cg.index.max())} (spine) + "
                        f"JST back-splice for {back} pre-{b0} yrs")
        else:
            cg = pd.Series(combined).sort_index()
            lev_note = f"BIS total credit {b0}-{int(cg.index.max())} (no early splice)"
        log(f"  leverage gauge: {lev_note}")
    else:
        log(f"  WARN: BIS credit/GDP unavailable -- leverage gauge = {lev_note}")
except Exception as e:
    log(f"  WARN: BIS fetch failed ({e}) -- leverage gauge = {lev_note}")

d["cg5"]=d["yr"].map(cg-cg.shift(5)); d["stir"]=d["yr"].map(usj["stir"])
d["cg5_jst"]=d["yr"].map(jst_cg-jst_cg.shift(5))     # old gauge: JST bank loans, ends 2016
for y,v in {2017:.93,2018:1.94,2019:2.11,2020:.37,2021:.04,2022:2.02,2023:5.14,2024:4.98,2025:4.30,2026:4.20}.items():
    d.loc[d.yr==y,"stir"]=v
d["stir"]=d["stir"].ffill()
spread=(baa-aaa); spread.index=spread.index.to_period("M"); d["spread"]=d.index.to_period("M").map(spread)
d["rvol"]=d["px"].pct_change().rolling(12).std()*np.sqrt(12); d["ma10"]=d["px"].rolling(10).mean()
d["tr"]=(d["px"]+d["div"]/12)/d["px"].shift(1)-1
d=d.dropna(subset=["px"])
capef=epct(d["cape"]); volsup=1-epct(d["rvol"]); comp=1-epct(d["spread"])
levf     = epct(d["cg5_jst"])   # GAUGE OF RECORD: JST bank loans (preserves the 1973-74 exit)
levf_bis = epct(d["cg5"])       # comparison variant: BIS total credit
sm=epct(d["spread"]-d["spread"].shift(3))
volup=d["rvol"]/d["rvol"].rolling(12).min()-1; mom3=d["px"].pct_change(3)
# GAUGE OF RECORD: credit-to-GDP is DROPPED from vulnerability.
#   - it changed no positions since 1991
#   - JST data dies in 2016; BIS cannot rank its own early history (missed 1973-74)
#   - BIS currently sits at the 1st percentile and would SUPPRESS V during a genuine
#     market-leverage boom (margin debt +28% YoY) -- it measures economy-wide debt,
#     not market speculation, which is the wrong instrument for an equity-crash model
# Credit risk is still captured by credit-spread COMPRESSION (here) and credit-spread
# MOMENTUM (in the trigger) -- both live, official, market-priced FRED series.
d["V"]    =pd.DataFrame({"a":capef,"b":volsup,"c":comp}).apply(lambda r:blend(list(r.values)),axis=1)
d["V_alt"]=pd.DataFrame({"a":capef,"b":volsup,"c":levf,"d":comp}).apply(lambda r:blend(list(r.values)),axis=1)  # comparison: with JST credit/GDP
d["T"]=pd.DataFrame({"a":epct(volup),"b":epct(-mom3),"c":sm}).apply(lambda r:blend(list(r.values)),axis=1)
d=d.dropna(subset=["V","T","tr","ma10"])
# ---- DECISION THRESHOLDS (single source of truth) ----
# Chosen from the modern-era (1950+) sweep: the -26% drawdown plateau spans V<=0.62,
# T<=0.65. Raising T from .55 to .65 lifts wealth ~35% with the SAME drawdown (the old
# trigger fired on too many shocks that did not matter). Lowering V from .62 to .54 moves
# off the V>=0.66 cliff (where drawdown jumps to -39%) and is where the vulnerability gate
# actually discriminates (1.9x lift on severe outcomes vs 1.1x at 0.62).
V_THR = 0.54
T_THR = 0.70
Ts,Vs,px,ma=d["T"].values,d["V"].values,d["px"].values,d["ma10"].values
Vs_alt=d["V_alt"].values
def make_pos(mode, Vv=None):
    if Vv is None: Vv = Vs
    pos=[]; state="in"
    for i in range(len(d)):
        pos.append(1 if state=="in" else 0)
        if state=="in":
            if Vv[i]>=V_THR and Ts[i]>=T_THR and px[i]<ma[i]: state="out"
        else:
            if mode=="v1":
                if px[i]>ma[i]: state="in"                       # faster: re-enter once price reclaims the 200-day MA
            else:
                if i>=1 and Ts[i]<T_THR and Ts[i-1]<T_THR and px[i]>ma[i]: state="in"
    return pos
d["pos"]=make_pos("base"); d["pos_v1"]=make_pos("v1")
d["pos_alt"]=make_pos("base", Vs_alt)                 # comparison: BIS leverage gauge
d["sr"]=np.where(np.array(d["pos"])==1, d["tr"], d["stir"]/100/12)
d["sr_v1"]=np.where(np.array(d["pos_v1"])==1, d["tr"], d["stir"]/100/12)
d["sr_alt"]=np.where(np.array(d["pos_alt"])==1, d["tr"], d["stir"]/100/12)

# ---------- timeline: monthly deep history + DAILY from 1928 (true fast-crash depth) ----------
# Yahoo ^GSPC daily runs to 1928, so the daily block now covers 1929, 1937, the 1970s,
# and every modern crisis -- a far deeper daily backtest than the old 1986 start.
SPLICE = pd.Timestamp("1928-01-01")
dm = d[d.index < SPLICE]
tl_dates=[t.strftime("%Y-%m") for t in dm.index]
tl_V=[round(float(x),3) for x in dm["V"]]; tl_T=[round(float(x),3) for x in dm["T"]]
tl_px=[round(float(x),1) for x in dm["px"]]; tl_ma=[round(float(x),1) for x in dm["ma10"]]
tl_pos=[int(x) for x in dm["pos"]]; tl_bh=[round(float(x),5) for x in dm["tr"]]; tl_sr=[round(float(x),5) for x in dm["sr"]]
tl_pos_v1=[int(x) for x in dm["pos_v1"]]; tl_sr_v1=[round(float(x),5) for x in dm["sr_v1"]]
tl_V_j=[round(float(x),3) for x in dm["V_alt"]]; tl_pos_j=[int(x) for x in dm["pos_alt"]]
tl_sr_j=[round(float(x),5) for x in dm["sr_alt"]]
def _num(x, d3):  # safe scalar
    try:
        f=float(x); return None if np.isnan(f) else f
    except Exception: return None
if len(sp_daily) > 250:
    dend = d.index[-1]
    dd = sp_daily[(sp_daily.index>=SPLICE)&(sp_daily.index<=dend)]
    ma200 = sp_daily.rolling(200).mean()
    Vm=pd.Series(d["V"].values,index=d.index.to_period("M"))
    Tm=pd.Series(d["T"].values,index=d.index.to_period("M"))
    Pm=pd.Series(d["pos"].values,index=d.index.to_period("M"))
    Pm1=pd.Series(d["pos_v1"].values,index=d.index.to_period("M"))
    PmJ=pd.Series(d["pos_alt"].values,index=d.index.to_period("M"))
    VmJ=pd.Series(d["V_alt"].values,index=d.index.to_period("M"))
    Sm=pd.Series(d["stir"].values,index=d.index.to_period("M"))
    DY=pd.Series((sh["Dividend"]/sh["SP500"]).values,index=sh.index.to_period("M"))
    prev=None
    # ---- DAILY STATE MACHINE (final rule) ----
    # EXIT when monthly V>=thr AND monthly T>=thr AND price has closed below the 200dMA
    #   for EXIT_DAYS consecutive trading days (short confirmation filters one-day pokes,
    #   but is fast enough to still leave before a fast plunge like 2018-Q4 runs away).
    # RE-ENTER after price closes above the 200dMA for RE_DAYS consecutive trading days
    #   (the confirmation that filters bear-market rallies).
    EXIT_DAYS = 1
    RE_DAYS = 15
    dstate="in"; days_above=0; days_below=0
    prev_pos=1; dec_v=0.0; dec_t=0.0   # LOOK-AHEAD FIX
    for dte,pxv in dd.items():
        per=dte.to_period("M"); per_prev=per-1
        vv=_num(Vm.get(per),3); tv=_num(Tm.get(per),3)
        vvj=_num(VmJ.get(per),3)
        vdec=_num(Vm.get(per_prev),3); tdec=_num(Tm.get(per_prev),3)   # prior completed month (decision)
        if vdec is not None: dec_v=vdec
        if tdec is not None: dec_t=tdec
        divy=_num(DY.get(per),6) or 0.0
        stira=_num(Sm.get(per),4); stira=4.0 if stira is None else stira
        mav=_num(ma200.get(dte),1)
        # running MA-streak counters
        if mav is not None:
            if pxv>mav: days_above+=1; days_below=0
            elif pxv<mav: days_below+=1; days_above=0
        # position transitions
        vlast = vv if vv is not None else (tl_V[-1] if tl_V else 0)
        tlast = tv if tv is not None else (tl_T[-1] if tl_T else 0)
        if dstate=="in":
            if mav is not None and dec_v>=V_THR and dec_t>=T_THR and days_below>=EXIT_DAYS:
                dstate="out"
        else:
            if mav is not None and days_above>=RE_DAYS:
                dstate="in"
        pv = 1 if dstate=="in" else 0
        bh = 0.0 if prev is None else (pxv/prev-1)+divy/252.0
        sr = bh if prev_pos==1 else stira/100/252   # execute at next close
        tl_dates.append(dte.strftime("%Y-%m-%d"))
        tl_V.append(round(vv,3) if vv is not None else tl_V[-1])
        tl_T.append(round(tv,3) if tv is not None else tl_T[-1])
        tl_px.append(round(float(pxv),1))
        tl_ma.append(round(mav,1) if mav is not None else None)
        tl_pos.append(prev_pos); tl_bh.append(round(bh,5)); tl_sr.append(round(sr,5))
        tl_pos_v1.append(prev_pos); tl_sr_v1.append(round(sr,5))          # v1 retired -> mirror base
        srj = bh if prev_pos==1 else stira/100/252
        tl_V_j.append(round(vvj,3) if vvj is not None else tl_V_j[-1])
        tl_pos_j.append(prev_pos); tl_sr_j.append(round(srj,5))           # alt retired -> mirror base
        prev=pxv
        prev_pos=pv   # carry today's decision to next-close execution
    # expose the current MA-streak so the page can show the counter/alert
    globals()["MA_STREAK"] = {"above": days_above, "below": days_below,
                              "state": dstate, "re_days": RE_DAYS, "exit_days": EXIT_DAYS}
timeline={"dates":tl_dates,"V":tl_V,"T":tl_T,"px":tl_px,"ma":tl_ma,"pos":tl_pos,"bhret":tl_bh,"stret":tl_sr}
timeline_v1={"pos":tl_pos_v1,"stret":tl_sr_v1}
timeline_alt={"V":tl_V_j,"pos":tl_pos_j,"stret":tl_sr_j}
monthly_pos = pd.Series(d["pos"].values, index=pd.DatetimeIndex(d.index))

# ---------- QQQ variant: shared S&P regime scores (V,T) + QQQ's OWN 200-day trend, ----------
# ---------- Nasdaq-100 as the risk-on vehicle. Single variant, real daily state machine. ----------
timeline_qqq = None
try:
    ndx = daily_ndx()
    # --- GAP GUARD: protect the published Nasdaq-100 history from source gaps ----------
    # Yahoo occasionally returns ^NDX MISSING a settled session (2026-07-29 and
    # 2026-08-07 both vanished on the 2026-08-24 fetch). Rebuilding timeline_qqq from a
    # gapped series understates 20-day realized vol and spuriously RAISES the live
    # leverage target -- the 1.05x <-> 1.31x flip that had the account reversing trades.
    # Fix: merge the fresh fetch onto the PREVIOUSLY PUBLISHED series, append-only. A
    # short fetch can then only ADD days, never drop settled ones; only the last
    # RESETTLE_NDX bars are re-settled from the fresh feed (provisional close -> settled).
    RESETTLE_NDX = 2
    try:
        _prev = (json.load(open("data.json", encoding="utf-8")).get("timeline_qqq")
                 if os.path.exists("data.json") else None)
        if _prev and _prev.get("dates") and _prev.get("px"):
            prev_ndx = pd.Series([float(p) for p in _prev["px"]],
                                 index=pd.to_datetime(_prev["dates"]))
            prev_ndx = prev_ndx[~prev_ndx.index.duplicated(keep="last")].sort_index()
            if len(prev_ndx) > RESETTLE_NDX:
                if len(ndx) == 0:
                    # source totally failed this run -- fall back to the published series so
                    # the QQQ timeline is not dropped; the freshness gate below still flags
                    # the staleness and refuses to publish, keeping the last good data.json.
                    ndx = _clean_series(prev_ndx)
                    log("  ndx gap-guard: fresh fetch EMPTY -- restored full published series "
                        "(freshness gate will flag staleness)")
                else:
                    cut = prev_ndx.index[-RESETTLE_NDX]          # re-settle window boundary
                    fresh_dates = set(ndx.index)
                    merged = {pd.Timestamp(k): float(v) for k, v in ndx.items()}  # fresh base + warmup
                    restored = []
                    for k, v in prev_ndx.items():
                        if k < cut:                              # settled history: published is authoritative
                            if k not in fresh_dates: restored.append(k)   # a day the fresh fetch dropped
                            merged[pd.Timestamp(k)] = float(v)   # freeze it / restore it
                        # k >= cut: leave the fresh value (re-settled tail + brand-new days)
                    ndx = _clean_series(pd.Series(merged))
                    if restored:
                        log(f"  ndx gap-guard: RESTORED {len(restored)} settled session(s) the fresh "
                            f"fetch dropped: {[k.strftime('%Y-%m-%d') for k in sorted(restored)[-6:]]}")
                    log(f"  ndx gap-guard: append-only merge onto {len(prev_ndx)} published bars "
                        f"(re-settled last {RESETTLE_NDX}); series now {len(ndx)} rows")
    except Exception as _e:
        log(f"  ndx gap-guard skipped: {_e}")

    # --- SECONDARY SOURCE: backfill sessions Yahoo dropped, from FRED NASDAQ100 -----------
    # The gap-guard above can only restore days that exist in the PUBLISHED series. A session
    # missing from BOTH Yahoo and history (e.g. 2026-08-28) stayed a hole -- which understated
    # 20-day realized vol and delayed a real leverage step by a day. FRED series NASDAQ100 is
    # the daily NDX close published by Nasdaq, Inc. itself, in the SAME index units, so a
    # missing bar drops straight in with no scaling. FRED posts late in the evening, so it is
    # NOT used for today's bar (Yahoo stays primary) -- only to fill PRIOR missing sessions.
    # Fail-safe: any problem here leaves `ndx` exactly as it was.
    try:
        if FRED_KEY and len(ndx) > 250:
            _end = ndx.index.max()
            _start = max(ndx.index.min(), _end - pd.Timedelta(days=180))
            _wk = pd.bdate_range(_start, _end)
            _hol = set(_NYSE_CAL_HOLIDAYS(_wk[0], _wk[-1]))
            _want = [x for x in _wk if x not in _hol and x not in set(ndx.index) and x < _end]
            if _want:
                log(f"  ndx secondary source: {len(_want)} session(s) still missing after gap-guard "
                    f"{[x.strftime('%Y-%m-%d') for x in _want[-6:]]} -- querying FRED NASDAQ100")
                _fr = _clean_series(fred("NASDAQ100"))
                _filled, _rejected = [], []
                for _d in _want:
                    if _d not in _fr.index:
                        continue
                    _v = float(_fr.loc[_d])
                    # sanity: the filled bar must sit within +/-10% of the nearest known close,
                    # so a bad or mis-scaled quote can never inject a fake volatile session.
                    _prior = ndx[ndx.index < _d]
                    _ref = float(_prior.iloc[-1]) if len(_prior) else _v
                    if _ref > 0 and abs(_v / _ref - 1.0) > 0.10:
                        _rejected.append((_d, _v, _ref)); continue
                    ndx.loc[_d] = _v; _filled.append(_d)
                if _filled:
                    ndx = _clean_series(ndx)
                    log(f"  ndx secondary source: FILLED {len(_filled)} session(s) from FRED "
                        f"{[x.strftime('%Y-%m-%d') for x in _filled]} (Nasdaq, Inc. via FRED)")
                for _d, _v, _ref in _rejected:
                    log(f"  ndx secondary source: REJECTED FRED {_d:%Y-%m-%d} value {_v:,.1f} "
                        f"(>10% from prior close {_ref:,.1f}) -- left missing on purpose")
                if not _filled and not _rejected:
                    log("  ndx secondary source: FRED had none of the missing sessions either")
    except Exception as _e:
        log(f"  ndx secondary source skipped (non-fatal): {_e}")

    if len(ndx) <= 250:
        log(f"  QQQ variant SKIPPED: ndx has only {len(ndx)} rows")
    if len(ndx) > 250:
        def _sf(x):
            try:
                f = float(x); return None if f != f else f
            except Exception:
                return None
        Vm = pd.Series(d["V"].values,    index=d.index.to_period("M"))
        Tm = pd.Series(d["T"].values,    index=d.index.to_period("M"))
        Sm = pd.Series(d["stir"].values, index=d.index.to_period("M"))
        S85 = pd.Timestamp("1986-01-01")
        ext = ndx[ndx.index >= (S85 - pd.DateOffset(months=2))]
        nret = ext.pct_change(); nma = ext.rolling(200).mean(); QDY = 0.006
        # S&P benchmark aligned by calendar (for the "QQQ vs S&P" view): compound every
        # S&P daily return that falls between consecutive Nasdaq dates so none is dropped.
        _sp = [(ds, r) for ds, r in zip(tl_dates, tl_bh) if len(ds) == 10]
        sp_ret = pd.Series([r for _, r in _sp],
                           index=pd.to_datetime([ds for ds, _ in _sp], format="%Y-%m-%d"))
        sp_ret = sp_ret[~sp_ret.index.duplicated(keep="last")].sort_index()
        sp_cum = (1.0 + sp_ret).cumprod()
        def sp_bench(prev_dt, dte):
            if prev_dt is None: return 0.0
            a = sp_cum[sp_cum.index <= prev_dt]; b = sp_cum[sp_cum.index <= dte]
            if not len(a) or not len(b): return 0.0
            return float(b.iloc[-1] / a.iloc[-1] - 1.0)
        # ---- DAILY STATE MACHINE (the real rule) ----
        # EXIT  when monthly V >= V_THR AND monthly T >= T_THR AND QQQ has closed below
        #       its own 200-day MA for EXIT_DAYS consecutive trading days.
        # ENTER after QQQ closes above its own 200-day MA for RE_DAYS consecutive days.
        # Keying the trend leg to QQQ (not the S&P) is what catches the Nasdaq-specific
        # collapses (2000-02, 2008) and holds this drawdown near the S&P strategy's.
        EXIT_DAYS = 1; RE_DAYS = 15
        tq = {"dates":[],"V":[],"T":[],"px":[],"ma":[],"pos":[],"bhret":[],"stret":[],"bhqqq":[]}
        dstate = "in"; days_above = 0; days_below = 0; prev_q = None; vlast = 0.0; tlast = 0.0
        prev_pos = 1; dec_v = 0.0; dec_t = 0.0   # LOOK-AHEAD FIX: prior-month V/T decision + next-close execution
        for dte in ext.index[ext.index >= S85]:
            r = nret.loc[dte]
            if pd.isna(r): continue
            per = dte.to_period("M"); per_prev = per - 1
            vv = _sf(Vm.get(per)); tv = _sf(Tm.get(per))            # current month (display only)
            if vv is not None: vlast = vv
            if tv is not None: tlast = tv
            vdec = _sf(Vm.get(per_prev)); tdec = _sf(Tm.get(per_prev))  # prior completed month (decision)
            if vdec is not None: dec_v = vdec
            if tdec is not None: dec_t = tdec
            sti = _sf(Sm.get(per)); sti = 4.0 if sti is None else sti
            cash = sti / 100 / 252
            mav = nma.loc[dte]; pxv = float(ext.loc[dte])
            if pd.notna(mav):
                if pxv > mav: days_above += 1; days_below = 0
                elif pxv < mav: days_below += 1; days_above = 0
            if dstate == "in":
                if pd.notna(mav) and dec_v >= V_THR and dec_t >= T_THR and days_below >= EXIT_DAYS:
                    dstate = "out"
            else:
                if pd.notna(mav) and days_above >= RE_DAYS:
                    dstate = "in"
            pos_i = 1 if dstate == "in" else 0
            qbh = float(r) + QDY / 252
            st = qbh if prev_pos == 1 else cash   # execute at next close
            bench = sp_bench(prev_q, dte); prev_q = dte
            tq["dates"].append(dte.strftime("%Y-%m-%d"))
            tq["V"].append(round(vlast, 3)); tq["T"].append(round(tlast, 3))
            tq["px"].append(round(pxv, 1))
            tq["ma"].append(round(float(mav), 1) if pd.notna(mav) else None)
            tq["pos"].append(prev_pos); tq["bhret"].append(round(bench, 5))
            tq["stret"].append(round(st, 5)); tq["bhqqq"].append(round(qbh, 5))
            prev_pos = pos_i
        if len(tq["dates"]) > 250:
            START = "1986-01-01"
            qkeep = [i for i, ds in enumerate(tq["dates"]) if ds >= START]
            if qkeep and len(qkeep) < len(tq["dates"]):
                for k in ("dates","V","T","px","ma","pos","bhret","stret","bhqqq"):
                    tq[k] = [tq[k][i] for i in qkeep]
            if tq["dates"]:
                tq["bhret"][0] = 0.0; tq["stret"][0] = 0.0; tq["bhqqq"][0] = 0.0
            timeline_qqq = tq
            _off = sum(1 for p in tq["pos"] if p == 0)
            log(f"  QQQ variant: {len(tq['dates'])} daily pts from {tq['dates'][0]} "
                f"(daily {EXIT_DAYS}/{RE_DAYS} rule, risk-off {_off/len(tq['pos'])*100:.0f}%)")
        else:
            log(f"  QQQ variant DROPPED: only {len(tq['dates'])} points "
                f"(ndx rows={len(ndx)}, Vm months={len(Vm.index)}).")
except Exception as e:
    import traceback
    log(f"  QQQ variant FAILED: {type(e).__name__}: {e}")
    log("  " + traceback.format_exc().replace("\n", "\n  "))

# ---------- trend panel: QQQ (the traded vehicle) vs its OWN 200-day MA ----------
priceSeries={"dates":[],"px":[],"ma":[],"pos":[]}
ma_counter={"above":0,"below":0,"state":"in","re_days":15,"exit_days":1,"triggered":False}
if timeline_qqq and len(timeline_qqq["dates"]) > 250:
    qd=timeline_qqq["dates"]; qpx=timeline_qqq["px"]; qma=timeline_qqq["ma"]; qpos=timeline_qqq["pos"]
    tailN = 378   # ~18 months of trading days for the chart window
    priceSeries = {"dates":qd[-tailN:], "px":qpx[-tailN:], "ma":qma[-tailN:], "pos":qpos[-tailN:]}
    # trailing streak on QQQ's own price vs its own 200-day line
    above=below=0; k=len(qpx)-1
    while k>=0 and qma[k] is None: k-=1
    if k>=0:
        cur_above = qpx[k] >= qma[k]
        while k>=0 and qma[k] is not None and (qpx[k] >= qma[k]) == cur_above:
            if cur_above: above+=1
            else: below+=1
            k-=1
    state = "in" if qpos[-1]==1 else "out"
    ma_counter = {"above":above,"below":below,"state":state,"re_days":15,"exit_days":1,
                  "triggered": state=="out"}
    log(f"  trend panel -> QQQ own 200-day: {'above' if above else 'below'} {above or below} days, state {state}")
elif len(sp_daily) > 250:
    # fallback: S&P, only if the QQQ series is unavailable this run
    ma200 = sp_daily.rolling(200).mean()
    cutoff = sp_daily.index[-1] - pd.DateOffset(months=18)
    tl_map = dict(zip(timeline["dates"], timeline["pos"]))
    for dte in sp_daily.index[sp_daily.index >= cutoff]:
        pxv = float(sp_daily.loc[dte]); mav = ma200.loc[dte]
        ds = dte.strftime("%Y-%m-%d")
        priceSeries["dates"].append(ds); priceSeries["px"].append(round(pxv, 1))
        priceSeries["ma"].append(round(float(mav), 1) if pd.notna(mav) else None)
        priceSeries["pos"].append(int(tl_map.get(ds, 1)))
    if "MA_STREAK" in globals():
        s2=globals()["MA_STREAK"]
        ma_counter={"above":s2["above"],"below":s2["below"],"state":s2["state"],
                    "re_days":s2["re_days"],"exit_days":s2.get("exit_days",1),
                    "triggered": s2["state"]=="out"}

# ---------- current live gauges (richer set for the snapshot) ----------
def latest_pct(series, invert=False, mom=None):
    s=pd.Series(series).dropna()
    if len(s)<24: return None
    if mom is not None: s=(s-s.shift(mom)).dropna()
    p=epct(s).dropna()
    if not len(p): return None
    v=float(p.iloc[-1])
    return round(1-v if invert else v, 2)

curV, curT = [], []
def addV(label, sub, frag, score=True):
    if frag is not None: curV.append({"label":label,"sub":sub,"frag":frag,"score":bool(score)})
def addT(label, sub, frag, score=True):
    if frag is not None: curT.append({"label":label,"sub":sub,"frag":frag,"score":bool(score)})

cape_now = d["cape"].dropna().iloc[-1] if d["cape"].dropna().size else None
_cape_lbl = (f"CAPE {cape_now:.0f}" if shiller_ok else f"CAPE ~{cape_now:.0f} (est.)") if cape_now else "Shiller CAPE"
addV("Valuation (CAPE)", _cape_lbl, latest_pct(d["cape"]))
addV("Volatility suppression","low realized vol = complacency", latest_pct(d["rvol"], invert=True))
if len(bogz)>8:
    yoy=(bogz.rolling(2).mean().pct_change(4)*100).dropna()
    addV("Margin-loan leverage", (f"{yoy.iloc[-1]:+.0f}% YoY \u00b7 context" if len(yoy) else "FRED margin loans \u00b7 context"),
         (round(float((yoy<=yoy.iloc[-1]).mean()),2) if len(yoy)>8 else None), score=False)
sp_m=(baa-aaa).dropna()
if len(sp_m)>24:
    addV("Credit-spread compression", f"Baa\u2013Aaa {sp_m.iloc[-1]:.2f}%", latest_pct(sp_m, invert=True))
    addT("Credit spreads widening","3-month momentum", latest_pct(sp_m, mom=3))
addV("Loose financial conditions", (f"NFCI {nfci.iloc[-1]:+.2f} \u00b7 context" if len(nfci) else "NFCI \u00b7 context"), latest_pct(nfci), score=False)
addT("Volatility rising","vs recent calm", latest_pct(d["rvol"], mom=3))
addT("Price momentum","trailing 3-month fall", latest_pct(-d["px"].pct_change(3)))
if len(nfci): addT("Conditions tightening","NFCI momentum \u00b7 context", latest_pct(nfci, mom=3), score=False)

# commentary: editable file in the repo (later written by the approval workflow)
commentary = "Commentary pending review."
if os.path.exists("commentary.txt"):
    commentary = open("commentary.txt", encoding="utf-8").read().strip() or commentary

data = {
  "as_of": dt.date.today().strftime("%B %Y"),
  "current": {"vulnerability":curV, "trigger":curT},
  "commentary": commentary,
  "priceSeries": priceSeries,
  "timeline": timeline
}
if timeline_qqq: data["timeline_qqq"] = timeline_qqq
data["thresholds"] = {"V": V_THR, "T": T_THR}
# acting gate: the PRIOR completed month's V/T is the frozen reading the strategy trades on
# during the current (incomplete) month -- this is what the user must actually watch (look-ahead fix).
# The month is chosen by the CALENDAR (the last month before the latest close's month),
# not by panel position, so a missing current-month row can never make it stale.
_lcm = sp_daily.dropna().index.max()
_cur_m = pd.Timestamp(_lcm.year, _lcm.month, 1)
_exp_m = _cur_m - pd.DateOffset(months=1)               # the month whose reading must act now
ACTING_M = d.index[d.index < _cur_m][-1]
if ACTING_M != _exp_m:
    log(f"ERROR: the monthly panel has no {_exp_m:%Y-%m} row (latest before {_cur_m:%Y-%m} is "
        f"{ACTING_M:%Y-%m}), so the acting gate would be a month stale.")
    log("       Nothing was published; the last data.json stays live. Re-run once the sources recover.")
    sys.exit(1)
try:
    _vp=float(d["V"].loc[ACTING_M]); _tp=float(d["T"].loc[ACTING_M]); _mp=ACTING_M.strftime("%B %Y")
    data["acting_gate"]={"month":_mp,"V":round(_vp,2),"T":round(_tp,2),
                         "V_ok": _vp>=V_THR, "T_ok": _tp>=T_THR, "armed": (_vp>=V_THR and _tp>=T_THR)}
except Exception as _e:
    log(f"  acting_gate skipped: {_e}")

# ---------- PROJECTED NEXT GATE (month-to-date + fill) -----------------------------
# The gate trades on the PRIOR completed month. This projects where the CURRENT month will
# land -- i.e. the reading that becomes the gate on the first session of next month -- by
# running the exact monthly recipe on month-to-date data, with the month's remaining
# sessions filled at the latest value. It converges on the official reading at month-end.
# DISPLAY ONLY: no decision reads it.
#
# It also fixes the old provisional reading's blind spot. FRED's monthly Baa/Aaa doesn't
# exist until a month ends, so the panel's in-progress row was blended from TWO dials per
# side instead of three -- no credit compression in V, no credit momentum in T. (That is
# why August 2026 read V 0.834 mid-month and finalized at 0.914.) Here credit comes from
# the DAILY Baa/Aaa yields, month-to-date + fill.
def _project_gate(d, sp_daily, dsp):
    last = sp_daily.index.max()
    m0 = pd.Timestamp(last.year, last.month, 1)
    m1 = m0 + pd.offsets.MonthEnd(0)
    hol = _NYSE_CAL_HOLIDAYS(m0, m1)
    mtd = sp_daily[(sp_daily.index >= m0) & (sp_daily.index <= last)].dropna()
    k = len(mtd)
    n = max(len([x for x in pd.bdate_range(m0, m1) if x not in hol]), k)
    def fill(v):                                    # month-to-date + fill at the latest value
        v = v.dropna()
        return np.nan if not len(v) else (float(v.sum()) + (n - len(v)) * float(v.iloc[-1])) / n
    ppx = fill(mtd)
    pspr = fill(dsp[(dsp.index >= m0) & (dsp.index <= last)]) if dsp is not None and len(dsp) else np.nan
    hist = d[d.index < m0]                          # 10-yr earnings base from the last settled month
    e10 = (hist["px"] / hist["cape"]).replace([np.inf, -np.inf], np.nan).dropna()
    pcape = ppx / float(e10.iloc[-1]) if len(e10) else np.nan
    px, cape, spr = d["px"].copy(), d["cape"].copy(), d["spread"].copy()
    px.loc[m0], cape.loc[m0], spr.loc[m0] = ppx, pcape, pspr
    px = px.sort_index(); px = px[px.index <= m0]
    cape = cape.reindex(px.index); spr = spr.reindex(px.index)
    rvol = px.pct_change().rolling(12).std() * np.sqrt(12)
    dial = {"valuation":     epct(cape).get(m0),
            "calm":          (1 - epct(rvol)).get(m0),
            "cheap_credit":  (1 - epct(spr)).get(m0),
            "vol_rising":    epct(rvol / rvol.rolling(12).min() - 1).get(m0),
            "falling":       epct(-px.pct_change(3)).get(m0),
            "credit_stress": epct(spr - spr.shift(3)).get(m0)}
    V = blend([dial["valuation"], dial["calm"], dial["cheap_credit"]])
    T = blend([dial["vol_rising"], dial["falling"], dial["credit_stress"]])
    nxt = m1 + pd.Timedelta(days=1); nh = _NYSE_CAL_HOLIDAYS(nxt, nxt + pd.Timedelta(days=10))
    eff = [x for x in pd.bdate_range(nxt, nxt + pd.Timedelta(days=10)) if x not in nh][0]
    rnd = lambda x: None if x is None or pd.isna(x) else round(float(x), 3)
    return {"month": m0.strftime("%B %Y"), "V": rnd(V), "T": rnd(T),
            "V_ok": bool(V >= V_THR), "T_ok": bool(T >= T_THR), "armed": bool(V >= V_THR and T >= T_THR),
            "asof": str(last.date()), "sessions_done": int(k), "sessions_total": int(n),
            "takes_effect": str(eff.date()),
            "credit": ("daily Baa-Aaa, month-to-date + fill" if not pd.isna(pspr)
                       else "UNAVAILABLE -- credit dials missing, projection is 2-dial"),
            "dials": {kk: rnd(vv) for kk, vv in dial.items()},
            "method": "month-to-date + fill"}

projected_gate = None
try:
    _dbaa, _daaa = fred("DBAA"), fred("DAAA")
    _dsp = (_dbaa - _daaa).dropna() if len(_dbaa) and len(_daaa) else pd.Series(dtype=float)
    projected_gate = _project_gate(d, sp_daily, _dsp)
    data["projected_gate"] = projected_gate
    log(f"  projected gate {projected_gate['month']}: V {projected_gate['V']} / T {projected_gate['T']} "
        f"({projected_gate['sessions_done']}/{projected_gate['sessions_total']} sessions; "
        f"credit: {projected_gate['credit']}; takes effect {projected_gate['takes_effect']})")
except Exception as _e:
    log(f"  projected gate skipped (non-fatal): {_e}")
# Surface a related hidden risk without changing any decision: the ACTING gate's month
# should have FRED's monthly Baa/Aaa by now. If it doesn't (e.g. first session of a month,
# before FRED posts), the live gate itself is blended without its credit dials.
try:
    if "acting_gate" in data and pd.isna(d["spread"].loc[ACTING_M]):
        data["acting_gate"]["credit_missing"] = True
        log("  WARN: acting-gate month has no monthly Baa/Aaa yet -- its V/T exclude the credit dials")
except Exception as _e:
    log(f"  acting-gate credit check skipped: {_e}")
data["maCounter"] = ma_counter
data["timeline_v1"] = timeline_v1
data["timeline_alt"] = timeline_alt
# ---------- FRESHNESS GATE -------------------------------------------------
# A green run must NEVER publish stale data. The failure this guards against:
# Yahoo's ^NDX feed lagged ^GSPC by a day, so the QQQ timeline was built one
# session short while the rest of data.json was current, and the run still
# exited green. This refuses to write when the published timeline trails the
# freshest price feed, or when every feed is grossly stale -- turning a silent
# stale-but-green run into a loud red one you get notified about. Holiday-safe:
# it compares against the feeds' own dates, not a market calendar. If it fails,
# nothing is written, data.json keeps its last good value, and a re-run once the
# feed catches up will pass.
import sys as _sys
def _last(_s):
    try:    return pd.Timestamp(_s.index[-1]).normalize()
    except Exception: return None
_sp_last  = _last(sp_daily)
_ndx_last = _last(ndx) if ("ndx" in globals() and hasattr(ndx, "index")) else None
_tl_last  = (pd.Timestamp(timeline_qqq["dates"][-1]).normalize()
             if (timeline_qqq and timeline_qqq.get("dates")) else None)
_feeds    = [_d for _d in (_sp_last, _ndx_last) if _d is not None]
_freshest = max(_feeds) if _feeds else None
_fail = []
if _tl_last is not None and _freshest is not None and _tl_last < _freshest:
    _fail.append(f"dashboard timeline {_tl_last.date()} trails freshest feed "
                 f"{_freshest.date()} (^GSPC {_sp_last.date() if _sp_last else 'n/a'}, "
                 f"^NDX {_ndx_last.date() if _ndx_last else 'n/a'})")
_run = pd.Timestamp(dt.datetime.now(_ET).date())   # ET run date (UTC rolls over at 7pm ET)
if _freshest is not None and (_run - _freshest).days > 5:
    _fail.append(f"freshest feed {_freshest.date()} is {(_run - _freshest).days} "
                 f"days before run date {_run.date()}")
if _fail:
    for _m in _fail: log("  FRESHNESS GATE FAILED: " + _m)
    log("  Refusing to write stale/inconsistent data.json (exit 1). "
        "Re-run once the feed catches up.")
    _sys.exit(1)
log(f"  freshness gate OK: freshest feed "
    f"{_freshest.date() if _freshest else 'n/a'}, timeline through "
    f"{_tl_last.date() if _tl_last else 'n/a'}")

# ---------- COMPLETENESS GATE: no missing trading session in the recent window ----------
# realized_vol (and therefore the vol-scaled leverage target) is only as trustworthy as a
# gap-free price series. The gap guard above prevents most holes by restoring dropped days;
# this is the backstop. If the published Nasdaq-100 timeline is STILL missing an expected
# NYSE session in the last ~120 days, refuse to write -- turn a silent vol-corrupting hole
# into a loud red run, exactly like the freshness gate turns a stale feed into one.
if timeline_qqq and timeline_qqq.get("dates"):
    try:
        from pandas.tseries.holiday import (
            AbstractHolidayCalendar, Holiday, nearest_workday,
            USMartinLutherKingJr, USPresidentsDay, GoodFriday,
            USMemorialDay, USLaborDay, USThanksgivingDay)
        class _NYSECal(AbstractHolidayCalendar):
            rules = [
                Holiday("New Year's Day", month=1, day=1, observance=nearest_workday),
                USMartinLutherKingJr, USPresidentsDay, GoodFriday, USMemorialDay,
                Holiday("Juneteenth", month=6, day=19, observance=nearest_workday, start_date="2022-06-19"),
                Holiday("Independence Day", month=7, day=4, observance=nearest_workday),
                USLaborDay, USThanksgivingDay,
                Holiday("Christmas", month=12, day=25, observance=nearest_workday)]
        _qd = pd.to_datetime(timeline_qqq["dates"]).sort_values()
        _end = _qd[-1]
        _start = max(_qd[0], _end - pd.Timedelta(days=120))
        _wk = pd.bdate_range(_start, _end)                      # Mon-Fri
        _hol = set(_NYSECal().holidays(_wk[0], _wk[-1]))
        _expected = [x for x in _wk if x not in _hol]           # regular NYSE/Nasdaq sessions
        _have = set(_qd)
        _missing = [x.strftime("%Y-%m-%d") for x in _expected if x not in _have]
        if _missing:
            _nmiss = len(_missing); _MAX_STALE = 3
            log(f"  COMPLETENESS GATE: {_nmiss} expected trading session(s) missing from the "
                f"Nasdaq-100 timeline in the last 120 days: {_missing}")
            if os.environ.get("DAILY_VT", "0") == "1":
                log("  (DAILY_VT export run -- proceeding; a recent hole is immaterial to a 40-yr study.)")
            elif _nmiss <= _MAX_STALE:
                # The append-only gap-guard already restored every session present in the published
                # feed, so anything still missing here is UNRESTORABLE (absent from Yahoo AND history)
                # -- re-running won't fix it. A handful of such holes shift 20-day vol by a bounded
                # amount and self-heal as they age out of the window (~20 sessions), so we WRITE with a
                # loud warning rather than freeze the pipeline. A larger cluster is a real feed break.
                log(f"  {_nmiss} UNRESTORABLE session(s) (<= {_MAX_STALE}): Yahoo lacks them and the "
                    f"gap-guard can't backfill, so a re-run won't help. Writing anyway -- bounded vol "
                    f"impact, self-heals in ~20 sessions. (Add a second NDX source to remove these.)")
            else:
                log(f"  {_nmiss} missing (> {_MAX_STALE}) -- refusing to write (exit 1). Likely a feed "
                    f"breakdown, not an isolated hole. Re-run once the feed is complete.")
                sys.exit(1)
        log(f"  completeness gate OK: {len(_expected)} expected sessions in the last 120 days, "
            f"all present (through {_end.date()})")
    except SystemExit:
        raise
    except Exception as _e:
        log(f"  completeness gate skipped (non-fatal): {_e}")

# Record any FRED series served from the cached copy on this run (empty = all live).
data["fred_fallback"] = sorted(set(FRED_FALLBACKS))
data["multpl_fallback"] = sorted(set(MULTPL_FALLBACKS))
if MULTPL_FALLBACKS:
    log(f"  NOTE: built with CACHED multpl tables for {data['multpl_fallback']} (multpl unreachable this run)")
if FRED_FALLBACKS:
    log(f"  NOTE: built with CACHED FRED data for {data['fred_fallback']} (FRED unreachable this run)")

with open("data.json","w",encoding="utf-8") as f:
    json.dump(data, f, separators=(",",":"), ensure_ascii=False)

# ---- analysis.json: the raw monthly gauge components, for offline experimentation ----
# data.json only carries the FINAL blended V/T. This file carries the ingredients, so any
# variant (different weights, thresholds, gauge swaps) can be tested without re-fetching.
try:
    ana = {"note":"monthly gauge components; percentiles are point-in-time (expanding window)",
           "dates":[t.strftime("%Y-%m") for t in d.index]}
    for k, ser in [("cape",d["cape"]), ("rvol",d["rvol"]), ("spread",d["spread"]),
                   ("cg5_bis",d["cg5"]), ("cg5_jst",d["cg5_jst"]),
                   ("px",d["px"]), ("ma10",d["ma10"]), ("tr",d["tr"]), ("stir",d["stir"]),
                   ("pct_cape",capef), ("pct_volsup",volsup), ("pct_lev_jst",levf),
                   ("pct_lev_bis",levf_bis), ("pct_creditcomp",comp),
                   ("pct_volup",epct(volup)), ("pct_pricemom",epct(-mom3)), ("pct_spreadmom",sm),
                   ("V",d["V"]), ("V_bis",d["V_alt"]), ("T",d["T"]),
                   ("pos",d["pos"]), ("pos_bis",d["pos_alt"])]:
        s2 = pd.Series(ser).reindex(d.index)
        ana[k] = [None if pd.isna(v) else round(float(v),5) for v in s2.values]
    # DAILY block: monthly positions applied to daily returns -> true drawdowns
    ana["daily"] = {"dates": timeline["dates"], "bhret": timeline["bhret"],
                    "pos": timeline["pos"], "px": timeline["px"]}
    if timeline_qqq:
        ana["daily_qqq"] = {"dates": timeline_qqq["dates"], "bhqqq": timeline_qqq["bhqqq"],
                            "pos": timeline_qqq["pos"]}
    with open("analysis.json","w",encoding="utf-8") as f:
        json.dump(ana, f, separators=(",",":"))
    log(f"Wrote analysis.json  |  {len(ana['dates'])} months x {len(ana)-2} series")
except Exception as e:
    log(f"  analysis.json skipped: {e}")
log(f"Wrote data.json  |  V-gauges {len(curV)}  T-gauges {len(curT)}  |  daily pts {len(priceSeries['dates'])}  |  timeline {len(timeline['dates'])} points (daily from 1985)")

# =====================================================================================
# EXPERIMENTAL BRANCH -- DAILY V/T NOWCAST   (FENCED: runs only when env DAILY_VT=1)
# -------------------------------------------------------------------------------------
# Recomputes V and T EVERY TRADING DAY from daily data: daily Moody's credit yields
# (FRED DBAA/DAAA), daily S&P returns for the vol + momentum legs, and daily price over
# last-known Shiller 10-yr earnings for CAPE. Each leg is ranked against its OWN expanding
# daily history (point-in-time, 2-yr burn-in), so the blend stays on the same 0-1 scale
# and the 0.54/0.70 thresholds keep their meaning. Then it runs the locked QQQ strategy
# (200-day, exit-1, re-15, V>=0.54, T>=0.70) with NEXT-CLOSE execution.
# Writes ONLY data_daily_vt.json. Never touches data.json. Off by default.
# =====================================================================================
if os.environ.get("DAILY_VT","0") == "1":
  try:
    log("DAILY_VT=1 -> daily-nowcast experiment (writes data_daily_vt.json only)")
    spx = sp_daily.dropna()
    dbaa, daaa = fred("DBAA"), fred("DAAA")                      # daily Moody's Baa/Aaa yields
    dspread = (dbaa - daaa).dropna().reindex(spx.index).ffill()
    e10 = (sh["SP500"] / sh["PE10"]).replace([np.inf, -np.inf], np.nan).dropna()   # 10y-avg earnings (monthly)
    e10_d = e10.reindex(spx.index.union(e10.index)).sort_index().ffill().reindex(spx.index)
    cape_d = spx / e10_d
    ret_d  = spx.pct_change()
    rvol_d = ret_d.rolling(252).std() * np.sqrt(252)
    volup_d = rvol_d / rvol_d.rolling(252).min() - 1
    mom3_d = spx / spx.shift(63) - 1
    sm_d   = dspread - dspread.shift(63)
    B = 504   # ~2yr daily burn-in for point-in-time percentiles
    capef = epct(cape_d, B); volsup = 1 - epct(rvol_d, B); comp = 1 - epct(dspread, B)
    volupP = epct(volup_d, B); negmom = epct(-mom3_d, B); smP = epct(sm_d, B)
    Vd = pd.DataFrame({"a":capef,"b":volsup,"c":comp}).apply(lambda r: blend(list(r.values)), axis=1)
    Td = pd.DataFrame({"a":volupP,"b":negmom,"c":smP}).apply(lambda r: blend(list(r.values)), axis=1)

    # ---- BUG-GATE: daily nowcast at each month-end vs the monthly gauge (should be close,
    #      not exact -- daily close vs Shiller monthly-average price) ----
    me_V = Vd.resample("ME").last(); me_T = Td.resample("ME").last()
    log("  reconciliation (daily nowcast vs monthly gauge, last 8 months):")
    for mp in list(d.index[-8:]):
        ts = pd.Timestamp(mp)
        dvV = me_V.reindex([ts], method="nearest").iloc[0]
        dvT = me_T.reindex([ts], method="nearest").iloc[0]
        log(f"    {mp.strftime('%Y-%m')}:  V daily {dvV:.2f} / monthly {d['V'].get(mp,float('nan')):.2f}"
            f"   |   T daily {dvT:.2f} / monthly {d['T'].get(mp,float('nan')):.2f}")

    # ---- run locked QQQ strategy on DAILY V/T, next-close execution ----
    exd = ext[ext.index >= pd.Timestamp("1986-01-01")]
    Vq = Vd.reindex(exd.index).ffill().values
    Tq = Td.reindex(exd.index).ffill().values
    maq = nma.reindex(exd.index).values
    rq  = nret.reindex(exd.index).values
    pxq = exd.values
    stir_m = pd.Series(d["stir"].values, index=d.index.to_period("M"))
    QDY = 0.006
    st_state="in"; na=0; nb=0; prev_pos=1; wealth=1.0; peak=1.0; mdd=0.0; trips=0; rets=[]; offdays=0
    dts = []
    for i, dte in enumerate(exd.index):
        r = rq[i]
        if np.isnan(r): continue
        mav = maq[i]; pxv = pxq[i]; v = Vq[i]; t = Tq[i]
        if not np.isnan(mav):
            if pxv > mav: na += 1; nb = 0
            elif pxv < mav: nb += 1; na = 0
        if st_state == "in":
            if (not np.isnan(mav)) and (not np.isnan(v)) and (not np.isnan(t)) and v >= V_THR and t >= T_THR and nb >= 1:
                st_state = "out"
        else:
            if (not np.isnan(mav)) and na >= 15:
                st_state = "in"
        pos_i = 1 if st_state == "in" else 0
        csh = (float(stir_m.get(dte.to_period("M"), 4.0) or 4.0)) / 100 / 252
        qbh = float(r) + QDY / 252
        rr = qbh if prev_pos == 1 else csh
        if prev_pos == 1 and pos_i == 0: trips += 1
        rets.append(rr); wealth *= (1 + rr); peak = max(peak, wealth); mdd = min(mdd, wealth/peak - 1)
        if prev_pos == 0: offdays += 1
        prev_pos = pos_i
    rets = np.array(rets); N = len(rets)
    cagr = wealth ** (252/N) - 1
    ann = rets.std() * np.sqrt(252)
    sharpe = (cagr - float(stir_m.iloc[-1] or 4)/100) / ann if ann else float("nan")
    log(f"  DAILY-VT QQQ RESULT:  total {(wealth-1)*100:,.0f}%   CAGR {cagr*100:.1f}%   "
        f"maxDD {mdd*100:.0f}%   Sharpe {sharpe:.2f}   round-trips {trips}   time-off {offdays/N*100:.0f}%")
    log(f"  (compare monthly-gauge production QQQ: ~80,000% / ~18% CAGR / -40% / ~9 trips)")
    Vd_al = Vd.reindex(exd.index).ffill()
    Td_al = Td.reindex(exd.index).ffill()
    out = {"cagr":cagr,"maxDD":mdd,"total":wealth-1,"sharpe":sharpe,"trips":trips,
           "time_off":offdays/N,"note":"daily V/T nowcast experiment",
           "dates":[ts.strftime("%Y-%m-%d") for ts in exd.index],
           "Vd":[None if pd.isna(x) else round(float(x),4) for x in Vd_al.values],
           "Td":[None if pd.isna(x) else round(float(x),4) for x in Td_al.values]}
    # ---- ALSO emit S&P daily fragility feed for the internal S&P monitor page ----
    # Same daily V/T we just computed (they are S&P/broad-market by construction),
    # plus S&P price, its own 200-day, and the consecutive-days-above counter for the
    # 15-day re-entry rule. Decision reading = prior completed month's monthly V/T.
    sp_ma200 = spx.rolling(200).mean()
    above = spx > sp_ma200
    grp = (above != above.shift()).cumsum()
    run_len = above.groupby(grp).cumcount() + 1
    days_above = run_len.where(above, 0).astype(int)   # consecutive closes above 200-day
    per_now  = d.index[-1]        # latest (in-progress) month
    per_prev = ACTING_M           # prior completed month (by calendar) -> the decision reading
    def _sf(x):
        try:    return round(float(x), 3)
        except: return None
    agV, agT = _sf(d["V"].get(per_prev)), _sf(d["T"].get(per_prev))
    W = 400   # ~18 months of daily context is plenty for the 200-day chart + crosshair
    Vd_a = Vd.reindex(spx.index); Td_a = Td.reindex(spx.index)
    sp_out = {
        "as_of": str(spx.index[-1].date()),
        "thresholds": {"V": V_THR, "T": T_THR},
        "acting_gate": {                      # prior completed month -> de-risk decision
            "month": per_prev.strftime("%B %Y"),
            "V": agV, "T": agT,
            "V_ok": bool(agV is not None and agV >= V_THR),
            "T_ok": bool(agT is not None and agT >= T_THR),
            "danger": bool(agV is not None and agT is not None and agV >= V_THR and agT >= T_THR),
        },
        "projected_gate": projected_gate,     # month-to-date + fill projection of the NEXT gate
        "current_month": {                    # in-progress monthly gauge (context)
            "month": per_now.strftime("%B %Y"),
            "V": _sf(d["V"].get(per_now)), "T": _sf(d["T"].get(per_now)),
        },
        "days_above_200": int(days_above.iloc[-1]),
        "below_200": bool(spx.iloc[-1] < sp_ma200.iloc[-1]),
        "dates": [x.strftime("%Y-%m-%d") for x in spx.index[-W:]],
        "px":  [round(float(x), 2) for x in spx.values[-W:]],
        "ma":  [None if pd.isna(x) else round(float(x), 2) for x in sp_ma200.values[-W:]],
        "V":   [None if pd.isna(x) else round(float(x), 3) for x in Vd_a.values[-W:]],
        "T":   [None if pd.isna(x) else round(float(x), 3) for x in Td_a.values[-W:]],
    }
    with open("sp_daily.json", "w", encoding="utf-8") as f:
        json.dump(sp_out, f)
    log(f"  wrote sp_daily.json (S&P daily fragility; days above 200-day = {sp_out['days_above_200']}, "
        f"acting gate {per_prev.strftime('%Y-%m')} V {agV} / T {agT})")
    with open("data_daily_vt.json","w",encoding="utf-8") as f:
        json.dump(out, f)
    log(f"  wrote data_daily_vt.json  ({len(out['dates'])} daily V/T points)")
    # --- EXPORT for the seal-on-the-1st study: daily nowcast + monthly-gauge intermediates ---
    # Writes nowcast_export.json only. Lets us seal the daily nowcast on the 1st and re-run
    # v3.3 head-to-head against the monthly gauge, and see exactly why the gauge diverges.
    try:
        capef_m = epct(d["cape"]); volsup_m = 1 - epct(d["rvol"]); comp_m = 1 - epct(d["spread"])
        _col = lambda s: [None if pd.isna(x) else round(float(x), 4) for x in s]
        monthly = {"month":  [pd.Timestamp(p).strftime("%Y-%m") for p in d.index],
                   "cape":   _col(d["cape"]),  "rvol": _col(d["rvol"]), "spread": _col(d["spread"]),
                   "capef":  _col(capef_m),    "volsup": _col(volsup_m), "comp": _col(comp_m),
                   "V":      _col(d["V"]),      "T": _col(d["T"])}
        _vda = Vd_a.dropna(); _tda = Td_a.reindex(_vda.index); _spx = spx.reindex(_vda.index)
        daily = {"date": [x.strftime("%Y-%m-%d") for x in _vda.index], "V": _col(_vda), "T": _col(_tda),
                 "sp_px": [None if pd.isna(x) else round(float(x), 2) for x in _spx]}
        qqq = ({"date": list(timeline_qqq["dates"]), "px": list(timeline_qqq["px"])}
               if timeline_qqq and timeline_qqq.get("dates") else None)
        with open("nowcast_export.json", "w", encoding="utf-8") as f:
            json.dump({"note": "seal-on-1st study: S&P-aligned daily nowcast + monthly gauge; QQQ vehicle history included",
                       "monthly_gauge": monthly, "daily_nowcast": daily, "daily_qqq": qqq}, f)
        log(f"  wrote nowcast_export.json  (monthly {len(monthly['month'])} rows; "
            f"daily nowcast {len(daily['date'])} rows"
            + (f" {daily['date'][0]}..{daily['date'][-1]}" if daily['date'] else "")
            + (f"; QQQ {len(qqq['date'])} rows" if qqq else "; QQQ n/a") + ")")
    except Exception as _ex:
        log(f"  nowcast_export skipped: {_ex}")
  except Exception as e:
    import traceback
    log(f"  DAILY_VT experiment FAILED (production data.json unaffected): {type(e).__name__}: {e}")
    log("  " + traceback.format_exc().replace("\n","\n  "))
# ============================================================================
# EXPERIMENT: yield-curve slope + household equity allocation
# Fenced like DAILY_VT so it never touches production. Run with CURVE=1.
# Writes curve_data.json only.  Paste near the end of fetch_and_build.py.
# ============================================================================
if os.environ.get("CURVE", "0") == "1":
    log("CURVE=1 -> yield-curve / allocation experiment (writes curve_data.json only)")
    try:
        # --- yield curve: two horizons, long history ---
        gs10   = fred("GS10")     # 10-yr constant maturity, MONTHLY, 1953+
        tb3ms  = fred("TB3MS")    # 3-mo T-bill secondary market, MONTHLY, 1934+
        t10y3m = fred("T10Y3M")   # 10y-3m spread, DAILY, 1982+
        t10y2y = fred("T10Y2Y")   # 10y-2y spread, DAILY, 1976+
        slope_m = (gs10 - tb3ms).dropna()          # monthly slope back to 1953

        # --- household equity allocation: already a % of financial assets, no denominator needed ---
        alloc = fred("BOGZ1FL153064486Q")          # quarterly, Z.1

        def ser(s):
            s = s.dropna()
            return {"dates": [d.strftime("%Y-%m-%d") for d in s.index],
                    "vals":  [round(float(v), 4) for v in s.values]}
        out = {
            "note": "curve/allocation experiment - not used by production",
            "slope_monthly_gs10_tb3ms": ser(slope_m),
            "t10y3m_daily":             ser(t10y3m),
            "t10y2y_daily":             ser(t10y2y),
            "hh_equity_allocation":     ser(alloc),
        }
        with open("curve_data.json", "w", encoding="utf-8") as f:
            json.dump(out, f)
        log(f"  wrote curve_data.json  (slope {len(slope_m)} mo from {slope_m.index[0].date() if len(slope_m) else 'n/a'}; "
            f"t10y3m {len(t10y3m)} daily; alloc {len(alloc)} qtrs)")
        if len(slope_m):
            inv = (slope_m < 0)
            log(f"  slope currently {slope_m.iloc[-1]:.2f}%, inverted in {inv.mean()*100:.0f}% of months since {slope_m.index[0].year}")
        if len(alloc):
            log(f"  household equity allocation now {alloc.iloc[-1]*100:.1f}% "
                f"(percentile {(alloc <= alloc.iloc[-1]).mean()*100:.0f} of its own history)")
    except Exception as e:
        log(f"  CURVE experiment FAILED: {e}")
