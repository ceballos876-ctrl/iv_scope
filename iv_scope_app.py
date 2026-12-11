"""IV Scope · solo ticker. Datos en vivo vía yfinance (precio, cadena de opciones, historial)."""
import math, datetime as dt
import re, requests
import numpy as np, pandas as pd, streamlit as st, yfinance as yf
import plotly.graph_objects as go

st.set_page_config(page_title="IV Scope", page_icon="📈", layout="wide")
R = 0.04

# ---------- Matemática pura ----------
def N(x): return 0.5 * (1 + math.erf(x / math.sqrt(2)))
def sd(S, iv, d): return S * iv * math.sqrt(d / 365)  # movimiento ±1σ

def bs(t, S, K, d, v):
    """Black-Scholes: precio, delta, theta/día, vega/1pt, N(d2)."""
    T = max(d, 0.5) / 365; sq = v * math.sqrt(T)
    d1 = (math.log(S / K) + (R + v * v / 2) * T) / sq; d2 = d1 - sq; e = math.exp(-R * T); c = t == "C"
    pdf = math.exp(-d1 * d1 / 2) / math.sqrt(2 * math.pi)
    p = S * N(d1) - K * e * N(d2) if c else K * e * N(-d2) - S * N(-d1)
    th = (-S * pdf * v / (2 * math.sqrt(T)) - (1 if c else -1) * R * K * e * N(d2 if c else -d2)) / 365
    return dict(p=p, dl=N(d1) if c else N(d1) - 1, th=th, vg=S * pdf * math.sqrt(T) / 100, itm=N(d2) if c else N(-d2))

def mid(r):
    return (r.bid + r.ask) / 2 if r.bid > 0 and r.ask > 0 else float(r.lastPrice)

# ---------- Datos: normalizan ambas fuentes al mismo esquema ----------
# columnas: exp, dte, cp, strike, bid, ask, lastPrice, impliedVolatility, delta
UA = {"User-Agent": "Mozilla/5.0"}; RX = re.compile(r"^(.*?)(\d{6})([CP])(\d{8})$")

def finish(df):
    for c in ("strike", "bid", "ask", "lastPrice", "impliedVolatility", "delta"):
        df[c] = pd.to_numeric(df.get(c), errors="coerce")
    df[["bid", "ask", "lastPrice"]] = df[["bid", "ask", "lastPrice"]].fillna(0)
    if df.impliedVolatility.median() > 5: df["impliedVolatility"] /= 100  # por si viene en %
    df["dte"] = [(e - dt.date.today()).days for e in df.exp]
    return df[df.dte >= 2].reset_index(drop=True)

def load_cboe(tk):
    for sym in (tk, "_" + tk):  # los índices (SPX, VIX...) llevan prefijo _
        r = requests.get(f"https://cdn.cboe.com/api/global/delayed_quotes/options/{sym}.json", headers=UA, timeout=12)
        if r.status_code == 200: break
    else: raise ValueError("CBOE no lista este ticker")
    j = r.json()["data"]; rows = []
    for o in j.get("options", []):
        m = RX.match(o.get("option", ""))
        if m:
            _, ymd, cp, k = m.groups()
            rows.append(dict(exp=dt.date(2000 + int(ymd[:2]), int(ymd[2:4]), int(ymd[4:])), cp=cp, strike=int(k) / 1000,
                             bid=o.get("bid"), ask=o.get("ask"), lastPrice=o.get("last_trade_price"),
                             impliedVolatility=o.get("iv"), delta=o.get("delta")))
    if not rows: raise ValueError("CBOE sin contratos")
    return finish(pd.DataFrame(rows)), j.get("current_price") or j.get("close")

def load_yf_chain(tk):
    t = yf.Ticker(tk); today = dt.date.today()
    exps = {e: (dt.date.fromisoformat(e) - today).days for e in (t.options or [])}
    exps = {e: d for e, d in exps.items() if d >= 2}
    if not exps: raise ValueError("Yahoo sin opciones")
    pick = {min(exps, key=lambda x: abs(exps[x] - g)) for g in (7, 30, 90)}; rows = []
    for e in pick:
        ch = t.option_chain(e)
        for cp, df in (("C", ch.calls), ("P", ch.puts)):
            df = df.copy(); df["cp"] = cp; df["exp"] = dt.date.fromisoformat(e); rows.append(df)
    df = pd.concat(rows)[["exp", "cp", "strike", "bid", "ask", "lastPrice", "impliedVolatility"]]
    df["delta"] = np.nan
    return finish(df), None

def load_hist(tk):
    t = yf.Ticker(tk); h = t.history(period="1y")["Close"].dropna(); ev = None
    try:
        ed = t.calendar.get("Earnings Date")
        if ed: ev = (ed[0] - dt.date.today()).days
    except Exception: pass
    return h, ev if ev is not None and ev >= 0 else None

DOLT = "https://www.dolthub.com/api/v1alpha1/post-no-preference/options/master"
SRC = ("CBOE", "Yahoo Finance", "DoltHub (EOD)"); PEN = {"DoltHub (EOD)": 0.9}  # EOD: se prefiere intradía si hay empate

def dolt(q):
    """SQL contra DoltHub (post-no-preference/options) con paginación."""
    rows, tok = [], None
    for _ in range(12):
        p = {"q": q}
        if tok: p["page_token"] = tok
        j = requests.get(DOLT, params=p, headers=UA, timeout=25).json()
        if j.get("query_execution_status") not in ("Success", "RowLimit"): raise ValueError(str(j.get("query_execution_message", "error DoltHub"))[:150])
        rows += j.get("rows", []); tok = j.get("next_page_token")
        if not tok: break
    return pd.DataFrame(rows)

@st.cache_data(ttl=3600, show_spinner=False)
def dolt_date(): return str(dolt("SELECT MAX(date) AS d FROM volatility_history").iloc[0]["d"])[:10]

def load_dolt_chain(tk, S):
    d = dolt_date(); ex = dolt(f"SELECT DISTINCT expiration FROM option_chain WHERE date='{d}' AND act_symbol='{tk}'")
    if ex.empty: raise ValueError("DoltHub sin cadena para este ticker")
    today = dt.date.today(); ed = {str(e)[:10]: (dt.date.fromisoformat(str(e)[:10]) - today).days for e in ex.expiration}
    ed = {e: x for e, x in ed.items() if x >= 2}
    if not ed: raise ValueError("DoltHub sin vencimientos vigentes")
    pick = {min(ed, key=lambda e: abs(ed[e] - g)) for g in (7, 30, 90)}; inl = ",".join(f"'{e}'" for e in pick)
    r = dolt(f"SELECT expiration, strike, call_put, bid, ask, vol, delta FROM option_chain WHERE date='{d}' AND act_symbol='{tk}' "
             f"AND expiration IN ({inl}) AND strike BETWEEN {S*.7:.2f} AND {S*1.3:.2f}")
    if r.empty: raise ValueError("DoltHub sin contratos en el rango")
    df = pd.DataFrame(dict(exp=[dt.date.fromisoformat(str(e)[:10]) for e in r.expiration], cp=["C" if str(c).lower().startswith("c") else "P" for c in r.call_put],
                           strike=r.strike, bid=r.bid, ask=r.ask, impliedVolatility=r.vol, delta=r.delta)); df["lastPrice"] = 0.0
    return finish(df), None

def load_dolt_vol(tk):
    """IV actual y rango anual de IV (para IV Rank real)."""
    r = dolt(f"SELECT * FROM volatility_history WHERE date='{dolt_date()}' AND act_symbol='{tk}'")
    if r.empty: raise ValueError("DoltHub sin volatilidad para este ticker")
    x = r.iloc[0]; f = lambda k: float(x[k])
    return dict(iv=f("iv_current"), hi=f("iv_year_high"), lo=f("iv_year_low"), hv=f("hv_current"))

@st.cache_data(ttl=21600, show_spinner=False)
def load_fa(tk, key):
    """FlashAlpha (plan gratis: 5 llamadas/día) -> se cachea 6 h."""
    r = requests.get(f"https://lab.flashalpha.com/v1/stock/{tk}/summary", headers={"X-Api-Key": key}, timeout=15)
    if r.status_code == 401: raise ValueError("API key inválida")
    if r.status_code == 429: raise ValueError("límite diario alcanzado")
    r.raise_for_status(); return r.json()

@st.cache_data(ttl=300, show_spinner=False)
def load_all(tk):
    out = {}
    try: out["hist"] = load_hist(tk)
    except Exception as ex: out["hist"] = str(ex)
    S_y = float(out["hist"][0].iloc[-1]) if not isinstance(out["hist"], str) and len(out["hist"][0]) else None
    for name, fn in (("CBOE", load_cboe), ("Yahoo Finance", load_yf_chain), ("DoltHub (EOD)", lambda t: load_dolt_chain(t, S_y))):
        try: out[name] = fn(tk)
        except Exception as ex: out[name] = str(ex)
    try: out["dvol"] = load_dolt_vol(tk)
    except Exception: out["dvol"] = None
    return out

def atm_iv(df, S):
    v = []
    for cp in "CP":
        d = df[(df.cp == cp) & (df.impliedVolatility > 0.01)]
        if len(d): v.append(float(d.iloc[(d.strike - S).abs().argmin()].impliedVolatility))
    return float(np.mean(v)) if v else None

def quality(df, S, n_exp):
    """0-1: IV válida y cotización bidireccional cerca del ATM (60%), griegas reales (20%), amplitud de vencimientos (20%)."""
    w = df[df.dte.between(15, 60) & df.strike.between(S * .9, S * 1.1)]
    if w.empty: return 0.0
    ok = ((w.impliedVolatility > .01) & (w.bid > 0) & (w.ask > 0)).mean()
    return float(.6 * ok + .2 * df.delta.notna().mean() + .2 * min(n_exp / 12, 1))

def build(tk, pref):
    A = load_all(tk)
    if isinstance(A["hist"], str) or len(A["hist"][0]) < 40: raise ValueError("Sin historial de precios (Yahoo): " + str(A["hist"])[:120])
    hist, ev = A["hist"]; S_y = float(hist.iloc[-1]); srcs = {}
    for n in SRC:
        if isinstance(A[n], str): srcs[n] = (None, A[n]); continue
        df, sp = A[n]; S = float(sp) if sp else S_y
        srcs[n] = (dict(df=df, S=S, q=quality(df, S, len(yf.Ticker(tk).options or []) if n == "Yahoo Finance" else df.exp.nunique()) * PEN.get(n, 1)), None)
    ok = {n: v[0] for n, v in srcs.items() if v[0]}
    if not ok: raise ValueError("; ".join(f"{n}: {v[1]}" for n, v in srcs.items()))
    if pref in ok: use, why = pref, "elegida manualmente"
    else:
        use = max(ok, key=lambda n: (ok[n]["q"], n == "CBOE")); why = "mayor calidad de datos" if len(ok) > 1 else "única fuente disponible"
    return dict(dvol=A.get("dvol"), src=use, why=why, S=ok[use]["S"], df=ok[use]["df"], hist=hist, ev=ev, quals={n: v[0]["q"] if v[0] else 0 for n, v in srcs.items()},
                errs={n: v[1] for n, v in srcs.items() if v[1]}, cross={n: atm_iv(v["df"][v["df"].dte.sub(30).abs() == v["df"].dte.sub(30).abs().min()], v["S"]) for n, v in ok.items()})

# ---------- UI ----------
st.title("IV Scope")
tk = st.text_input("Ticker", "NVDA", max_chars=10).strip().upper()
if not tk: st.stop()
if not re.fullmatch(r"[A-Z.\-]{1,8}", tk): st.error("Ticker inválido."); st.stop()
pref = st.sidebar.radio("Fuente de datos", ["Automática", *SRC])
try: fa_key = st.secrets.get("FLASHALPHA_API_KEY", "")
except Exception: fa_key = ""
fa_key = fa_key or st.sidebar.text_input("API key FlashAlpha (opcional)", type="password")
try:
    with st.spinner("Descargando datos de mercado..."): D = build(tk, pref)
except Exception as ex:
    st.error(f"No se pudo analizar {tk}: {ex}"); st.stop()

S, ev, df, hist = D["S"], D["ev"], D["df"], D["hist"]
lr = np.log(hist / hist.shift(1)).dropna(); rv_roll = (lr.rolling(20).std() * math.sqrt(252)).dropna(); rv = float(rv_roll.iloc[-1])
exps = sorted(df.exp.unique(), key=lambda e: e); pick = {}
for g in (7, 30, 90):
    e = min(exps, key=lambda x: abs((x - dt.date.today()).days - g)); pick[e] = (e - dt.date.today()).days
pts = [(d, atm_iv(df[df.exp == e], S)) for e, d in sorted(pick.items(), key=lambda x: x[1])]; pts = [p for p in pts if p[1]]
if len(pts) < 2: st.error("IV no disponible en esta fuente (¿mercado cerrado o sin liquidez?). Prueba otra fuente en la barra lateral."); st.stop()
e30 = min(pick, key=lambda x: abs(pick[x] - 30)); ch = df[df.exp == e30]; calls, puts = ch[ch.cp == "C"], ch[ch.cp == "P"]
D.update(d30=pick[e30], ret=float(hist.iloc[-1] / hist.iloc[-6] - 1), rv_roll=rv_roll)
dtes = np.array([p[0] for p in pts], float); ivs = np.array([p[1] for p in pts])
ivT = lambda d: float(np.interp(d, dtes, ivs))
iv_s, iv_l, iv30 = ivs[0], ivs[-1], ivT(30)
dv = D.get("dvol")
if dv and dv["hi"] > dv["lo"]: ivp = (dv["iv"] - dv["lo"]) / (dv["hi"] - dv["lo"]) * 100; ivp_lbl = "IV Rank (DoltHub)"
else: ivp = float((rv_roll < iv30).mean() * 100); ivp_lbl = "IV Percentil (proxy)"
spr = (iv30 - rv) * 100
tsn = "Backwardation" if iv_s > iv_l * 1.03 else "Contango" if iv_s < iv_l * 0.97 else "Plana"
st.caption(f"Fuente: **{D['src']}** ({D['why']})")
with st.expander("Calidad de las fuentes"):
    for n, q in D["quals"].items(): st.write(f"{n}: calidad {q*100:.0f}/100" + (f" · error: {D['errs'][n]}" if n in D["errs"] else "") + (f" · IV₃₀ ATM {D['cross'][n]*100:.1f}%" if D["cross"].get(n) else ""))
    cv = [v for v in D["cross"].values() if v]
    if len(cv) == 2 and abs(cv[0] - cv[1]) / max(cv) > .15: st.warning("Las fuentes difieren más de 15% en IV₃₀ ATM: verifica con tu plataforma.")

fa = None
if fa_key:
    try: fa = load_fa(tk, fa_key)
    except Exception as ex: st.caption(f"FlashAlpha: {ex}")
if fa:
    v, x = fa.get("volatility") or {}, fa.get("exposure") or {}
    st.caption(f"FlashAlpha: ATM IV {v.get('atm_iv')}% · HV₂₀ {v.get('hv_20')}% · régimen gamma {x.get('regime')} · gamma flip {x.get('gamma_flip')}")
# Skew 25Δ en el vencimiento ~30d
def d25(df, t):
    df = df[df.impliedVolatility > 0.01].copy()
    df = df[df.strike < S] if t == "P" else df[df.strike > S]
    if df.empty: return None
    df["dl"] = [r.delta if pd.notna(r.delta) else bs(t, S, r.strike, D["d30"], r.impliedVolatility)["dl"] for r in df.itertuples()]
    return float(df.iloc[(df.dl - (-0.25 if t == "P" else 0.25)).abs().argmin()].impliedVolatility)
ivp25, ivc25 = d25(puts, "P"), d25(calls, "C")
fs = ((fa or {}).get("volatility") or {}).get("skew_25d")
if not (ivp25 and ivc25) and isinstance(fs, dict) and fs.get("put_25d_iv") and fs.get("call_25d_iv"): ivp25, ivc25 = fs["put_25d_iv"] / 100, fs["call_25d_iv"] / 100
skw = (ivp25 - ivc25) * 100 if ivp25 and ivc25 else 0
sk = "Put Skew" if skw > 4 else "Call Skew" if skw < -1.5 else "Neutral"

# Header + semáforo
if tsn == "Backwardation" and ivp >= 50: lab, col = "Régimen de alta incertidumbre · Backwardation", "🔴"
elif tsn == "Contango" and ivp <= 40: lab, col = "Compresión de volatilidad · Contango", "🟢"
else: lab, col = f"Régimen intermedio · {tsn}", "🟡"
c = st.columns(5)
c[0].metric("Spot", f"${S:,.2f}", f"{D['ret']*100:+.1f}% 5d"); c[1].metric("IV₃₀", f"{iv30*100:.1f}%")
c[2].metric(ivp_lbl, f"{ivp:.0f}"); c[3].metric("RV₂₀", f"{rv*100:.1f}%"); c[4].metric("IV − RV", f"{spr:+.1f} pts")
st.subheader(f"{col} {lab}")

# Cono
Dm = 90; t = np.linspace(1, Dm, 60); s1 = np.array([sd(S, ivT(x), x) for x in t])
fig = go.Figure()
for k, a in ((2, .15), (1, .3)):
    fig.add_trace(go.Scatter(x=np.r_[t, t[::-1]], y=np.r_[S + k * s1, (S - k * s1)[::-1]], fill="toself", mode="none",
                             fillcolor=f"rgba(56,189,248,{a})", name=f"±{k}σ ({'68' if k == 1 else '95'}%)"))
fig.add_hline(y=S, line_dash="dot", annotation_text="Spot")
# Contrato de ejemplo: call ~5% OTM a ~30d con prima real
K1 = float(calls.iloc[(calls.strike - S * 1.05).abs().argmin()].strike)
if K1: fig.add_hline(y=K1, line_color="orange", annotation_text=f"Strike {K1:g}")
fig.update_layout(height=380, xaxis_title="DTE", yaxis_title="Precio", margin=dict(t=20), legend=dict(orientation="h"))
st.markdown("##### Cono de probabilidad"); st.plotly_chart(fig, use_container_width=True)

a, b = st.columns(2)
f2 = go.Figure(go.Scatter(x=dtes, y=ivs * 100, mode="lines+markers")); f2.update_layout(height=300, xaxis_title="DTE", yaxis_title="IV %", margin=dict(t=20))
a.markdown("##### Term structure"); a.plotly_chart(f2, use_container_width=True)
cs, ps = calls[calls.strike > S], puts[puts.strike < S]
sg = pd.concat([ps, cs]); sg = sg[(sg.impliedVolatility > 0.01) & sg.strike.between(S * .8, S * 1.2)]
f3 = go.Figure(go.Scatter(x=sg.strike, y=sg.impliedVolatility * 100, mode="lines+markers")); f3.add_vline(x=S, line_dash="dot")
f3.update_layout(height=300, xaxis_title="Strike", yaxis_title="IV %", margin=dict(t=20))
b.markdown("##### Volatility skew (OTM)"); b.plotly_chart(f3, use_container_width=True)

# Narrativa
m7, m30, r7 = sd(S, ivT(7), 7), sd(S, iv30, 30), sd(S, rv, 7)
st.markdown("### Diagnóstico")
st.markdown(f"**Qué descuenta el mercado.** IV₃₀ {iv30*100:.1f}% implica ±${m30:,.2f} (±{m30/S*100:.1f}%) a 30 días; ±2σ: ${S-2*m30:,.2f} – ${S+2*m30:,.2f}. "
            f"A 7 días ±${m7:,.2f} frente a ±${r7:,.2f} según la RV₂₀ ({rv*100:.1f}%): "
            + ("el mercado descuenta más movimiento del observado (prima de riesgo)." if m7 > r7 * 1.1 else "menos movimiento del observado; opciones potencialmente baratas." if m7 < r7 * .9 else "un movimiento en línea con lo reciente.")
            + (" Opciones **caras**: sesgo a reversión e IV crush." if ivp >= 70 or spr > 8 else " Opciones **baratas** vs. su historia: posible expansión de volatilidad." if ivp <= 30 and spr < 3 else " Precio de volatilidad en zona intermedia."))
st.markdown(f"**Term structure.** IV {dtes[0]:.0f}d {iv_s*100:.1f}% vs {dtes[-1]:.0f}d {iv_l*100:.1f}%: **{tsn}**. "
            + ("Curva invertida: el mercado paga protección ante un catalizador; tras el evento la IV corta suele colapsar." if tsn == "Backwardation" else "Calma relativa a corto plazo; la incertidumbre se concentra en plazos largos." if tsn == "Contango" else "Sin sesgo temporal relevante."))
if ivp25 and ivc25:
    st.markdown(f"**Skew.** Put 25Δ {ivp25*100:.1f}% vs Call 25Δ {ivc25*100:.1f}% ({skw:+.1f} pts): **{sk}**. "
                + ("Hay demanda de cobertura bajista; un rebote reciente tiene poco respaldo institucional y puede ser una trampa." if sk == "Put Skew" else "Predomina la especulación alcista en calls OTM; un alza con este flujo es vulnerable a un desarme brusco." if sk == "Call Skew" else "Sin sesgo direccional marcado; el rebote no está contradicho por la cobertura."))
st.markdown("**Riesgo de evento.** " + (f"Próximos resultados en **{ev} días**. " + ("Con IV elevada, el IV crush posterior puede anular una dirección correcta." if ivp >= 60 or tsn == "Backwardation" else "La IV aún no luce inflada; el riesgo es de salto de precio.") if ev is not None else "No se detecta un evento de resultados próximo."))

# Contrato de ejemplo con precios reales
try:
    r1 = calls[calls.strike == K1].iloc[0]; K2 = float(calls.iloc[(calls.strike - K1 * 1.05).abs().argmin()].strike)
    r2 = calls[calls.strike == K2].iloc[0]; p1, p2 = mid(r1), mid(r2); iv1 = float(r1.impliedVolatility) or iv30
    g = bs("C", S, K1, D["d30"], iv1); deb = p1 - p2
    st.markdown(f"### Contrato de ejemplo: Call {K1:g} · {D['d30']} DTE")
    st.table(pd.DataFrame({"Métrica": ["Distancia al strike", "Breakeven", "Prob. ITM N(d₂)", "Delta", "Theta/día", "Vega/pt IV",
                                      f"Debit spread {K1:g}/{K2:g}"],
        "Valor": [f"{(K1/S-1)*100:.2f}%", f"${K1+p1:,.2f}", f"{g['itm']*100:.1f}%", f"{g['dl']:.3f}", f"${g['th']*100:.2f}", f"${g['vg']*100:.2f}",
                  f"Débito ${deb:.2f} (vs ${p1:.2f}), máx. ganancia ${K2-K1-deb:.2f}, breakeven ${K1+deb:.2f}"]}))
    if ivp > 80: st.warning("IV Percentil > 80: el call simple paga volatilidad cara y expone a IV crush. Considera el vertical (debit) spread.")
except Exception:
    st.info("No fue posible armar el contrato de ejemplo con la cadena actual.")
st.caption("IV Rank real si DoltHub tiene el ticker; si no, el IV Percentil es un proxy (IV actual vs. RV₂₀ de 1 año). CBOE y Yahoo con ~15 min de retraso; DoltHub es cierre diario. Uso educativo, no es asesoría de inversión.")
