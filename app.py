# -*- coding: utf-8 -*-
"""Gold AI Assistant — مستقل MVP 0.1

This application is an analysis/research prototype. It does NOT connect to a broker,
place orders, or claim to provide live market/news data. Historical CSV data is required.
"""
from __future__ import annotations

from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo
import json
import warnings

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

APP_DIR = Path(__file__).resolve().parent
MODEL_DIR = APP_DIR / "models"
MODEL_DIR.mkdir(exist_ok=True)
MODEL_PATH = MODEL_DIR / "gold_xauusd_rf.joblib"
META_PATH = MODEL_DIR / "gold_xauusd_rf_meta.json"

st.set_page_config(page_title="دستیار هوشمند طلا", page_icon="🟡", layout="wide", initial_sidebar_state="expanded")
st.markdown("""
<style>
html, body, [class*="css"] { direction: rtl; }
[data-testid="stAppViewContainer"] { background: #0b1220; }
[data-testid="stHeader"] { background: rgba(0,0,0,0); }
.block-container { padding-top: 1.1rem; padding-bottom: 2rem; max-width: 1500px; }
h1,h2,h3,p,label,span,div { text-align: right; }
.small-muted { color:#9ca3af; font-size:0.88rem; }
.card { background:#111c2f; border:1px solid #263650; border-radius:14px; padding:14px 16px; }
.warning { background:#3a2d12; border:1px solid #9a7625; border-radius:12px; padding:14px; color:#ffefbd; }
.good { background:#102f2a; border:1px solid #247a62; border-radius:12px; padding:12px; color:#d5fff2; }
.bad { background:#351b25; border:1px solid #8b3c54; border-radius:12px; padding:12px; color:#ffe0e8; }
.stButton>button { border-radius:10px; min-height:2.6rem; }
</style>
""", unsafe_allow_html=True)

FEATURES = ["ret1", "ret3", "ret6", "rsi14", "ema10_gap", "ema20_gap", "ema50_gap", "ema100_gap", "ema10_20", "ema20_50", "atr_pct", "adx14", "di_diff", "body_atr", "range_atr", "vol_change"]


def calc_indicators(data: pd.DataFrame) -> pd.DataFrame:
    d = data.copy()
    close = d["close"].astype(float)
    high = d["high"].astype(float)
    low = d["low"].astype(float)
    open_ = d["open"].astype(float)
    for n in (10, 20, 50, 100):
        d[f"ema{n}"] = close.ewm(span=n, adjust=False).mean()
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1/14, adjust=False, min_periods=14).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1/14, adjust=False, min_periods=14).mean()
    rs = gain / loss.replace(0, np.nan)
    d["rsi14"] = (100 - (100 / (1 + rs))).fillna(50)
    prev_close = close.shift(1)
    tr = pd.concat([(high-low), (high-prev_close).abs(), (low-prev_close).abs()], axis=1).max(axis=1)
    d["atr14"] = tr.ewm(alpha=1/14, adjust=False, min_periods=14).mean()
    up = high.diff()
    down = -low.diff()
    plus_dm = pd.Series(np.where((up > down) & (up > 0), up, 0.0), index=d.index)
    minus_dm = pd.Series(np.where((down > up) & (down > 0), down, 0.0), index=d.index)
    atr_safe = d["atr14"].replace(0, np.nan)
    plus_di = 100 * plus_dm.ewm(alpha=1/14, adjust=False, min_periods=14).mean() / atr_safe
    minus_di = 100 * minus_dm.ewm(alpha=1/14, adjust=False, min_periods=14).mean() / atr_safe
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    d["adx14"] = dx.ewm(alpha=1/14, adjust=False, min_periods=14).mean().fillna(0)
    d["plus_di"] = plus_di.fillna(0)
    d["minus_di"] = minus_di.fillna(0)
    d["di_diff"] = d["plus_di"] - d["minus_di"]
    d["atr_pct"] = d["atr14"] / close.replace(0, np.nan) * 100
    d["ret1"] = close.pct_change(1) * 100
    d["ret3"] = close.pct_change(3) * 100
    d["ret6"] = close.pct_change(6) * 100
    for n in (10, 20, 50, 100):
        d[f"ema{n}_gap"] = (close / d[f"ema{n}"] - 1) * 100
    d["ema10_20"] = (d["ema10"] / d["ema20"] - 1) * 100
    d["ema20_50"] = (d["ema20"] / d["ema50"] - 1) * 100
    d["body_atr"] = (close - open_).abs() / d["atr14"].replace(0, np.nan)
    d["range_atr"] = (high - low) / d["atr14"].replace(0, np.nan)
    if "volume" in d.columns:
        vol = pd.to_numeric(d["volume"], errors="coerce")
        d["vol_change"] = vol.pct_change().replace([np.inf, -np.inf], np.nan).fillna(0).clip(-5, 5)
    else:
        d["vol_change"] = 0.0
    return d.replace([np.inf, -np.inf], np.nan)


def normalize_csv(raw: pd.DataFrame) -> pd.DataFrame:
    d = raw.copy()
    d.columns = [str(c).strip().lower() for c in d.columns]
    aliases = {"datetime":"time", "date":"time", "timestamp":"time", "tick_volume":"volume"}
    d = d.rename(columns={k:v for k,v in aliases.items() if k in d.columns and v not in d.columns})
    required = ["open", "high", "low", "close"]
    missing = [c for c in required if c not in d.columns]
    if missing:
        raise ValueError("ستون‌های ضروری وجود ندارند: " + ", ".join(missing))
    if "time" in d.columns:
        d["time"] = pd.to_datetime(d["time"], errors="coerce")
        d = d.dropna(subset=["time"]).sort_values("time")
    for col in required + (["volume"] if "volume" in d.columns else []):
        d[col] = pd.to_numeric(d[col], errors="coerce")
    d = d.dropna(subset=required).reset_index(drop=True)
    if (d["high"] < d["low"]).any():
        raise ValueError("در CSV حداقل یک کندل دارای High کمتر از Low است؛ فایل را بررسی کنید.")
    return d


def market_state(row: pd.Series) -> tuple[str, str]:
    adx = float(row.get("adx14", 0) or 0)
    di = float(row.get("di_diff", 0) or 0)
    e20_50 = float(row.get("ema20_50", 0) or 0)
    if adx >= 25 and di > 0 and e20_50 > 0:
        return "روند صعودی قوی", "success"
    if adx >= 25 and di < 0 and e20_50 < 0:
        return "روند نزولی قوی", "error"
    if adx < 18:
        return "احتمال رنج / کم‌قدرت", "warning"
    if di > 0:
        return "تمایل صعودی، هنوز قطعی نیست", "info"
    if di < 0:
        return "تمایل نزولی، هنوز قطعی نیست", "info"
    return "بدون جهت روشن", "secondary"


def model_status() -> tuple[bool, object | None, dict]:
    if not MODEL_PATH.exists() or not META_PATH.exists():
        return False, None, {}
    try:
        import joblib
        model = joblib.load(MODEL_PATH)
        meta = json.loads(META_PATH.read_text(encoding="utf-8"))
        return True, model, meta
    except Exception:
        return False, None, {}


def fmt_num(x, digits=2):
    try:
        return f"{float(x):,.{digits}f}"
    except Exception:
        return "—"

# Header and navigation
st.title("🟡 دستیار هوشمند معاملات طلا")
st.caption("XAUUSD | نسخه مستقل ۰.۱ | داشبورد موبایل‌پسند برای تحلیل، یادگیری آزمایشی و مدیریت معامله")
now_iran = datetime.now(ZoneInfo("Asia/Tehran")).strftime("%Y-%m-%d  %H:%M:%S")
now_berlin = datetime.now(ZoneInfo("Europe/Berlin")).strftime("%Y-%m-%d  %H:%M:%S")
col_clock1, col_clock2 = st.columns(2)
col_clock1.metric("ساعت ایران", now_iran)
col_clock2.metric("ساعت آلمان", now_berlin)

st.markdown("""<div class="warning"><b>محدودیت مهم این نسخه:</b> هنوز به قیمت زنده، تقویم اقتصادی، خبرگزاری‌ها یا حساب MT5 متصل نیست. تحلیل تکنیکال فقط بر اساس CSV بارگذاری‌شده انجام می‌شود. هیچ معامله‌ای باز یا بسته نمی‌شود و سیگنال این نسخه تضمین سود نیست.</div>""", unsafe_allow_html=True)

with st.sidebar:
    st.header("کنترل پنل")
    page = st.radio("بخش موردنظر", ["داشبورد اصلی", "تحلیل تکنیکال", "آموزش مدل آزمایشی", "اخبار و رویدادها", "مدیریت معامله", "راهنمای نصب و داده"])
    st.divider()
    st.subheader("بارگذاری داده بازار")
    uploaded = st.file_uploader("فایل CSV کندل‌های XAUUSD", type=["csv"], help="ستون‌های اجباری: open, high, low, close. ستون time و volume اختیاری‌اند.")
    st.caption("پیشنهاد شروع: کندل‌های ۵ دقیقه‌ای XAUUSD و حداقل ۱۰۰۰ ردیف برای بررسی اولیه.")

if "events" not in st.session_state:
    st.session_state.events = []
if "trade_log" not in st.session_state:
    st.session_state.trade_log = []

raw_data = None
indicator_data = None
if uploaded is not None:
    try:
        raw_data = normalize_csv(pd.read_csv(uploaded))
        if len(raw_data) < 120:
            st.warning("تعداد کندل‌ها کم است؛ شاخص‌ها و خروجی تحلیلی ممکن است قابل اتکا نباشند.")
        indicator_data = calc_indicators(raw_data)
    except Exception as exc:
        st.error(f"خطا در خواندن فایل: {exc}")

model_ready, model, model_meta = model_status()

def show_dashboard():
    if indicator_data is None or indicator_data.empty:
        st.info("برای شروع، فایل CSV کندل‌های XAUUSD را از ستون سمت راست بارگذاری کنید. برنامه بدون داده ساختگی، وضعیت بازار را حدس نمی‌زند.")
        st.markdown("#### اجزای طراحی‌شده")
        a,b,c = st.columns(3)
        a.markdown('<div class="card"><b>۱. موتور تکنیکال</b><br>روند، قدرت حرکت، نوسان، RSI، میانگین‌ها و ساختار کندل.</div>', unsafe_allow_html=True)
        b.markdown('<div class="card"><b>۲. موتور خبر و فدرال رزرو</b><br>ثبت رویدادها، زمان ایران، اهمیت، انتظار و نتیجه واقعی؛ اتصال زنده در مرحله بعد.</div>', unsafe_allow_html=True)
        c.markdown('<div class="card"><b>۳. موتور یادگیری</b><br>آموزش آزمایشی روی تاریخچه با جداسازی زمانی داده آموزش و آزمون.</div>', unsafe_allow_html=True)
        return
    last = indicator_data.iloc[-1]
    state, _ = market_state(last)
    m1,m2,m3,m4 = st.columns(4)
    m1.metric("آخرین Close", fmt_num(last["close"]))
    m2.metric("وضعیت بازار", state)
    m3.metric("RSI 14", fmt_num(last["rsi14"],1))
    m4.metric("ADX 14", fmt_num(last["adx14"],1))
    st.subheader("نمای کلی XAUUSD")
    st.write(f"تعداد کندل‌های بارگذاری‌شده: **{len(indicator_data):,}**")
    st.write("این وضعیت از داده تاریخی فایل استخراج شده و به معنای پیش‌بینی قطعی جهت کندل بعدی نیست.")
    if model_ready:
        st.success("مدل یادگیری آزمایشی قبلاً آموزش داده شده و روی این دستگاه ذخیره شده است.")
    else:
        st.warning("مدل هنوز آموزش ندیده است. برای آموزش، به بخش «آموزش مدل آزمایشی» بروید.")
    show_chart(indicator_data, 250)


def show_chart(d: pd.DataFrame, max_rows: int = 400):
    view = d.tail(max_rows).copy()
    x = view["time"] if "time" in view.columns else list(range(len(view)))
    fig = go.Figure()
    fig.add_trace(go.Candlestick(x=x, open=view["open"], high=view["high"], low=view["low"], close=view["close"], name="XAUUSD"))
    for n in (10,20,50,100):
        fig.add_trace(go.Scatter(x=x, y=view[f"ema{n}"], mode="lines", name=f"EMA {n}", line={"width":1.2}))
    fig.update_layout(height=520, template="plotly_dark", xaxis_rangeslider_visible=False, margin={"l":10,"r":10,"t":30,"b":10}, legend={"orientation":"h","y":1.02,"x":0})
    st.plotly_chart(fig, use_container_width=True)

if page == "داشبورد اصلی":
    show_dashboard()

elif page == "تحلیل تکنیکال":
    st.header("تحلیل تکنیکال چندعاملی")
    if indicator_data is None or indicator_data.empty:
        st.info("ابتدا فایل CSV را از نوار سمت راست بارگذاری کنید.")
    else:
        last = indicator_data.iloc[-1]
        state, state_type = market_state(last)
        st.subheader("وضعیت فعلی آخرین کندل فایل")
        if state_type == "success": st.success(state)
        elif state_type == "error": st.error(state)
        elif state_type == "warning": st.warning(state)
        else: st.info(state)
        cols = st.columns(5)
        for col, label, key in zip(cols, ["RSI 14","ADX 14","DI+","DI-","ATR 14"], ["rsi14","adx14","plus_di","minus_di","atr14"]):
            col.metric(label, fmt_num(last[key],2))
        st.markdown("#### خوانش عوامل")
        checks = [
            ("جهت DI", "مثبت" if last["di_diff"] > 0 else "منفی" if last["di_diff"] < 0 else "خنثی"),
            ("قدرت روند", "قوی‌تر" if last["adx14"] >= 25 else "ضعیف / نامشخص" if last["adx14"] < 18 else "میانه"),
            ("جایگاه نسبت به EMA50", "بالا" if last["close"] > last["ema50"] else "پایین"),
            ("نوسان نسبت به قیمت", fmt_num(last["atr_pct"],3) + "%"),
            ("مومنتوم RSI", "بالای ۵۰" if last["rsi14"] > 50 else "پایین ۵۰"),
        ]
        st.table(pd.DataFrame(checks, columns=["عامل", "خوانش"]))
        if model_ready and model is not None:
            try:
                xrow = last[FEATURES].to_frame().T.fillna(0)
                proba = model.predict_proba(xrow)[0]
                classes = list(model.classes_)
                label = classes[int(np.argmax(proba))]
                mapping = {-1:"تمایل نزولی", 0:"خنثی / بدون برتری روشن", 1:"تمایل صعودی"}
                st.subheader("خروجی مدل یادگیری آزمایشی")
                st.write(f"**نتیجه مدل:** {mapping.get(int(label), str(label))}")
                pc = st.columns(len(classes))
                for c, cls, p in zip(pc, classes, proba):
                    c.metric(mapping.get(int(cls),str(cls)), f"{p*100:.1f}%")
                st.caption("این احتمال‌ها فقط خروجی مدل آموزش‌دیده روی داده‌ای هستند که خودتان وارد کرده‌اید؛ احتمال سود معامله نیستند.")
            except Exception as exc:
                st.warning(f"مدل موجود روی این قالب داده قابل اجرا نبود: {exc}")
        else:
            st.warning("هنوز مدل آموزش ندیده؛ فعلاً فقط شاخص‌ها و وضعیت بازار نمایش داده می‌شود. سیستم سیگنال قطعی صادر نمی‌کند.")
        show_chart(indicator_data, 500)

elif page == "آموزش مدل آزمایشی":
    st.header("آموزش مدل اختصاصی روی تاریخچه XAUUSD")
    st.markdown("مدل از ویژگی‌های کندل‌ها و شاخص‌ها الگو یاد می‌گیرد؛ قانون ورود ثابت EMA کراس نیست. برای ساخت برچسب آموزشی، نتیجه حرکت قیمت در چند کندل آینده با ATR مقایسه می‌شود.")
    if indicator_data is None or indicator_data.empty:
        st.info("ابتدا CSV تاریخچه XAUUSD را بارگذاری کنید.")
    else:
        c1,c2,c3 = st.columns(3)
        horizon = c1.selectbox("افق پیش‌بینی (تعداد کندل آینده)", [3,5,8,12], index=0)
        atr_mult = c2.slider("حداقل حرکت برای تعریف جهت (ضریب ATR)", 0.3, 2.0, 0.7, 0.1)
        train_share = c3.slider("سهم داده آموزش", 0.60, 0.90, 0.80, 0.05)
        st.caption("مثلاً با تایم‌فریم ۵ دقیقه و افق ۳ کندل، هدف آموزشی تغییر قیمت طی حدود ۱۵ دقیقه است.")
        if st.button("آموزش و ارزیابی زمانی مدل", type="primary", use_container_width=True):
            with st.spinner("در حال آماده‌سازی داده و آموزش مدل..."):
                try:
                    from sklearn.ensemble import RandomForestClassifier
                    from sklearn.metrics import accuracy_score, balanced_accuracy_score, classification_report
                    import joblib
                    d = indicator_data.copy()
                    future_ret = (d["close"].shift(-horizon) - d["close"])
                    threshold = d["atr14"] * atr_mult
                    d["target"] = np.select([future_ret > threshold, future_ret < -threshold], [1,-1], default=0)
                    clean = d.dropna(subset=FEATURES + ["target"]).copy()
                    clean = clean.replace([np.inf,-np.inf], np.nan).dropna(subset=FEATURES)
                    if len(clean) < 500:
                        raise ValueError(f"فقط {len(clean)} ردیف آموزشی معتبر وجود دارد. حداقل ۵۰۰ ردیف پیشنهاد می‌شود؛ بهتر است تاریخچه بیشتری بارگذاری کنید.")
                    split = int(len(clean) * train_share)
                    train, test = clean.iloc[:split], clean.iloc[split:]
                    if train["target"].nunique() < 2 or test["target"].nunique() < 2:
                        raise ValueError("در بخش آموزش یا آزمون فقط یک کلاس وجود دارد. افق یا ضریب ATR را تغییر دهید یا داده بیشتری اضافه کنید.")
                    clf = RandomForestClassifier(n_estimators=350, max_depth=7, min_samples_leaf=8, class_weight="balanced_subsample", random_state=42, n_jobs=-1)
                    clf.fit(train[FEATURES], train["target"].astype(int))
                    pred = clf.predict(test[FEATURES])
                    acc = accuracy_score(test["target"], pred)
                    bacc = balanced_accuracy_score(test["target"], pred)
                    joblib.dump(clf, MODEL_PATH)
                    meta = {"trained_at": datetime.now().astimezone().isoformat(), "rows": int(len(clean)), "train_rows": int(len(train)), "test_rows": int(len(test)), "horizon": int(horizon), "atr_mult": float(atr_mult), "train_share": float(train_share), "features": FEATURES, "accuracy": float(acc), "balanced_accuracy": float(bacc), "warning": "Experimental model; not a validated trading strategy."}
                    META_PATH.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
                    st.success("آموزش تمام شد؛ مدل در پوشه models همین پروژه ذخیره شد.")
                    q1,q2,q3 = st.columns(3)
                    q1.metric("تعداد ردیف معتبر", f"{len(clean):,}")
                    q2.metric("Accuracy آزمون", f"{acc*100:.1f}%")
                    q3.metric("Balanced accuracy", f"{bacc*100:.1f}%")
                    st.text("گزارش طبقه‌بندی روی بخش آزمون زمانی:")
                    st.code(classification_report(test["target"], pred, zero_division=0))
                    st.warning("این ارزیابی اولیه است، نه بک‌تست معاملاتی. هنوز کارمزد، اسپرد، لغزش قیمت، منطق ورود/خروج و ریسک معاملات شبیه‌سازی نشده‌اند. برای استفاده واقعی باید Walk-forward و Paper Trading انجام شود.")
                except Exception as exc:
                    st.error(f"آموزش انجام نشد: {exc}")
        if model_ready:
            st.info(f"مدل ذخیره‌شده موجود است. زمان آموزش: {model_meta.get('trained_at','نامشخص')} | افق: {model_meta.get('horizon','—')} کندل | ردیف‌ها: {model_meta.get('rows','—')}")
            if st.button("حذف مدل ذخیره‌شده از این پروژه"):
                MODEL_PATH.unlink(missing_ok=True); META_PATH.unlink(missing_ok=True)
                st.success("مدل ذخیره‌شده حذف شد. برای به‌روزرسانی صفحه را دوباره بارگذاری کنید.")

elif page == "اخبار و رویدادها":
    st.header("مرکز اخبار، فدرال رزرو و رویدادهای اقتصادی")
    st.markdown("در این نسخه رویدادها به‌صورت دستی وارد می‌شوند. اتصال خودکار به تقویم اقتصادی، خبرگزاری‌ها و سخنرانی‌های Fed هنوز فعال نشده است؛ برنامه خبر زنده یا نتیجه واقعی را جعل نمی‌کند.")
    with st.form("event_form", clear_on_submit=True):
        name = st.text_input("عنوان رویداد / خبر", placeholder="مثلاً تصمیم نرخ بهره فدرال رزرو")
        region = st.selectbox("حوزه", ["آمریکا", "فدرال رزرو", "چین", "اروپا", "خاورمیانه / ژئوپلیتیک", "نفت و انرژی", "سایر"])
        event_dt = st.text_input("زمان رویداد به وقت ایران", placeholder="2026-12-26 16:00")
        importance = st.selectbox("اهمیت", ["زیاد", "متوسط", "کم"])
        bias = st.selectbox("برداشت اولیه برای طلا", ["صعودی", "نزولی", "نامشخص / دوطرفه"])
        expected = st.text_input("پیش‌بینی / انتظار بازار")
        actual = st.text_input("عدد واقعی / نتیجه")
        source = st.text_input("منبع یا لینک (اختیاری)")
        notes = st.text_area("یادداشت و تفکیک واقعیت از تحلیل")
        submitted = st.form_submit_button("ثبت رویداد")
    if submitted and name.strip():
        st.session_state.events.append({"رویداد":name,"حوزه":region,"زمان ایران":event_dt,"اهمیت":importance,"برداشت اولیه":bias,"انتظار":expected,"واقعی":actual,"منبع":source,"یادداشت":notes})
        st.success("رویداد در نشست فعلی ثبت شد.")
    if st.session_state.events:
        st.subheader("فهرست ثبت‌شده در این نشست")
        ev = pd.DataFrame(st.session_state.events)
        st.dataframe(ev, use_container_width=True, hide_index=True)
        st.download_button("دریافت رویدادها به CSV", ev.to_csv(index=False).encode("utf-8-sig"), file_name="gold_events.csv", mime="text/csv")
    else:
        st.info("هنوز رویدادی ثبت نشده است.")
    st.caption("برای تحلیل خبر باید زمان انتشار، منبع، مقدار قبلی، پیش‌بینی و واقعی، و واکنش واقعی دلار/اوراق/طلا ثبت شود. تیتر خبر به‌تنهایی جهت قیمت را تعیین نمی‌کند.")

elif page == "مدیریت معامله":
    st.header("مدیریت معامله دستی — فقط محاسبه و ثبت")
    st.markdown("این صفحه سفارش ارسال نمی‌کند. مقادیر را برای بررسی معامله‌ای که خودتان مدیریت می‌کنید وارد کنید.")
    with st.form("trade_form"):
        side = st.selectbox("جهت معامله", ["BUY", "SELL"])
        entry = st.number_input("قیمت ورود", min_value=0.0, value=0.0, format="%.2f")
        stop = st.number_input("قیمت حد ضرر", min_value=0.0, value=0.0, format="%.2f")
        target = st.number_input("قیمت هدف", min_value=0.0, value=0.0, format="%.2f")
        size = st.number_input("حجم معامله (اختیاری؛ فقط برای ثبت)", min_value=0.0, value=0.0, format="%.2f")
        note = st.text_input("یادداشت")
        save_trade = st.form_submit_button("محاسبه و ثبت در این نشست")
    if save_trade:
        risk = abs(entry-stop)
        reward = abs(target-entry)
        direction_ok = (side == "BUY" and stop < entry < target) or (side == "SELL" and target < entry < stop)
        if entry <= 0 or stop <= 0 or target <= 0 or risk == 0:
            st.error("قیمت‌ها را به‌درستی وارد کنید؛ ورود و حد ضرر نباید برابر یا صفر باشند.")
        elif not direction_ok:
            st.error("ترتیب قیمت‌ها با جهت معامله سازگار نیست. برای BUY: حدضرر < ورود < هدف؛ برای SELL: هدف < ورود < حدضرر.")
        else:
            rr = reward/risk
            st.metric("نسبت سود به ریسک تا هدف", f"1 : {rr:.2f}")
            st.session_state.trade_log.append({"جهت":side,"ورود":entry,"حد ضرر":stop,"هدف":target,"حجم":size,"R:R":round(rr,2),"یادداشت":note})
    if st.session_state.trade_log:
        st.subheader("معاملات ثبت‌شده در این نشست")
        st.dataframe(pd.DataFrame(st.session_state.trade_log), use_container_width=True, hide_index=True)

elif page == "راهنمای نصب و داده":
    st.header("راهنمای نصب و استفاده")
    st.markdown("""
**۱. روی لپ‌تاپ Windows 11 اجرا کنید.** فایل ZIP را Extract کنید و داخل پوشه پروژه، فایل `install_windows.bat` را دوبار کلیک کنید. این فایل یک محیط Python مخصوص همین پروژه می‌سازد و کتابخانه‌ها را نصب می‌کند.

**۲. اجرای برنامه:** پس از نصب، روی `run_windows.bat` دوبار کلیک کنید. پنجره مرورگر روی لپ‌تاپ باز می‌شود.

**۳. بازکردن روی موبایل:** لپ‌تاپ و موبایل باید به یک Wi‑Fi وصل باشند. در پنجره اجرا آدرس Network URL (معمولاً شبیه `http://192.168.x.x:8501`) را پیدا کنید و همان را در Chrome موبایل وارد کنید. لپ‌تاپ باید روشن بماند و برنامه در حال اجرا باشد.

**۴. قالب CSV:** حداقل ستون‌های `open, high, low, close` لازم است. ستون `time` بهتر است با تاریخ و ساعت کندل باشد؛ `volume` اختیاری است. هر ردیف یک کندل و ترتیب زمانی از قدیم به جدید باشد.

**۵. شروع پیشنهادی:** ابتدا فقط XAUUSD در تایم‌فریم ۵ دقیقه و یک فایل تاریخی بزرگ بارگذاری کنید. پس از بررسی کیفیت داده، در بخش آموزش مدل آزمایشی آن را آموزش دهید. قبل از هر استفاده معاملاتی باید بک‌تست خارج از نمونه و Paper Trading انجام شود.

**نکته:** نسخه فعلی به بروکر یا MT5 متصل نیست و معامله خودکار انجام نمی‌دهد. اتصال زنده قیمت/خبر و ارتباط MT5 در نسخه‌های بعدی، با انتخاب منبع داده و تنظیم امن کلیدهای API اضافه می‌شود.
""")

st.divider()
st.caption("Gold AI Assistant — Independent project / MVP 0.1 | Research prototype only | No broker execution")
