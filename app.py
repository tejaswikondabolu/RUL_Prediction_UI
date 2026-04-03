"""
app.py — RUL Prediction Dashboard (Optimised)
FEMTO Bearing Dataset · IEEE
Run: streamlit run app.py
"""
import tempfile, os, sys, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import torch
import streamlit as st
import plotly.graph_objects as go
import pandas as pd
from sklearn.preprocessing import StandardScaler, MinMaxScaler

from src.feature_extraction import extract_features, extract_all_features
from src.model_loader import load_model
from src.xai import RULExplainer, get_model_type

WINDOW_SIZE = 20
MAX_RUL_CAP = 125
N_FEAT      = 31
DEVICE      = torch.device("cpu")

st.set_page_config(page_title="RUL Predictor", page_icon="⚙️",
                   layout="wide", initial_sidebar_state="expanded")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@600;700;800&family=JetBrains+Mono:wght@400;700&family=DM+Sans:wght@400;500&display=swap');
html,body,[data-testid="stAppViewContainer"]{background:#080c14!important;font-family:'DM Sans',sans-serif;color:#d1dae8;}
[data-testid="stSidebar"]{background:linear-gradient(160deg,#0b1120,#080c18)!important;border-right:1px solid #162035;}
h1,h2,h3,h4{font-family:'Syne',sans-serif!important;}
.result-card{background:linear-gradient(135deg,#0d1829,#091220);border:1px solid #1e3a5f;border-radius:16px;padding:24px 28px;text-align:center;position:relative;overflow:hidden;}
.result-card::before{content:'';position:absolute;top:0;left:0;right:0;height:3px;background:linear-gradient(90deg,#00c6ff,#0072ff,#00c6ff);}
.result-rul{font-family:'JetBrains Mono',monospace;font-size:3.5rem;font-weight:700;background:linear-gradient(135deg,#00c6ff,#7b61ff);-webkit-background-clip:text;-webkit-text-fill-color:transparent;line-height:1;}
.result-label{font-size:10px;text-transform:uppercase;letter-spacing:.18em;color:#4a6fa5;margin-bottom:6px;}
.health-pill{display:inline-block;padding:4px 18px;border-radius:50px;font-family:'Syne',sans-serif;font-size:12px;font-weight:700;letter-spacing:.1em;text-transform:uppercase;margin-top:12px;}
.pill-good{background:rgba(16,185,129,.12);color:#10b981;border:1px solid #10b981;}
.pill-warn{background:rgba(245,158,11,.12);color:#f59e0b;border:1px solid #f59e0b;}
.pill-danger{background:rgba(239,68,68,.12);color:#ef4444;border:1px solid #ef4444;}
.stat-tile{background:#0d1829;border:1px solid #162035;border-radius:12px;padding:14px 18px;}
.stat-val{font-family:'JetBrains Mono',monospace;font-size:1.5rem;font-weight:700;color:#00c6ff;}
.stat-lbl{font-size:10px;color:#4a6fa5;text-transform:uppercase;letter-spacing:.12em;}
.sec-head{font-family:'Syne',sans-serif;font-size:10px;text-transform:uppercase;letter-spacing:.2em;color:#4a90d9;border-bottom:1px solid #162035;padding-bottom:6px;margin-bottom:12px;}
.info-box{background:rgba(0,198,255,.06);border:1px solid rgba(0,198,255,.2);border-radius:8px;padding:9px 13px;font-size:12px;color:#7a9cc5;margin-bottom:10px;}
div[data-testid="stButton"]>button{background:linear-gradient(135deg,#0055d4,#00c6ff)!important;color:#fff!important;border:none!important;border-radius:10px!important;padding:12px 0!important;width:100%!important;font-family:'Syne',sans-serif!important;font-size:15px!important;font-weight:700!important;letter-spacing:.1em!important;}
div[data-testid="stButton"]>button:hover{opacity:.85!important;}
#MainMenu,footer,header{visibility:hidden;}
</style>
""", unsafe_allow_html=True)

# ── Session state ─────────────────────────────────────────────────────────────
for k, v in [("model",None),("model_name","—"),("model_path",None),
             ("history",[]),("last_rul",None)]:
    if k not in st.session_state:
        st.session_state[k] = v

# ── Cached functions (prevent recompute on every widget interaction) ───────────
@st.cache_resource(show_spinner=False)
def cached_load_model(path, input_size):
    return load_model(path, input_size=input_size, device=DEVICE)

@st.cache_data(show_spinner=False, max_entries=128)
def cached_make_signal(amp, freq, noise, dc, n_pts, deg, seed):
    np.random.seed(seed)
    t   = np.linspace(0, 1, n_pts)
    sig = amp*(1+deg*2)*np.sin(2*np.pi*freq*t)
    sig += amp*deg*0.4*np.sin(2*np.pi*freq*2*t)
    sig += np.random.normal(0, noise*(1+deg), n_pts) + dc
    return sig.astype(np.float32)

@st.cache_data(show_spinner=False, max_entries=512)
def cached_extract(signal_bytes):
    sig = np.frombuffer(signal_bytes, dtype=np.float32).copy()
    return extract_features(sig)

@st.cache_data(show_spinner=False, max_entries=64)
def cached_build_window(h_amp,h_freq,h_noise,h_dc,
                         v_amp,v_freq,v_noise,v_dc,n_pts,deg):
    rows = []
    for ts in range(WINDOW_SIZE):
        d    = min(deg + (ts/max(WINDOW_SIZE-1,1))*0.05, 1.0)
        h    = cached_make_signal(h_amp,h_freq,h_noise,h_dc,n_pts,d,ts)
        v    = cached_make_signal(v_amp,v_freq,v_noise,v_dc,n_pts,d,ts+100)
        hf   = cached_extract(h.tobytes())
        vf   = cached_extract(v.tobytes())
        rows.append(np.concatenate([hf,vf,[0.0]]).astype(np.float32))
    return np.array(rows, dtype=np.float32)

def run_predict(window, y_scaler):
    sc  = StandardScaler()
    x   = torch.tensor(sc.fit_transform(window),
                        dtype=torch.float32).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        out = st.session_state.model(x).cpu().numpy().flatten()[0]
    norm = float(np.clip(out, 0, 1))
    raw  = float(y_scaler.inverse_transform([[norm]])[0][0])
    return norm, raw

def health_badge(norm):
    if norm >= 0.5: return "Good",    "pill-good",   "🟢"
    if norm >= 0.2: return "Warning", "pill-warn",   "🟡"
    return             "Critical","pill-danger", "🔴"

def dark_fig(fig, h=260):
    fig.update_layout(
        paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
        font_color='#7a9cc5', font_family='DM Sans',
        xaxis=dict(gridcolor='#162035',zeroline=False),
        yaxis=dict(gridcolor='#162035',zeroline=False),
        margin=dict(l=10,r=10,t=36,b=10),
        legend=dict(bgcolor='rgba(0,0,0,0)'), height=h)
    return fig

FLABELS = ["Mean","RMS","Std","Variance","Skewness","Kurtosis",
           "Peak2Peak","CrestFactor","ShapeFactor","ImpulseFactor",
           "SpectralCentroid","SpectralEntropy","DomFreq","BandPower","FreqRMS"]

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style='text-align:center;padding:18px 0 10px'>
      <div style='font-family:Syne;font-size:24px;font-weight:800;
                  background:linear-gradient(135deg,#00c6ff,#7b61ff);
                  -webkit-background-clip:text;-webkit-text-fill-color:transparent;'>
        ⚙️ RUL PREDICTOR</div>
      <div style='font-size:9px;color:#2d4a6e;letter-spacing:.18em;
                  text-transform:uppercase;margin-top:3px;'>FEMTO Dataset</div>
    </div><hr style='border-color:#162035;margin:0 0 14px'>
    """, unsafe_allow_html=True)

    st.markdown('<div class="sec-head">📁 Model File</div>', unsafe_allow_html=True)
    model_file = st.file_uploader("Upload .pkl / .pth", type=["pkl","pth"],
                                   label_visibility="collapsed")
    if model_file:
        save_path = os.path.join(tempfile.gettempdir(), model_file.name)
        if st.session_state.model_path != save_path:
            with open(save_path,"wb") as f:
                f.write(model_file.read())
            try:
                mdl, mname = cached_load_model(save_path, N_FEAT)
                st.session_state.model      = mdl
                st.session_state.model_name = mname
                st.session_state.model_path = save_path
                st.success(f"✅ {mname} loaded")
            except Exception as e:
                st.error(f"❌ {e}")
        else:
            st.success(f"✅ {st.session_state.model_name} ready")
    else:
        st.markdown('<div class="info-box">⬆️ Upload <b>TCN.pkl</b> to enable prediction.</div>',
                    unsafe_allow_html=True)

    st.markdown('<div class="sec-head" style="margin-top:16px">📐 RUL Scale</div>',
                unsafe_allow_html=True)
    rul_min = st.number_input("Min (cycles)", value=0.0,   step=1.0)
    rul_max = st.number_input("Max (cycles)", value=125.0, step=1.0)
    y_scaler = MinMaxScaler()
    y_scaler.fit([[rul_min],[rul_max]])

    st.markdown("""<hr style='border-color:#162035;margin:16px 0 8px'>
    <div style='font-size:9px;color:#1e3050;text-align:center;'>
      Window 20 · Features 31 · Cap 125 · fs 25 600 Hz</div>""",
                unsafe_allow_html=True)

# ── Header ────────────────────────────────────────────────────────────────────
st.markdown("""
<h1 style='font-size:32px;font-weight:800;color:#e8f0fe;margin:16px 0 2px;'>
  Bearing RUL
  <span style='background:linear-gradient(135deg,#00c6ff,#7b61ff);
               -webkit-background-clip:text;-webkit-text-fill-color:transparent;'>
    Prediction Dashboard</span></h1>
<p style='color:#2d4a6e;font-size:12px;margin-bottom:16px;'>
  FEMTO Bearing Dataset · TCN / GRU / LSTM / Transformer</p>
<hr style='border-color:#162035;margin-bottom:18px'>
""", unsafe_allow_html=True)

mcol, _ = st.columns([2,4])
with mcol:
    ok = st.session_state.model is not None
    st.markdown(f"""
    <div class="stat-tile">
      <div class="stat-lbl">Active Model</div>
      <div style='font-family:JetBrains Mono;font-size:1rem;font-weight:700;
                  color:{"#00c6ff" if ok else "#ef4444"};'>
        {st.session_state.model_name if ok else "No model loaded"}</div>
    </div>""", unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ── Tabs ──────────────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4 = st.tabs(["🔧 Synthetic Signal","🔬 Manual Features","📂 Real CSV","🧠 Explainable AI"])

# ════════ TAB 1 ════════
with tab1:
    st.markdown('<div class="info-box">Set vibration parameters → features auto-extracted → instant prediction.</div>',
                unsafe_allow_html=True)
    c1,c2,c3 = st.columns(3)
    with c1:
        st.markdown("**📡 Horizontal**")
        h_amp  = st.number_input("Amplitude (g)",  0.0,20.0, 0.30,0.01,key="ha")
        h_freq = st.number_input("Frequency (Hz)",100.0,12800.0,3600.0,100.0,key="hf")
        h_noise= st.number_input("Noise std (g)",  0.0, 5.0, 0.05,0.005,key="hn")
        h_dc   = st.number_input("DC offset (g)", -2.0, 2.0, 0.00,0.01, key="hd")
    with c2:
        st.markdown("**📡 Vertical**")
        v_amp  = st.number_input("Amplitude (g)",  0.0,20.0, 0.25,0.01,key="va")
        v_freq = st.number_input("Frequency (Hz)",100.0,12800.0,3600.0,100.0,key="vf")
        v_noise= st.number_input("Noise std (g)",  0.0, 5.0, 0.04,0.005,key="vn")
        v_dc   = st.number_input("DC offset (g)", -2.0, 2.0, 0.00,0.01, key="vd")
    with c3:
        st.markdown("**⚙️ Condition**")
        deg   = st.slider("Degradation",0.0,1.0,0.1,0.01)
        n_pts = st.selectbox("Samples/file",[512,1024,2560,5120],index=2)

    h0 = cached_make_signal(h_amp,h_freq,h_noise,h_dc,n_pts,deg,0)
    v0 = cached_make_signal(v_amp,v_freq,v_noise,v_dc,n_pts,deg,100)
    t  = np.arange(min(512,n_pts))
    pc1,pc2 = st.columns(2)
    with pc1:
        fh = go.Figure(go.Scatter(x=t,y=h0[:512],mode='lines',
                                   line=dict(color='#00c6ff',width=1)))
        fh.update_layout(title="Horizontal preview")
        st.plotly_chart(dark_fig(fh),use_container_width=True)
    with pc2:
        fv = go.Figure(go.Scatter(x=t,y=v0[:512],mode='lines',
                                   line=dict(color='#7b61ff',width=1)))
        fv.update_layout(title="Vertical preview")
        st.plotly_chart(dark_fig(fv),use_container_width=True)

    if st.button("⚡ PREDICT RUL",key="b1"):
        if not st.session_state.model:
            st.error("⚠️ Upload a model first.")
        else:
            with st.spinner("Predicting…"):
                win = cached_build_window(h_amp,h_freq,h_noise,h_dc,
                                          v_amp,v_freq,v_noise,v_dc,n_pts,deg)
                rn,rr = run_predict(win,y_scaler)
            st.session_state.last_rul = (rn,rr,win)
            st.session_state.history.append({"Run":len(st.session_state.history)+1,
                "RUL (cycles)":round(rr,2),"RUL (%)":round(rn*100,1),"Source":"Synthetic"})

# ════════ TAB 2 ════════
with tab2:
    st.markdown('<div class="info-box">Enter 30 feature values directly (15 per channel). Replicated across all 20 timesteps.</div>',
                unsafe_allow_html=True)
    DEF_H=[0.001,0.300,0.300,0.090,0.02,3.05,0.95,3.17,1.05,3.32,800.0,95.0,3600.0,1.2e-4,8.5e-3]
    DEF_V=[0.001,0.250,0.250,0.063,0.01,3.02,0.80,3.20,1.04,3.28,750.0,94.0,3600.0,1.0e-4,7.8e-3]
    m1,m2 = st.columns(2)
    h_vals,v_vals = [],[]
    with m1:
        st.markdown("**Horizontal**")
        for lb,dv in zip(FLABELS,DEF_H):
            h_vals.append(st.number_input(f"H·{lb}",value=float(dv),format="%.6f",key=f"mh_{lb}"))
    with m2:
        st.markdown("**Vertical**")
        for lb,dv in zip(FLABELS,DEF_V):
            v_vals.append(st.number_input(f"V·{lb}",value=float(dv),format="%.6f",key=f"mv_{lb}"))
    win_m = np.tile(np.array(h_vals+v_vals+[0.0],dtype=np.float32),(WINDOW_SIZE,1))

    if st.button("⚡ PREDICT RUL",key="b2"):
        if not st.session_state.model:
            st.error("⚠️ Upload a model first.")
        else:
            with st.spinner("Predicting…"):
                rn,rr = run_predict(win_m,y_scaler)
            st.session_state.last_rul = (rn,rr,win_m)
            st.session_state.history.append({"Run":len(st.session_state.history)+1,
                "RUL (cycles)":round(rr,2),"RUL (%)":round(rn*100,1),"Source":"Manual"})

# ════════ TAB 3 ════════
with tab3:
    st.markdown('<div class="info-box">Upload <b>acc-*.csv</b> files from one FEMTO bearing folder. App uses last 20 files as window.</div>',
                unsafe_allow_html=True)
    csv_files = st.file_uploader("Upload CSV files",type=["csv"],
                                  accept_multiple_files=True,label_visibility="collapsed")
    if csv_files:
        csv_sorted = sorted(csv_files,key=lambda f:f.name)
        st.info(f"✅ {len(csv_sorted)} files uploaded")
        rows_csv,bad = [],[]
        for uf in csv_sorted:
            try:
                df = pd.read_csv(uf,header=None)
                h  = df.iloc[:,-2].values.astype(np.float32)
                v  = df.iloc[:,-1].values.astype(np.float32)
                rows_csv.append(np.concatenate([
                    cached_extract(h.tobytes()),
                    cached_extract(v.tobytes()),[0.0]]).astype(np.float32))
            except Exception as ex:
                bad.append(uf.name)
        if bad: st.warning(f"Skipped: {', '.join(bad[:5])}")
        if rows_csv:
            arr = np.array(rows_csv,dtype=np.float32)
            win_csv = (arr[-WINDOW_SIZE:] if len(arr)>=WINDOW_SIZE else
                       np.vstack([np.zeros((WINDOW_SIZE-len(arr),arr.shape[1]),dtype=np.float32),arr]))
            # Preview last file
            csv_sorted[-1].seek(0)
            df_last = pd.read_csv(csv_sorted[-1],header=None)
            t_p = np.arange(min(512,len(df_last)))
            pr1,pr2 = st.columns(2)
            with pr1:
                f2 = go.Figure(go.Scatter(x=t_p,y=df_last.iloc[:512,-2].values,
                                           mode='lines',line=dict(color='#00c6ff',width=1)))
                f2.update_layout(title=f"H — {csv_sorted[-1].name}")
                st.plotly_chart(dark_fig(f2),use_container_width=True)
            with pr2:
                f3 = go.Figure(go.Scatter(x=t_p,y=df_last.iloc[:512,-1].values,
                                           mode='lines',line=dict(color='#7b61ff',width=1)))
                f3.update_layout(title=f"V — {csv_sorted[-1].name}")
                st.plotly_chart(dark_fig(f3),use_container_width=True)

            if st.button("⚡ PREDICT RUL from Real Data",key="b3"):
                if not st.session_state.model:
                    st.error("⚠️ Upload a model first.")
                else:
                    with st.spinner("Running model on real data…"):
                        rn,rr = run_predict(win_csv,y_scaler)
                    st.session_state.last_rul = (rn,rr,win_csv)
                    st.session_state.history.append({"Run":len(st.session_state.history)+1,
                        "RUL (cycles)":round(rr,2),"RUL (%)":round(rn*100,1),"Source":"Real CSV"})

# ════════ TAB 4 ════════
with tab4:
    st.markdown('<div class="info-box">Explain model predictions using SHAP, Integrated Gradients, LIME, and more.</div>',
                unsafe_allow_html=True)
    
    if not st.session_state.model:
        st.warning("⚠️ Upload a model first to use XAI features.")
    elif st.session_state.last_rul is None:
        st.info("ℹ️ Make a prediction first in any tab, then come here to explain it.")
    else:
        rul_norm, rul_raw, active_win = st.session_state.last_rul
        xai_method = st.selectbox("Select XAI Method", 
            ["SHAP Values", "Integrated Gradients", "Feature Perturbation", "LIME Explanation"])
        
        xai_exp = RULExplainer(st.session_state.model, DEVICE)
        
        if xai_method == "SHAP Values":
            with st.spinner("Computing SHAP values (may take ~30s)..."):
                try:
                    shap_vals = xai_exp.shap_explanation(active_win)
                    shap_avg = shap_vals[:active_win.shape[1]]
                    flbls = [f"H·{l}" for l in FLABELS] + [f"V·{l}" for l in FLABELS] + ["pad"]
                    nonzero_mask = np.abs(shap_avg) > 1e-6
                    nonzero_flbls = [flbls[i] for i in range(len(shap_avg)) if nonzero_mask[i]]
                    nonzero_shap = shap_avg[nonzero_mask]
                    fig_shap = go.Figure(go.Bar(
                        x=nonzero_flbls, y=nonzero_shap,
                        marker_color=['#00c6ff' if v >= 0 else '#ef4444' for v in nonzero_shap],
                        text=[f"{v:.4f}" for v in nonzero_shap],
                        textposition='outside',
                        hovertemplate='%{x}<br>SHAP: %{y:.4f}<extra></extra>'
                    ))
                    fig_shap.update_layout(
                        title="SHAP Feature Attribution (Non-zero)",
                        xaxis_tickangle=-55,
                        margin=dict(l=10, r=10, t=36, b=70)
                    )
                    st.plotly_chart(dark_fig(fig_shap, 300), use_container_width=True)
                    st.markdown("**Top Important Features:**")
                    sorted_idx = np.argsort(np.abs(nonzero_shap))[::-1][:5]
                    for i in sorted_idx:
                        st.markdown(f"- **{nonzero_flbls[i]}**: {nonzero_shap[i]:.4f}")
                except Exception as e:
                    st.error(f"SHAP error: {e}")
        
        elif xai_method == "Integrated Gradients":
            with st.spinner("Computing Integrated Gradients..."):
                try:
                    ig_vals, delta = xai_exp.integrated_gradients(active_win)
                    if ig_vals.ndim == 2:
                        ig_avg = np.mean(ig_vals, axis=0)
                    else:
                        ig_avg = ig_vals[:active_win.shape[1]]
                    flbls = [f"H·{l}" for l in FLABELS] + [f"V·{l}" for l in FLABELS] + ["pad"]
                    nonzero_mask = np.abs(ig_avg) > 1e-6
                    nonzero_flbls = [flbls[i] for i in range(len(ig_avg)) if nonzero_mask[i]]
                    nonzero_ig = ig_avg[nonzero_mask]
                    fig_ig = go.Figure(go.Bar(
                        x=nonzero_flbls, y=nonzero_ig,
                        marker_color=['#7b61ff' if v >= 0 else '#f59e0b' for v in nonzero_ig],
                        hovertemplate='%{x}<br>IG: %{y:.4f}<extra></extra>'
                    ))
                    fig_ig.update_layout(
                        title="Integrated Gradients (Non-zero)",
                        xaxis_tickangle=-55,
                        margin=dict(l=10, r=10, t=36, b=70)
                    )
                    st.plotly_chart(dark_fig(fig_ig, 300), use_container_width=True)
                    st.markdown(f"**Convergence Delta:** {delta:.6f}")
                except Exception as e:
                    st.error(f"IG error: {e}")
        
        elif xai_method == "Feature Perturbation":
            st.info("Select a feature to see how perturbation affects prediction.")
            flbls_all = [f"H·{l}" for l in FLABELS] + [f"V·{l}" for l in FLABELS] + ["pad"]
            pert_feat = st.selectbox("Feature to Perturb", flbls_all, index=1)
            feat_idx = flbls_all.index(pert_feat)
            with st.spinner("Running perturbation analysis..."):
                try:
                    scores, orig_val = xai_exp.feature_perturbation(active_win, feat_idx)
                    pert_range = np.linspace(-2, 2, 20)
                    fig_pert = go.Figure()
                    fig_pert.add_trace(go.Scatter(
                        x=pert_range, y=scores,
                        mode='lines+markers', line=dict(color='#00c6ff'),
                        name='Prediction'))
                    orig_idx = np.argmin(np.abs(pert_range - orig_val))
                    fig_pert.add_vline(x=orig_val, line_dash="dash", line_color="#7b61ff",
                                       annotation_text=f"Original: {orig_val:.3f}", annotation_position="top right")
                    fig_pert.update_layout(title=f"Prediction vs {pert_feat} Perturbation",
                                           xaxis_title=f"{pert_feat} Value", yaxis_title="Predicted RUL")
                    st.plotly_chart(dark_fig(fig_pert, 280), use_container_width=True)
                    
                    impact = max(scores) - min(scores)
                    st.markdown(f"**Impact Score:** {impact:.4f}")
                except Exception as e:
                    st.error(f"Perturbation error: {e}")
        
        elif xai_method == "LIME Explanation":
            with st.spinner("Computing LIME explanation..."):
                try:
                    lime_vals = xai_exp.lime_explanation(active_win)
                    lime_vals_sorted = sorted(lime_vals, key=lambda x: abs(x[1]), reverse=True)[:15]
                    fig_lime = go.Figure(go.Bar(
                        x=[x[0] for x in lime_vals_sorted],
                        y=[abs(x[1]) for x in lime_vals_sorted],
                        marker_color='#7b61ff',
                        hovertemplate='%{x}<br>Weight: %{y:.4f}<extra></extra>'
                    ))
                    fig_lime.update_layout(
                        title="LIME Feature Importance (Top 15)",
                        xaxis_tickangle=-45,
                        margin=dict(l=10, r=10, t=36, b=60)
                    )
                    st.plotly_chart(dark_fig(fig_lime, 280), use_container_width=True)
                    st.markdown("**LIME Explanation:**")
                    for fname, weight in lime_vals_sorted[:10]:
                        sign = "+" if weight >= 0 else "-"
                        st.markdown(f"- {sign} {fname}: {abs(weight):.4f}")
                except Exception as e:
                    st.error(f"LIME error: {e}")
        
        st.markdown("---")
        model_type = get_model_type(st.session_state.model)
        st.markdown(f"**Model Type:** {model_type.upper()}")
        if model_type in ['transformer', 'attention']:
            st.info("ℹ️ This model uses attention layers. Consider visualizing attention weights for temporal explanations.")

# ── Results ───────────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown("## 📊 Results")

if st.session_state.last_rul is not None:
    rul_norm, rul_raw, active_win = st.session_state.last_rul
    hlabel,hclass,hemoji = health_badge(rul_norm)
    rul_pct = rul_norm*100

    k1,k2,k3,k4 = st.columns(4)
    with k1:
        st.markdown(f"""
        <div class="result-card">
          <div class="result-label">Predicted RUL</div>
          <div class="result-rul">{rul_raw:.1f}</div>
          <div style='font-size:12px;color:#4a6fa5;margin-top:4px;'>cycles</div>
          <span class="health-pill {hclass}">{hemoji} {hlabel}</span>
        </div>""", unsafe_allow_html=True)
    with k2:
        st.markdown(f"""
        <div class="stat-tile">
          <div class="stat-lbl">Remaining Life</div>
          <div class="stat-val">{rul_pct:.1f}%</div>
        </div>""", unsafe_allow_html=True)
        st.progress(min(rul_norm,1.0))
    with k3:
        st.markdown(f"""
        <div class="stat-tile">
          <div class="stat-lbl">Life Consumed</div>
          <div class="stat-val">{max(MAX_RUL_CAP-rul_raw,0):.1f}</div>
          <div class="stat-lbl">cycles (est.)</div>
        </div>""", unsafe_allow_html=True)
    with k4:
        st.markdown(f"""
        <div class="stat-tile">
          <div class="stat-lbl">Model</div>
          <div style='font-family:JetBrains Mono;font-size:.9rem;font-weight:700;color:#7b61ff;'>
            {st.session_state.model_name}</div>
          <div class="stat-lbl">Win {WINDOW_SIZE} · Feat {active_win.shape[1]}</div>
        </div>""", unsafe_allow_html=True)

    st.markdown("<br>",unsafe_allow_html=True)
    g1,g2 = st.columns(2)
    with g1:
        gauge = go.Figure(go.Indicator(
            mode="gauge+number", value=rul_pct,
            number={'suffix':'%','font':{'size':32,'color':'#00c6ff','family':'JetBrains Mono'}},
            gauge=dict(
                axis=dict(range=[0,100],tickfont=dict(color='#4a6fa5')),
                bar=dict(color='#0072ff',thickness=0.22),
                bgcolor='#0d1829',bordercolor='#162035',
                steps=[dict(range=[0,20],color='rgba(239,68,68,.2)'),
                       dict(range=[20,50],color='rgba(245,158,11,.15)'),
                       dict(range=[50,100],color='rgba(16,185,129,.12)')],
                threshold=dict(line=dict(color='#00c6ff',width=3),thickness=0.8,value=rul_pct)),
            title={'text':"Remaining Life %",'font':{'color':'#4a6fa5','family':'Syne'}}))
        gauge.update_layout(height=270,paper_bgcolor='rgba(0,0,0,0)',font_color='#7a9cc5')
        st.plotly_chart(gauge,use_container_width=True)
    with g2:
        row0   = active_win[0]
        flbls  = ([f"H·{l}" for l in FLABELS]+[f"V·{l}" for l in FLABELS]+["pad"])[:len(row0)]
        fbar   = go.Figure(go.Bar(x=flbls,y=row0,
                                   marker_color=['#00c6ff' if abs(v)<1 else '#7b61ff' for v in row0],
                                   hovertemplate='%{x}<br>%{y:.4f}<extra></extra>'))
        fbar.update_layout(
            title="Feature Values — Timestep 1",
            xaxis_tickangle=-55,
            margin=dict(l=10, r=10, t=36, b=70)
        )
        st.plotly_chart(dark_fig(fbar,270),use_container_width=True)

    if st.session_state.history:
        st.markdown("### 📋 Prediction History")
        hc1,hc2 = st.columns([2,3])
        with hc1:
            st.dataframe(pd.DataFrame(st.session_state.history),
                         use_container_width=True,height=190)
        with hc2:
            if len(st.session_state.history)>1:
                runs=[h["Run"] for h in st.session_state.history]
                ruls=[h["RUL (cycles)"] for h in st.session_state.history]
                tr=go.Figure(go.Scatter(x=runs,y=ruls,mode='lines+markers',
                                        line=dict(color='#00c6ff',width=2),
                                        marker=dict(color='#7b61ff',size=7)))
                tr.update_layout(title="RUL Trend",xaxis_title="Run #",yaxis_title="RUL (cycles)")
                st.plotly_chart(dark_fig(tr,190),use_container_width=True)
            else:
                st.markdown('<div class="info-box">Make 2+ predictions to see trend.</div>',
                            unsafe_allow_html=True)
        if st.button("🗑️ Clear history"):
            st.session_state.history  = []
            st.session_state.last_rul = None
            st.rerun()
else:
    st.markdown("""
    <div style='text-align:center;padding:50px 0;color:#2d4a6e;'>
      <div style='font-size:44px;'>⚙️</div>
      <div style='font-family:Syne;font-size:16px;margin-top:10px;'>
        Upload model → set parameters → click <b style='color:#4a90d9;'>PREDICT RUL</b>
      </div></div>""", unsafe_allow_html=True)

st.markdown("""
<hr style='border-color:#162035;margin:36px 0 10px'>
<div style='text-align:center;font-size:10px;color:#1e3050;letter-spacing:.1em;'>
  FEMTO BEARING RUL PREDICTOR · PyTorch · Streamlit
</div>""", unsafe_allow_html=True)