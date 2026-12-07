import os, numpy as np, pandas as pd, streamlit as st, networkx as nx
import plotly.express as px, plotly.graph_objects as go
from core import Model, Attributor, report, load_labels, crawl, env, ETH

st.set_page_config("VASPTrace", layout="wide")
st.title("VASPTrace – Ethereum wallet attribution")


@st.cache_data
def labels():
    return load_labels() if os.path.exists("data/labels.csv") else pd.DataFrame(columns=["vasp", "category"])

L = labels()

@st.cache_resource(show_spinner="Loading trained model…")
def load():
    return Model(L)

M = load() if os.path.exists("models/ethereum/bundle.joblib") else None
if not M:
    st.sidebar.info("No trained model. Run `python train.py`.")
st.sidebar.caption(f"{len(L):,} real labels loaded")


COL = {"suspect": "#e63946", "exchange": "#2a9d8f", "mixer": "#f4a261", "bridge": "#9b5de5",
       "illicit": "#b5179e", "other": "#4a6fa5"}


def draw(att, g, sus, hits):
    """Fund-flow graph: arrows = direction of funds, colour = what the wallet is, text = named entity."""
    info = {r.address: (r.category, r.vasp) for r in hits.itertuples()}
    G = nx.DiGraph()
    for r in hits.head(15).itertuples():
        for u, v in zip(r.path[:-1], r.path[1:]):
            G.add_edge(u, v)
    for n in g.successors(sus)[:8]:
        G.add_edge(sus, n)
    pos = nx.spring_layout(G, seed=3, k=1.2)

    def kind(n):
        return "suspect" if n == sus else (info[n][0] if n in info else att.lab_cat.get(n, "other"))

    def text(n):
        if n == sus:
            return "SUSPECT<br>" + n[:8] + "…"
        k = kind(n)
        nm = info[n][1] if n in info else att.lab_vasp.get(n)
        return (f"{nm}<br>" if nm and k != "other" else "") + n[:8] + "…"

    fig = go.Figure()
    for u, v in G.edges:
        fig.add_annotation(x=pos[v][0], y=pos[v][1], ax=pos[u][0], ay=pos[u][1], xref="x", yref="y", axref="x", ayref="y",
                           showarrow=True, arrowhead=3, arrowsize=1.2, arrowwidth=1.2, arrowcolor="#888", standoff=10)
    for k, c in COL.items():
        ns = [n for n in G if kind(n) == k]
        if ns:
            fig.add_trace(go.Scatter(x=[pos[n][0] for n in ns], y=[pos[n][1] for n in ns], mode="markers+text", name=k,
                                     text=[text(n) for n in ns], textposition="top center", hovertext=ns, hoverinfo="text",
                                     marker=dict(size=22 if k != "other" else 12, color=c, line=dict(width=1, color="white"))))
    fig.update_layout(height=560, showlegend=True, xaxis=dict(visible=False), yaxis=dict(visible=False),
                      margin=dict(l=10, r=10, t=10, b=10), legend_title_text="wallet type")
    st.plotly_chart(fig, use_container_width=True)


def show_trace(att, g, sus, hops, risk=None):
    hits = att.trace(g, sus, hops)
    rk = Attributor.rank_vasps(hits)
    fl = Attributor.flags(hits)
    if risk is not None and sus in att.ix:
        fl["suspect anomaly risk"] = f"{risk[att.ix[sus]]:.2f}"
    if hits.empty:
        st.info("Nothing attributable reachable within the hop limit."); return
    if not rk.empty:
        st.dataframe(rk.round(3))
    st.dataframe(hits.drop(columns="path").head(25))
    if fl:
        st.warning("Risk flags: " + "; ".join(f"{k}: {v}" for k, v in fl.items()))
    draw(att, g, sus, hits)
    md = report(sus, rk, hits, fl, ETH["name"])
    st.markdown(md); st.download_button("Download report", md, f"report_{sus[:12]}.md")


names = ["Clustering", "PCA vs t-SNE vs UMAP", "Anomalies"] if M else []
tabs = dict(zip(names + ["Live trace"], st.tabs(names + ["Live trace"])))

if M:
    T, S, B = M.t, M.s, M.b
    st.caption(f"{T['n_wallets']:,} wallets · k = {B['k']} · loaded from models/ethereum (no refit)")
    with tabs["Clustering"]:
        c1, c2 = st.columns(2)
        c1.plotly_chart(px.line(T["sel"], x="k", y="inertia", title="Elbow (WCSS)", markers=True), use_container_width=True)
        c2.plotly_chart(px.line(T["sel"].melt("k", ["silhouette", "davies_bouldin"]), x="k", y="value", color="variable",
                                markers=True, title="Silhouette / Davies–Bouldin"), use_container_width=True)
        st.subheader("Offline benchmark"); st.dataframe(T["bench"].round(3))
        st.subheader("Cluster profiles (illicit rate = validation only)"); st.dataframe(T["profile"].round(3))
        c1, c2 = st.columns(2)
        c1.write({k: round(float(v), 3) for k, v in T["validation"].items()})
        c2.metric("Bootstrap stability (ARI)", f"{T['stability'][0]:.2f} ± {T['stability'][1]:.2f}")
    with tabs["PCA vs t-SNE vs UMAP"]:
        E = T["embeddings"]
        st.caption("Trustworthiness: " + ", ".join(f"{k} {v:.2f}" for k, v in T["trust"].items()))
        by = st.radio("Colour by", ["cluster", "class"], horizontal=True)
        meth = [c[:-2] for c in E.columns if c.endswith("_1")]
        for c, m in zip(st.columns(len(meth)), meth):
            c.plotly_chart(px.scatter(E, x=m + "_1", y=m + "_2", color=E[by].astype(str), title=m, opacity=.7), use_container_width=True)
    with tabs["Anomalies"]:
        st.dataframe(pd.DataFrame({"address": S["addresses"], "cluster": S["cluster"], "class": S["cls"], "iso": S["iso"],
                                   "lof": S["lof"], "risk": S["risk"]}).sort_values("risk", ascending=False).head(100))

with tabs["Live trace"]:
    if not env("ETHERSCAN_API_KEY"):
        st.warning("Add ETHERSCAN_API_KEY to a local .env file (see .env.example).")
    sus = st.text_input("Suspect wallet address")
    c1, c2, c3 = st.columns(3)
    hops = c1.slider("Hops", 1, 4, 2); per = c2.slider("Txs per wallet", 10, 100, 40); mx = c3.slider("Max wallets", 20, 300, 120)
    if st.button("Trace live") and sus:
        try:
            with st.spinner("Crawling outflows via API…"):
                g = crawl(sus, hops, per, mx)
            st.caption(f"Crawled {len(g.adj)} wallets")
            att = M.att if M else Attributor([], np.zeros((0, 1)), L, np.zeros(0))
            if not M:
                st.caption("Label-based attribution (no trained model).")
            show_trace(att, g, sus.lower(), hops, M.s["risk"] if M else None)
        except Exception as e:
            st.error(f"Live trace failed: {e}")
