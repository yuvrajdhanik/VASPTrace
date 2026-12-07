"""VASPTrace core (Ethereum): live fetcher, labels, loader, clustering, embeddings, attribution, model."""
import os, time
import joblib, numpy as np, pandas as pd, requests
from sklearn.cluster import KMeans, MiniBatchKMeans, AgglomerativeClustering, DBSCAN
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.manifold import TSNE, trustworthiness
from sklearn.metrics import (silhouette_score, davies_bouldin_score, adjusted_rand_score, pairwise_distances,
                            roc_auc_score, normalized_mutual_info_score)
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.neighbors import NearestNeighbors, LocalOutlierFactor
from sklearn.preprocessing import StandardScaler

# ---------------------------------------------------------------- Ethereum config + live fetcher (Etherscan V2)
ETH = dict(name="Ethereum", chain_id=1,
        recv="Received Tnx", send="Sent tnx", total="total transactions (including tnx to create contract",
        show=["Sent tnx", "Received Tnx", "total transactions (including tnx to create contract",
                "total ether received", "Time Diff between first and last (Mins)"])


def env(key):
    """Read key from .env, falling back to the environment."""
    if os.path.exists(".env"):
        for line in open(".env"):
            if "=" in line and not line.startswith("#"):
                k, v = line.strip().split("=", 1)
                if k == key:
                    return v.strip().strip('"')
    return os.environ.get(key)


class LiveGraph:
    def __init__(self, adj): self.adj = adj
    def successors(self, a): return list(self.adj.get(a, []))


def fetch_evm(addr, chain_id, key, limit=50):
    """Destinations of successful outgoing txs from addr."""
    try:
        r = requests.get("https://api.etherscan.io/v2/api", timeout=25, params=dict(
            chainid=chain_id, module="account", action="txlist", address=addr, startblock=0, endblock=99999999,
            page=1, offset=limit, sort="desc", apikey=key)).json()
    except requests.RequestException as e:
        raise RuntimeError(str(e).replace(key, "***")) from None   
    res = r.get("result")
    if not isinstance(res, list):
        raise RuntimeError(f"{r.get('message')}: {res}")
    a = addr.lower()
    return [t["to"].lower() for t in res if t.get("to") and t["from"].lower() == a and t.get("isError", "0") == "0"]


def crawl(seed, hops=2, per_node=40, max_nodes=120, pause=.35):
    """BFS over a suspect wallet's outflows via Etherscan -> LiveGraph."""
    key = env("ETHERSCAN_API_KEY")
    if not key:
        raise RuntimeError("ETHERSCAN_API_KEY missing in .env")
    seed = seed.lower()
    adj, frontier, seen = {}, [seed], {seed}
    for _ in range(hops):
        nxt = []
        for a in frontier:
            if len(seen) >= max_nodes:
                break
            adj[a] = list(dict.fromkeys(fetch_evm(a, ETH["chain_id"], key, per_node)))
            time.sleep(pause)
            for d in adj[a]:
                if d not in seen:
                    seen.add(d); nxt.append(d)
        frontier = nxt
    return LiveGraph(adj)


# ---------------------------------------------------------------- labels: data/labels.csv from eth-labels accounts.csv
CEX = {"bitget", "deribit", "bilaxy", "coinbase", "kraken", "bitfinex", "nexo", "celsius-network", "hotbit","exchange", "poloniex", "quadrigacx", "bittrex", "huobi", "okx", "binance", "kucoin", "gate-io","bitstamp", "gemini", "crypto-com", "bybit", "mexc", "bitmart", "upbit", "bithumb", "coinex", "lbank","ftx", "bitmex", "cex-io", "shapeshift", "bitso", "bitkub", "wazirx", "coindcx", "zebpay"}
MIXER = {"mixer", "tornado-cash", "typhoon-network"}
BRIDGE = {"bridge", "multichain", "wormhole", "axelar", "hop-protocol"}
ILLICIT = {"phish-hack", "heist", "scam", "compromised", "ofac-sanctions-lists", "ofac-sanctioned"}


def _cat(l):
    if l in CEX: return "exchange"
    if l in MIXER: return "mixer"
    if l in BRIDGE: return "bridge"
    if l in ILLICIT or l.endswith("-exploit"): return "illicit"


def build_labels(accounts_csv, out="data/labels.csv"):
    a = pd.read_csv(accounts_csv)
    a = a[a.chainId == 1]                      # Ethereum only
    a["category"] = a.label.map(_cat)
    a = a[a.category.notna()].copy()
    tag = a.nameTag.fillna("").str.replace(r"[\s:]*\d+.*$|:.*$", "", regex=True).str.strip()
    a["vasp"] = [t if (l == "exchange" and t) else l for l, t in zip(a.label, tag)]
    a["address"] = a.address.str.lower()
    a = a.drop_duplicates(["address", "chainId"])[["address", "chainId", "vasp", "category"]].rename(columns={"chainId": "chain"})
    a.to_csv(out, index=False)
    return a


def load_labels(path="data/labels.csv"):
    L = pd.read_csv(path)
    return L[L.chain == ETH["chain_id"]].drop_duplicates("address").set_index("address")[["vasp", "category"]]


# ---------------------------------------------------------------- dataset loader -> (features, classes)
def load_ethereum(path="data/transaction_dataset.csv"):
    """Kaggle Ethereum fraud dataset (one row per account, FLAG=1 is fraud)."""
    d = pd.read_csv(path)
    d.columns = d.columns.str.strip()
    d["Address"] = d["Address"].str.lower()
    C = d.groupby("Address")["FLAG"].max().map({1: "illicit", 0: "licit"})
    F = d.drop(columns=["Unnamed: 0", "Index", "FLAG"], errors="ignore").select_dtypes("number")
    F = F.assign(Address=d["Address"]).groupby("Address").mean().fillna(0)
    F.index.name = C.index.name = "address"
    return F, C.reindex(F.index)


# ---------------------------------------------------------------- clustering, validation, stability
def kmedoids(X, k, iters=30, seed=0, sample=2500):
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(X), min(sample, len(X)), replace=False)
    D = pairwise_distances(X[idx])
    med = rng.choice(len(idx), k, replace=False)
    for _ in range(iters):
        lab = D[:, med].argmin(1)
        new = med.copy()
        for c in range(k):
            m = np.where(lab == c)[0]
            if len(m):
                new[c] = m[D[np.ix_(m, m)].sum(1).argmin()]
        if (new == med).all():
            break
        med = new
    return pairwise_distances(X, X[idx][med]).argmin(1)


def select_k(X, ks=range(2, 11), seed=0):
    rows = []
    for k in ks:
        km = KMeans(k, init="k-means++", n_init=10, random_state=seed).fit(X)
        rows.append(dict(k=k, inertia=km.inertia_,
                         silhouette=silhouette_score(X, km.labels_, sample_size=3000, random_state=seed),
                         davies_bouldin=davies_bouldin_score(X, km.labels_)))
    return pd.DataFrame(rows)


def run_all(X, k, min_samples=8, seed=0):
    """Offline benchmark clusterings (only k-Means is deployed; the rest have no predict())."""
    d = NearestNeighbors(n_neighbors=min_samples).fit(X).kneighbors(X)[0][:, -1]
    out = {"kmeans": KMeans(k, init="k-means++", n_init=10, random_state=seed).fit_predict(X),
        "minibatch": MiniBatchKMeans(k, random_state=seed, n_init=3).fit_predict(X),
        "kmedoids": kmedoids(X, k, seed=seed),
        "hier_ward": AgglomerativeClustering(k, linkage="ward").fit_predict(X) if len(X) <= 6000 else None,
        "dbscan": DBSCAN(eps=float(np.percentile(d, 90)), min_samples=min_samples).fit_predict(X)}   # eps: k-distance heuristic
    return {m: l for m, l in out.items() if l is not None}


def benchmark(X, labels, truth):
    t = np.asarray(truth)
    known = t != ""
    rows = []
    for m, l in labels.items():
        mask, ok = l != -1, len(set(l) - {-1}) > 1
        rows.append(dict(method=m, clusters=len(set(l) - {-1}), noise=int((~mask).sum()),
                        silhouette=silhouette_score(X[mask], l[mask], sample_size=3000, random_state=0) if ok else np.nan,
                        davies_bouldin=davies_bouldin_score(X[mask], l[mask]) if ok else np.nan,
                        ARI_vs_known=adjusted_rand_score(t[known], l[known])))
    return pd.DataFrame(rows)


def stability(X, k, n=10, frac=.8, seed=0):
    """Bootstrap stability: mean/std ARI between clusterings of overlapping subsamples."""
    rng = np.random.default_rng(seed)
    base = KMeans(k, n_init=10, random_state=seed).fit(X)
    s = []
    for i in range(n):
        idx = rng.choice(len(X), int(frac * len(X)), replace=False)
        s.append(adjusted_rand_score(base.labels_[idx], KMeans(k, n_init=5, random_state=i).fit_predict(X[idx])))
    return float(np.mean(s)), float(np.std(s))


# ---------------------------------------------------------------- 2D embeddings: PCA vs t-SNE vs UMAP (UMAP optional)
def embed_all(X, seed=0, max_n=4000):
    idx = np.arange(len(X))
    if len(X) > max_n:
        idx = np.random.default_rng(seed).choice(len(X), max_n, replace=False)
    Xs = X[idx]
    res = {"PCA": PCA(2).fit_transform(Xs),
           "t-SNE": TSNE(2, perplexity=min(30, len(Xs) // 4), random_state=seed, init="pca").fit_transform(Xs)}
    try:
        import umap
        res["UMAP"] = umap.UMAP(random_state=seed).fit_transform(Xs)
    except Exception:
        pass
    return idx, res, {k: float(trustworthiness(Xs, v, n_neighbors=10)) for k, v in res.items()}


# ---------------------------------------------------------------- attribution: trace funds forward, find nearest exchange/VASP
# Evidence ladder: real label > sweep-link > exchange-like cluster member > embedding similarity.
EV = {"label": 1.0, "sweep-link": 0.8, "cluster-member": 0.6, "embedding": 0.0}


class Attributor:
    def __init__(self, addresses, Z, labels, outlier, min_members=3):
        """labels: df index=address, cols vasp,category (exchange|mixer|bridge|illicit)."""
        self.ix = {a: i for i, a in enumerate(addresses)}
        self.Z, self.outlier = Z, outlier
        self.lab_vasp, self.lab_cat = dict(zip(labels.index, labels.vasp)), dict(zip(labels.index, labels.category))
        ex = labels[(labels.category == "exchange") & labels.index.isin(pd.Index(addresses))]
        self.vasps, protos = [], []
        for v, idx in ex.groupby("vasp").groups.items():
            if len(idx) >= min_members:
                self.vasps.append(v); protos.append(Z[[self.ix[a] for a in idx]].mean(0))
        self.proto = np.vstack(protos) if protos else np.zeros((0, Z.shape[1] if Z.ndim == 2 else 1))

    def score_node(self, a):
        s = cosine_similarity(self.Z[self.ix[a]][None], self.proto)[0]
        o = np.argsort(-s)
        return self.vasps[o[0]], float(s[o[0]]), (float(s[o[0]] - s[o[1]]) if len(o) > 1 else 1.0)

    def _sweep(self, g, a):
        return next((self.lab_vasp[n] for n in g.successors(a) if self.lab_cat.get(n) == "exchange"), None)

    def trace(self, g, suspect, max_hops=5):
        found, seen, frontier = [], {suspect}, [(suspect, [suspect])]
        for hop in range(1, max_hops + 1):
            nxt = []
            for node, path in frontier:
                for m in g.successors(node):
                    if m in seen:
                        continue
                    seen.add(m); p = path + [m]; nxt.append((m, p))
                    row = dict(hop=hop, address=m, category="exchange", sim=1.0, margin=1.0, path=p)
                    cat = self.lab_cat.get(m)
                    if cat is not None:
                        v = self.lab_vasp[m]
                        found.append({**row, "vasp": v, "category": cat,
                                    "evidence": "cluster-member" if v.startswith("ExchangeLike_") else "label"})
                        continue
                    sw = self._sweep(g, m)
                    if sw is not None:
                        found.append({**row, "vasp": sw, "evidence": "sweep-link"}); continue
                    if m in self.ix and self.vasps:
                        v, s, mg = self.score_node(m)
                        found.append({**row, "vasp": v, "evidence": "embedding", "sim": s, "margin": mg})
            frontier = nxt
        if not found:
            return pd.DataFrame()
        df = pd.DataFrame(found)
        out = np.array([self.outlier[self.ix[a]] if a in self.ix else 0.0 for a in df.address])
        conf = (0.35 * df.evidence.map(EV).values + 0.30 * df.sim.clip(0, 1) + 0.20 * df.margin.clip(0, 1)
                + 0.15 / df.hop - 0.15 * out)
        df["confidence"] = conf.clip(0, 1).round(3)
        return df.sort_values("confidence", ascending=False).reset_index(drop=True)

    @staticmethod
    def rank_vasps(hits):
        h = hits[hits.category == "exchange"] if len(hits) else hits
        if h.empty:
            return pd.DataFrame()
        return h.groupby("vasp").agg(best_conf=("confidence", "max"), hits=("address", "size"),
                                    nearest_hop=("hop", "min")).sort_values("best_conf", ascending=False)

    @staticmethod
    def flags(hits):
        """Non-exchange label hits on the traced graph: mixers, bridges, illicit-tagged wallets."""
        if hits.empty:
            return {}
        return {f"{r.category} @ hop {r.hop}": f"{r.vasp} ({r.address[:12]}…)" for r in hits[hits.category != "exchange"].itertuples()}


def _md(df):
    d = df.reset_index()
    rows = ["| " + " | ".join(map(str, d.columns)) + " |", "|" + "---|" * len(d.columns)]
    rows += ["| " + " | ".join(map(str, r)) + " |" for r in d.itertuples(index=False)]
    return "\n".join(rows)


def report(suspect, ranked, hits, flags, chain=""):
    L = [f"# Investigation report – suspect wallet `{suspect}`" + (f" ({chain})" if chain else ""), ""]
    if flags:
        L += ["## Risk flags on traced paths"] + [f"- {k}: {v}" for k, v in flags.items()] + [""]
    if ranked.empty:
        return "\n".join(L + ["No attributable exchange/VASP found within the hop limit."])
    top = ranked.index[0]
    L += [f"**Probable nearest VASP:** {top} (confidence {ranked.iloc[0].best_conf:.2f}, nearest hop {int(ranked.iloc[0].nearest_hop)})",
        "", "## VASP ranking", _md(ranked.round(3)), "", "## Best evidence path"]
    b = hits[(hits.vasp == top) & (hits.category == "exchange")].iloc[0]
    L += [" → ".join(b.path), "", f"Evidence type: {b.evidence}", "",
        "_Recommended action: raise a lawful disclosure/freeze request to the VASP above. "
        "Attribution is probabilistic; validate before action._"]
    return "\n".join(L)


# ---------------------------------------------------------------- model: train once -> models/<chain>; app only loads
# Saved: k-Means cluster ids, risk scores (Isolation Forest + LOF), PCA space and profile tables for the app.
def _nz(a, lo, hi):
    return np.clip((a - lo) / (hi - lo + 1e-9), 0, 1)


def train(F, C, out="models/ethereum", sample=60000, seed=0):
    os.makedirs(out, exist_ok=True)
    raw = np.log1p(F.clip(lower=0).values)                   
    idx = np.random.default_rng(seed).choice(len(F), min(sample, len(F)), replace=False)
    print(f"[1/5] fitting scaler, choosing k on {len(idx)} of {len(F)} wallets")
    scaler = StandardScaler().fit(raw[idx])
    X, Xs = scaler.transform(raw), scaler.transform(raw[idx])
    sel = select_k(Xs)
    k = int(sel.loc[sel.silhouette.idxmax(), "k"])
    km = KMeans(k, init="k-means++", n_init=10, random_state=seed).fit(Xs)
    pca = PCA(n_components=min(10, X.shape[1])).fit(Xs)

    print("[2/5] anomaly models (Isolation Forest, LOF novelty)")
    iso = IsolationForest(random_state=seed, n_jobs=-1).fit(Xs)
    lof = LocalOutlierFactor(n_neighbors=20, novelty=True).fit(pca.transform(Xs))
    s_iso, s_lof = -iso.score_samples(Xs), -lof.negative_outlier_factor_
    norms = {"iso": (np.percentile(s_iso, 1), np.percentile(s_iso, 99)),
            "lof": (np.percentile(s_lof, 1), np.percentile(s_lof, 99))}

    print("[3/5] scoring all wallets")
    Z, cl = pca.transform(X), km.predict(X)
    iso_n, lof_n = _nz(-iso.score_samples(X), *norms["iso"]), _nz(-lof.score_samples(Z), *norms["lof"])
    risk = (iso_n + lof_n) / 2
    truth = np.where(C.isin(["illicit", "licit"]), C.values, "")
    known = truth != ""
    y = (truth[known] == "illicit").astype(int)
    val = {}
    if known.sum() > 1 and 0 < y.sum() < len(y):
        val = {"AUC_isoforest": roc_auc_score(y, iso_n[known]), "AUC_lof": roc_auc_score(y, lof_n[known]),
            "AUC_combined": roc_auc_score(y, risk[known]),
            "NMI_kmeans_vs_class": normalized_mutual_info_score(truth[known], cl[known])}

    print("[4/5] clustering benchmark + stability")
    bench = benchmark(Xs, run_all(Xs, k, seed=seed), truth[idx])
    st_m, st_s = stability(Xs, k, n=5)

    print("[5/5] cluster profiles, 2D embeddings, saving")
    P = F.copy(); P["cluster"], P["risk"], P["illicit"], P["known"] = cl, risk, C.values == "illicit", known
    rc, sc, tc = ETH["recv"], ETH["send"], ETH["total"]
    show = [c for c in ETH["show"] if c in P]
    prof = P.groupby("cluster").agg({**{c: "mean" for c in show}, "risk": "mean", "illicit": "sum", "known": "sum"})
    prof["size"] = P.groupby("cluster").size()
    prof["illicit_rate"] = prof.illicit / prof.known.replace(0, np.nan)
    ex = int((((prof[rc] + 1) / (prof[sc] + 1)) * prof[tc]).idxmax())   # high fan-in collector = exchange-like
    names = {int(c): "regular" for c in prof.index}
    names[ex] = "exchange-like (high fan-in collector)"
    rest = prof.drop(index=ex)
    if len(rest):
        names[int(rest.risk.idxmax())] = "high-risk / anomalous"
    prof.insert(0, "name", [names[int(c)] for c in prof.index])
    eidx, emb, trust = embed_all(Xs, seed=seed)
    E2 = pd.DataFrame({"address": F.index[idx][eidx], "cluster": km.labels_[eidx],
                    "class": C.values[idx][eidx], "risk": risk[idx][eidx]})
    for name, Y in emb.items():
        E2[name + "_1"], E2[name + "_2"] = Y[:, 0], Y[:, 1]

    joblib.dump(dict(k=k, ex=ex), f"{out}/bundle.joblib")
    joblib.dump(dict(addresses=np.array(F.index, dtype=object), cluster=cl, iso=iso_n, lof=lof_n, risk=risk,
                    Z=Z.astype("float32"), cls=C.values.astype(object)), f"{out}/scored.joblib")
    joblib.dump(dict(sel=sel, bench=bench, profile=prof, validation=val, embeddings=E2, trust=trust,
                    stability=(st_m, st_s), n_wallets=len(F)), f"{out}/tables.joblib")
    print(f"done: k={k}, validation={ {a: round(b, 3) for a, b in val.items()} }")


class Model:
    def __init__(self, extra_labels, path="models/ethereum"):
        try:
            self.b, self.s, self.t = (joblib.load(f"{path}/{f}.joblib") for f in ["bundle", "scored", "tables"])
        except FileNotFoundError:
            raise FileNotFoundError("Model not trained yet: run `python train.py`") from None
        s, b = self.s, self.b
        ex_addr = pd.Index(s["addresses"][s["cluster"] == b["ex"]], name="address")
        labels = pd.DataFrame({"vasp": f"ExchangeLike_C{b['ex']}", "category": "exchange"}, index=ex_addr)
        if len(extra_labels):   # real labels win over pseudo cluster labels
            labels = pd.concat([extra_labels, labels])
            labels = labels[~labels.index.duplicated(keep="first")]
        self.att = Attributor(list(s["addresses"]), s["Z"], labels, s["risk"])
