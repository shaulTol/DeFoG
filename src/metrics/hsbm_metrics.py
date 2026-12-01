"""Test-4 hierarchical-SBM sampling metrics.

Standard MMD panel (degree/clustering/orbit/spectral) via SpectreSamplingMetrics, PLUS
the hierarchy panel that is the actual point of the test:
  H1 block-structure recovery : Louvain at 3 resolutions -> community-size distribution
                                per level, W1 distance (gen vs test).
  H2 level-wise density profile: intra-fine / intra-coarse(exc fine) / inter-coarse edge
                                densities -> L2 distance of the mean profile vectors.
  H3 long-range summary        : spectral gap + effective diameter distributions, W1.
Resolutions come from the dataset module (LEVEL_RES), single source of truth.
"""
import numpy as np
import networkx as nx
from scipy.stats import wasserstein_distance

from analysis.spectre_utils import SpectreSamplingMetrics
from datasets.hsbm_dataset import LEVEL_RES

try:
    from networkx.algorithms.community import louvain_communities
except Exception:  # very old networkx
    louvain_communities = None


def _louvain(G, res):
    parts = louvain_communities(G, resolution=res, seed=0)
    return {u: i for i, c in enumerate(parts) for u in c}, [len(c) for c in parts]


def _nmi(a, b):
    """Normalized mutual information between two label lists (manual, no sklearn dep)."""
    import math
    from collections import Counter
    n = len(a)
    if n == 0:
        return 0.0

    def H(x):
        c = Counter(x)
        return -sum(v / n * math.log(v / n) for v in c.values())
    cab = Counter(zip(a, b))
    ca, cb = Counter(a), Counter(b)
    mi = sum(v / n * math.log((v / n) / ((ca[x] / n) * (cb[y] / n)))
             for (x, y), v in cab.items())
    denom = math.sqrt(max(1e-12, H(a) * H(b)))
    return mi / denom if denom > 0 else 0.0


# Degenerate (untrained-model) samples are far denser than the true graphs; the
# O(n^2)/O(n^3) metrics below hang on them. Skip past this cap. n=240 true graphs
# are ~750 edges, so 3000 (~4x) admits real graphs but rejects dense junk.
MAX_EDGES_FOR_EXPENSIVE = 3000


def _density_profile(G, fine, coarse):
    """[intra-fine, intra-coarse(exc fine), inter-coarse] edge densities."""
    if G.number_of_edges() > MAX_EDGES_FOR_EXPENSIVE:
        return np.array([-1.0, -1.0, -1.0])  # degenerate: skip (would hang)
    nodes = list(G.nodes())
    cnt = {"f": [0, 0], "c": [0, 0], "x": [0, 0]}  # [edges, pairs]
    adj = {u: set(G.neighbors(u)) for u in nodes}
    for i in range(len(nodes)):
        for j in range(i + 1, len(nodes)):
            u, v = nodes[i], nodes[j]
            k = "f" if fine[u] == fine[v] else ("c" if coarse[u] == coarse[v] else "x")
            cnt[k][1] += 1
            if v in adj[u]:
                cnt[k][0] += 1
    return np.array([cnt[k][0] / max(1, cnt[k][1]) for k in ("f", "c", "x")])


def _spectral_gap(G):
    if G.number_of_nodes() < 3:
        return 0.0
    try:
        ev = np.sort(nx.normalized_laplacian_spectrum(G))
        return float(ev[1])  # algebraic connectivity (normalized)
    except Exception:
        return 0.0


def _eff_diameter(G):
    if G.number_of_edges() > MAX_EDGES_FOR_EXPENSIVE:
        return -1.0  # degenerate: all-pairs shortest path would hang
    if not nx.is_connected(G):
        G = G.subgraph(max(nx.connected_components(G), key=len))
    if G.number_of_nodes() < 2:
        return 0.0
    try:
        return float(nx.average_shortest_path_length(G))
    except Exception:
        return 0.0


class HSBMSamplingMetrics(SpectreSamplingMetrics):
    def __init__(self, datamodule):
        super().__init__(
            datamodule,
            compute_emd=False,
            metrics_list=["degree", "clustering", "orbit", "spectre"],
        )
        # precompute test-set hierarchy references
        self.ref_hier = self._hierarchy_stats(self.test_graphs)

    def _hierarchy_stats(self, graphs):
        s = {f"sizes_{lv}": [] for lv in LEVEL_RES}
        prof, gap, diam = [], [], []
        for G in graphs:
            # Skip degenerate (untrained-model) dense graphs entirely: louvain and
            # normalized_laplacian_spectrum hang on them at n=480.
            if (G.number_of_edges() == 0
                    or G.number_of_edges() > MAX_EDGES_FOR_EXPENSIVE):
                continue
            fine = coarse = None
            for lv, res in LEVEL_RES.items():
                lab, sizes = _louvain(G, res)
                s[f"sizes_{lv}"].extend(sizes)
                if lv == "L1":
                    fine = lab
                if lv == "L3":
                    coarse = lab
            if fine is not None and coarse is not None:
                prof.append(_density_profile(G, fine, coarse))
            gap.append(_spectral_gap(G))
            diam.append(_eff_diameter(G))
        return {
            **{k: np.array(v) for k, v in s.items()},
            "profile": np.mean(prof, axis=0) if prof else np.zeros(3),
            "gap": np.array(gap),
            "diam": np.array(diam),
        }

    def forward(self, generated_graphs, ref_metrics, name, current_epoch, val_counter,
                local_rank, test=False, labels=None):
        # Drop degenerate dense graphs (untrained/early model) BEFORE any metric:
        # the parent's spectral MMD (normalized-Laplacian eigendecomposition), louvain,
        # and shortest-paths all hang on near-complete n=480 graphs.
        def n_edges(g):
            return int(g[1].bool().sum().item()) // 2
        kept = [g for g in generated_graphs if n_edges(g) <= MAX_EDGES_FOR_EXPENSIVE]
        n_drop = len(generated_graphs) - len(kept)
        if local_rank == 0 and n_drop:
            print(f"HIER skipping {n_drop}/{len(generated_graphs)} dense graphs "
                  f"(>{MAX_EDGES_FOR_EXPENSIVE} edges)", flush=True)
        if len(kept) == 0:
            return {"hier/skipped_all_dense": float(len(generated_graphs))}
        generated_graphs = kept
        # standard MMD panel (degree/clustering/orbit/spectral)
        to_log = super().forward(generated_graphs, ref_metrics, name, current_epoch,
                                 val_counter, local_rank, test=test, labels=labels)
        # rebuild generated nx graphs for the hierarchy panel
        gen_nx = []
        for node_types, edge_types in generated_graphs:
            A = edge_types.bool().cpu().numpy()
            gen_nx.append(nx.from_numpy_array(A))
        gen = self._hierarchy_stats(gen_nx)
        ref = self.ref_hier

        def w1(a, b):
            if len(a) == 0 or len(b) == 0:
                return -1.0
            return float(wasserstein_distance(a, b))

        to_log["hier/H1_sizes_L1"] = w1(gen["sizes_L1"], ref["sizes_L1"])
        to_log["hier/H1_sizes_L2"] = w1(gen["sizes_L2"], ref["sizes_L2"])
        to_log["hier/H1_sizes_L3"] = w1(gen["sizes_L3"], ref["sizes_L3"])
        to_log["hier/H2_profile_L2dist"] = float(np.linalg.norm(gen["profile"] - ref["profile"]))
        to_log["hier/H2_profile_gen"] = [round(float(x), 4) for x in gen["profile"]]
        to_log["hier/H2_profile_ref"] = [round(float(x), 4) for x in ref["profile"]]
        to_log["hier/H3_gap_w1"] = w1(gen["gap"], ref["gap"])
        to_log["hier/H3_diam_w1"] = w1(gen["diam"], ref["diam"])
        # G1 verdict: NMI of generated Louvain-L1 partition vs the canonical contiguous
        # community labels (node u -> u//COMM_SIZE). Meaningful only for the overfit graph.
        from datasets.hsbm_dataset import COMM_SIZE
        nmis = []
        for G in gen_nx:
            if (G.number_of_edges() == 0
                    or G.number_of_edges() > MAX_EDGES_FOR_EXPENSIVE):
                continue
            ns = sorted(G.nodes())
            lab, _ = _louvain(G, LEVEL_RES["L1"])
            nmis.append(_nmi([lab[u] for u in ns], [u // COMM_SIZE for u in ns]))
        to_log["hier/G1_nmi_L1"] = float(np.mean(nmis)) if nmis else -1.0
        if local_rank == 0:
            print(f"HIER H1(L1/L2/L3)={to_log['hier/H1_sizes_L1']:.3f}/"
                  f"{to_log['hier/H1_sizes_L2']:.3f}/{to_log['hier/H1_sizes_L3']:.3f} "
                  f"H2={to_log['hier/H2_profile_L2dist']:.4f} "
                  f"H3(gap/diam)={to_log['hier/H3_gap_w1']:.4f}/{to_log['hier/H3_diam_w1']:.3f} "
                  f"G1_NMI_L1={to_log['hier/G1_nmi_L1']:.3f}")
        return to_log
