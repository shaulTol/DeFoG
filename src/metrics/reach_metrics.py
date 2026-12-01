"""Test-1 evaluator: success = a generated graph contains a genuine span-d shortcut.

For each generated graph (conditioned on target d, recovered from label = log2 d):
delete each candidate edge, measure its endpoints' distance in the remainder; the
graph succeeds if some edge's removal leaves its endpoints exactly distance d apart.
Reports success rate per d (the quantity that feeds budget-to-solve).
"""
from collections import defaultdict

import numpy as np
import networkx as nx
import torch.nn as nn
import wandb


def span_d_shortcut_present(A, d):
    """A: (n,n) 0/1 adjacency. True if some edge, when removed, leaves its two
    endpoints exactly distance d apart in the rest of the graph."""
    G = nx.from_numpy_array(A)
    G.remove_edges_from(nx.selfloop_edges(G))
    for a, b in list(G.edges()):
        G.remove_edge(a, b)
        ok = nx.has_path(G, a, b) and nx.shortest_path_length(G, a, b) == d
        G.add_edge(a, b)
        if ok:
            return True
    return False


class ReachSamplingMetrics(nn.Module):
    def __init__(self, datamodule):
        super().__init__()

    def reset(self):
        pass

    def forward(self, generated_graphs, ref_metrics, name, current_epoch,
                val_counter, local_rank, test=False, labels=None):
        per_d = defaultdict(list)
        for i, graph in enumerate(generated_graphs):
            _, edge_types = graph
            A = edge_types.bool().cpu().numpy().astype(int)
            np.fill_diagonal(A, 0)
            if labels is None or i >= len(labels):
                continue
            lab = labels[i]
            y = float(lab.item() if hasattr(lab, "item") else lab)
            d = int(round(2 ** y))  # label = log2(d)
            per_d[d].append(1.0 if span_d_shortcut_present(A, d) else 0.0)

        # --- structural backbone stats (label-independent): can it make clean cycles? ---
        avgdeg, conn, f2, clean = [], [], [], []
        for graph in generated_graphs:
            _, edge_types = graph
            A = edge_types.bool().cpu().numpy().astype(int)
            np.fill_diagonal(A, 0)
            G = nx.from_numpy_array(A)
            degs = [dg for _, dg in G.degree()]
            if not degs:
                continue
            ad = float(np.mean(degs))
            is_conn = nx.is_connected(G) if G.number_of_nodes() > 0 else False
            avgdeg.append(ad)
            conn.append(1.0 if is_conn else 0.0)
            f2.append(float(np.mean([dg == 2 for dg in degs])))
            # clean cycle backbone: connected, no degree-<2 dangles, ~2-regular (cycle+few chords)
            clean.append(1.0 if (is_conn and min(degs) >= 2 and ad <= 2.3) else 0.0)

        to_log, all_succ = {}, []
        if avgdeg:
            to_log["reach/avg_degree"] = float(np.mean(avgdeg))
            to_log["reach/frac_connected"] = float(np.mean(conn))
            to_log["reach/frac_nodes_deg2"] = float(np.mean(f2))
            to_log["reach/frac_clean_backbone"] = float(np.mean(clean))
            if local_rank == 0:
                print(f"REACH struct: avg_deg={np.mean(avgdeg):.2f} "
                      f"connected={np.mean(conn):.2f} deg2_frac={np.mean(f2):.2f} "
                      f"clean_backbone={np.mean(clean):.2f}")
        for d in sorted(per_d):
            sr = float(np.mean(per_d[d]))
            to_log[f"reach/success_d{d}"] = sr
            to_log[f"reach/count_d{d}"] = len(per_d[d])
            all_succ.extend(per_d[d])
        to_log["reach/success_overall"] = float(np.mean(all_succ)) if all_succ else 0.0

        if local_rank == 0:
            print("REACH success by d:",
                  {d: round(float(np.mean(per_d[d])), 3) for d in sorted(per_d)})
        if wandb.run:
            wandb.log(to_log, commit=False)
        return to_log
