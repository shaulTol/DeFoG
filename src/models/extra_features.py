import torch
from src import utils


class DummyExtraFeatures:
    def __init__(self):
        """This class does not compute anything, just returns empty tensors."""

    def __call__(self, noisy_data):
        X = noisy_data["X_t"]
        E = noisy_data["E_t"]
        y = noisy_data["y_t"]
        empty_x = X.new_zeros((*X.shape[:-1], 0))
        empty_e = E.new_zeros((*E.shape[:-1], 0))
        empty_y = y.new_zeros((y.shape[0], 0))
        return utils.PlaceHolder(X=empty_x, E=empty_e, y=empty_y)


class ExtraFeatures:
    def __init__(
        self,
        extra_features_type,
        rrwp_steps,
        dataset_info,
        pe_type="rrwp",
        scattering_J=4,
        scattering_lazy=True,
        scattering_second_order=False,
        consec_K=5,
        node_scatter=False,
        node_scatter_J=4,
        node_scatter_order=2,
    ):
        self.max_n_nodes = dataset_info.max_n_nodes
        self.ncycles = NodeCycleFeatures()
        self.features_type = extra_features_type
        self.rrwp_steps = rrwp_steps
        self.node_scatter = node_scatter
        self.NodeScattering = (
            NodeScattering(J=node_scatter_J, order=node_scatter_order)
            if node_scatter else None
        )
        self.RRWP = RRWPFeatures()
        self.RWP = RRWPFeatures(normalize=False)
        self.pe_type = pe_type
        self.scattering_J = scattering_J
        self.consec_K = consec_K
        self.Scattering = ScatteringFeatures(
            J=scattering_J,
            lazy=scattering_lazy,
            second_order=scattering_second_order,
        )
        # Matched trio for the wavelet-PE evaluation (shared lazy operator).
        self.WalkPE = WalkPE(J=scattering_J, K=consec_K, lazy=scattering_lazy)
        if extra_features_type in ["eigenvalues", "all"]:
            self.eigenfeatures = EigenFeatures(mode=extra_features_type)

    def _compute_pe(self, E, node_mask):
        """Build the pairwise positional encoding selected by ``self.pe_type``.

        Single routing point used by BOTH the example-batch dim inference and the
        per-step forward/sampling calls, so the projection at ``mlp_in_E`` is always
        sized for exactly what the forward path concatenates. ``E`` is the masked
        binary adjacency (bs, n, n); returns a (bs, n, n, C) edge tensor in RRWP's
        layout. For ``both`` the concat order is fixed RRWP-then-scattering here, the
        one place it is defined, so every consumer agrees.
        """
        parts = []
        # --- matched trio for the wavelet-PE evaluation (shared lazy operator) ---
        if self.pe_type == "consec":
            parts.append(self.WalkPE(E, node_mask, mode="consec", K=self.consec_K))
        elif self.pe_type == "dyadic":
            parts.append(self.WalkPE(E, node_mask, mode="dyadic", J=self.scattering_J))
        elif self.pe_type == "wavelet":
            parts.append(self.WalkPE(E, node_mask, mode="wavelet", J=self.scattering_J))
        elif self.pe_type == "scatter2":
            parts.append(self.WalkPE(E, node_mask, mode="scatter2"))
        # --- legacy conditions (used by the earlier molecular runs) ---
        else:
            if self.pe_type in ("rrwp", "both"):
                parts.append(self.RRWP(E, k=self.rrwp_steps))
            if self.pe_type in ("scattering", "both"):
                parts.append(self.Scattering(E, node_mask))
        if not parts:
            raise ValueError(f"Unknown pe_type {self.pe_type}")
        return torch.cat(parts, dim=-1)

    def __call__(self, noisy_data):
        n = noisy_data["node_mask"].sum(dim=1).unsqueeze(1) / self.max_n_nodes
        x_cycles, y_cycles = self.ncycles(noisy_data)  # (bs, n_cycles)

        if self.features_type == "cycles":
            E = noisy_data["E_t"]
            extra_edge_attr = torch.zeros((*E.shape[:-1], 0)).type_as(E)
            return utils.PlaceHolder(
                X=x_cycles, E=extra_edge_attr, y=torch.hstack((n, y_cycles))
            )

        elif self.features_type == "eigenvalues":
            eigenfeatures = self.eigenfeatures(noisy_data)
            E = noisy_data["E_t"]
            extra_edge_attr = torch.zeros((*E.shape[:-1], 0)).type_as(E)
            n_components, batched_eigenvalues = eigenfeatures  # (bs, 1), (bs, 10)
            return utils.PlaceHolder(
                X=x_cycles,
                E=extra_edge_attr,
                y=torch.hstack((n, y_cycles)),
            )

        elif self.features_type == "rrwp":
            E = noisy_data["E_t"].float()[..., 1:].sum(-1)  # bs, n, n
            rrwp_edge_attr = self._compute_pe(E, noisy_data["node_mask"])
            diag_index = torch.arange(rrwp_edge_attr.shape[1])
            rrwp_node_attr = rrwp_edge_attr[:, diag_index, diag_index, :]
            if self.node_scatter:  # Check B: add nonlinear scattering node features
                ns = self.NodeScattering(E, noisy_data["node_mask"])
                rrwp_node_attr = torch.cat((rrwp_node_attr, ns), dim=-1)
            self.eigenfeatures = EigenFeatures(mode="all")

            return utils.PlaceHolder(
                X=rrwp_node_attr,
                E=rrwp_edge_attr,
                y=torch.hstack((n, y_cycles)),
            )

        elif self.features_type == "rrwp_double":
            E = noisy_data["E_t"].float()[..., 1:].sum(-1)  # bs, n, n
            rrwp_edge_attr = self.RRWP(E, k=self.rrwp_steps)
            rrwp_edge_attr_wo_norm = self.RWP(E, k=self.rrwp_steps)

            # Normalize the rrwp_edge_attr_wo_norm
            max_value = rrwp_edge_attr_wo_norm.max(dim=1, keepdim=True).values
            max_value = max_value.max(dim=2, keepdim=True).values
            rrwp_edge_attr_wo_norm = rrwp_edge_attr_wo_norm / max_value

            rrwp_edge_attr = torch.cat((rrwp_edge_attr, rrwp_edge_attr_wo_norm), dim=-1)
            diag_index = torch.arange(rrwp_edge_attr.shape[1])
            rrwp_node_attr = rrwp_edge_attr[:, diag_index, diag_index, :]
            # self.eigenfeatures = EigenFeatures(mode='all')

            return utils.PlaceHolder(
                X=rrwp_node_attr,
                E=rrwp_edge_attr,
                y=torch.hstack((n, y_cycles)),
            )

        elif self.features_type == "rrwp_only":
            E = noisy_data["E_t"].float()[..., 1:].sum(-1)  # bs, n, n
            rrwp_edge_attr = self.RRWP(E, k=self.rrwp_steps)
            diag_index = torch.arange(rrwp_edge_attr.shape[1])
            rrwp_node_attr = rrwp_edge_attr[:, diag_index, diag_index, :]

            return utils.PlaceHolder(
                X=rrwp_node_attr,
                E=rrwp_edge_attr,
                y=n,
            )

        elif self.features_type == "rrwp_comp":
            E = noisy_data["E_t"].float()[..., 1:].sum(-1)  # bs, n, n
            rrwp_edge_attr = self.RRWP(E, k=int(self.rrwp_steps / 2))
            diag_index = torch.arange(rrwp_edge_attr.shape[1])
            rrwp_node_attr = rrwp_edge_attr[:, diag_index, diag_index, :]

            comp_E = 1 - noisy_data["E_t"].float()[..., 1:].sum(-1)  # bs, n, n
            comp_rrwp_edge_attr = self.RRWP(comp_E, k=int(self.rrwp_steps / 2))
            comp_rrwp_node_attr = comp_rrwp_edge_attr[:, diag_index, diag_index, :]

            return utils.PlaceHolder(
                X=torch.cat((rrwp_node_attr, comp_rrwp_node_attr), dim=-1),
                E=torch.cat((rrwp_edge_attr, comp_rrwp_edge_attr), dim=-1),
                y=torch.hstack((n, y_cycles)),
            )

        elif self.features_type == "all":
            eigenfeatures = self.eigenfeatures(noisy_data)
            E = noisy_data["E_t"]
            extra_edge_attr = torch.zeros((*E.shape[:-1], 0)).type_as(E)
            n_components, batched_eigenvalues, nonlcc_indicator, k_lowest_eigvec = (
                eigenfeatures  # (bs, 1), (bs, 10),
            )

            return utils.PlaceHolder(
                X=torch.cat(
                    (x_cycles, nonlcc_indicator, k_lowest_eigvec),
                    dim=-1,
                ),
                E=extra_edge_attr,
                y=torch.hstack((n, y_cycles, n_components, batched_eigenvalues)),
            )

        else:
            raise ValueError(f"Features type {self.features_type} not implemented")


class RRWPFeatures:
    def __init__(self, k=10, normalize=True):
        self.k = k
        self.normalize = normalize

    def __call__(self, E, k=None):
        k = k or self.k

        (
            bs,
            n,
            _,
        ) = E.shape
        if self.normalize:
            degree = torch.zeros(bs, n, n, device=E.device)
            to_fill = 1 / (E.sum(dim=-1).float())
            to_fill[E.sum(dim=-1).float() == 0] = 0
            degree = torch.diagonal_scatter(degree, to_fill, dim1=1, dim2=2)
            E = degree @ E

        id = torch.eye(n, device=E.device).unsqueeze(0).repeat(bs, 1, 1)
        rrwp_list = [id]

        for i in range(k - 1):
            cur_rrwp = rrwp_list[-1] @ E
            rrwp_list.append(cur_rrwp)

        return torch.stack(rrwp_list, -1)


class ScatteringFeatures:
    """Pairwise geometric-scattering positional encoding, drop-in alternative to RRWP.

    Built from the same masked binary adjacency and the same safe 1/rowsum degree
    handling as ``RRWPFeatures``. Uses the lazy random walk T = 0.5*(I + P) by
    default (P = D^-1 A row-stochastic), which folds the spectrum from [-1, 1] to
    [0, 1] so differenced dyadic powers (the wavelets) decay monotonically instead
    of picking up sign-oscillation of slow modes on near-bipartite structure.

    Output layout matches RRWP exactly: a (bs, n, n, C) edge tensor whose diagonal
    is taken as the node tensor by the caller.

      first-order  (primary):  C = J + 1   channels  -> stack of Psi_0..Psi_J
      second-order (sub-flag): + J(J+1)/2  channels  -> M_{j,j'} = Psi_{j'} @ |Psi_j|, j' > j
    """

    def __init__(self, J=4, lazy=True, second_order=False):
        self.J = J
        self.lazy = lazy
        self.second_order = second_order

    def __call__(self, E, node_mask, J=None, lazy=None, second_order=None):
        J = self.J if J is None else J
        lazy = self.lazy if lazy is None else lazy
        second_order = self.second_order if second_order is None else second_order

        bs, n, _ = E.shape

        # P = D^-1 A (row-stochastic), identical safe-degree handling to RRWP:
        # zero-degree rows (isolated *and* padded nodes) get a 0 row, not inf.
        degree = torch.zeros(bs, n, n, device=E.device)
        to_fill = 1 / (E.sum(dim=-1).float())
        to_fill[E.sum(dim=-1).float() == 0] = 0
        degree = torch.diagonal_scatter(degree, to_fill, dim1=1, dim2=2)
        P = degree @ E

        id = torch.eye(n, device=E.device).unsqueeze(0).repeat(bs, 1, 1)
        T = 0.5 * (id + P) if lazy else P

        # Dyadic powers T^(2^m) for m = 0..J by repeated squaring.
        powers = [T]  # powers[m] == T^(2^m); powers[0] == T^1
        for _ in range(J):
            powers.append(powers[-1] @ powers[-1])

        # Wavelets: Psi_0 = I - T ; Psi_j = T^(2^(j-1)) - T^(2^j) for j = 1..J.
        psis = [id - T]
        for j in range(1, J + 1):
            psis.append(powers[j - 1] - powers[j])

        # Reuse the node mask: zero padded rows/cols in every Psi. Outer product
        # of the node mask gives the valid-edge mask (bs, n, n).
        mask = (node_mask.unsqueeze(1) * node_mask.unsqueeze(2)).to(E.dtype)
        psis = [psi * mask for psi in psis]

        channels = list(psis)  # first-order: J + 1 channels

        if second_order:
            # M_{j,j'} = Psi_{j'} @ |Psi_j| for j' > j. Inputs already masked, and
            # matmul preserves the zeroed padded rows/cols; re-mask for safety.
            abs_psis = [psi.abs() for psi in psis]
            for j in range(J + 1):
                for jp in range(j + 1, J + 1):
                    channels.append((psis[jp] @ abs_psis[j]) * mask)

        return torch.stack(channels, -1)


class WalkPE:
    """Matched walk-based positional encodings for the wavelet-PE evaluation.

    All three conditions share ONE operator -- the lazy walk M = 0.5*(I + D^-1 A) --
    so only the *basis* differs (the brief's "only the PE changes" rule). Lazy is
    mandatory here: Test-1's backbone is a cycle (bipartite), on which the raw walk
    D^-1 A oscillates in sign across powers; lazying folds the spectrum to [0, 1].

      consec  : [M^1, M^2, ..., M^K]                    -> K     channels (reach K,   linear)
      dyadic  : [M^1, M^2, M^4, ..., M^{2^J}]           -> J + 1 channels (reach 2^J, log)
      wavelet : [I-M, M-M^2, ..., M^{2^(J-1)}-M^{2^J}]  -> J + 1 channels (same span as dyadic)

    Output: (bs, n, n, C) edge tensor in RRWP's layout; padded rows/cols zeroed.
    Budget convention (equal TOTAL channels): consec K = J + 1 vs dyadic/wavelet J.
    """

    def __init__(self, mode="wavelet", J=4, K=5, lazy=True):
        self.mode, self.J, self.K, self.lazy = mode, J, K, lazy

    def _operator(self, E):
        bs, n, _ = E.shape
        rowsum = E.sum(dim=-1).float()
        to_fill = 1 / rowsum
        to_fill[rowsum == 0] = 0  # safe degree: isolated/padded -> 0 row, not inf
        degree = torch.zeros(bs, n, n, device=E.device)
        degree = torch.diagonal_scatter(degree, to_fill, dim1=1, dim2=2)
        P = degree @ E
        id = torch.eye(n, device=E.device).unsqueeze(0).repeat(bs, 1, 1)
        T = 0.5 * (id + P) if self.lazy else P
        return id, T

    def __call__(self, E, node_mask, mode=None, J=None, K=None):
        mode = self.mode if mode is None else mode
        J = self.J if J is None else J
        K = self.K if K is None else K
        id, T = self._operator(E)
        mask = (node_mask.unsqueeze(1) * node_mask.unsqueeze(2)).to(E.dtype)

        if mode == "consec":
            chans, cur = [], T
            for _ in range(K):
                chans.append(cur)
                cur = cur @ T
        elif mode in ("dyadic", "wavelet"):
            powers = [T]  # powers[m] == T^(2^m)
            for _ in range(J):
                powers.append(powers[-1] @ powers[-1])
            if mode == "dyadic":
                chans = list(powers)  # J + 1
            else:
                chans = [id - T] + [powers[j - 1] - powers[j] for j in range(1, J + 1)]
        elif mode == "scatter2":
            # Pairwise second-order scattering (Test 4), C=8: 4 first-order
            # {Psi_1,Psi_2,Psi_3,lowpass=M^8} + 4 second-order S_{j1,j2}=Psi_{j2}@|Psi_{j1}|.
            powers = [T]  # M^1,2,4,8,16 (need M^16 for Psi_4)
            for _ in range(4):
                powers.append(powers[-1] @ powers[-1])
            psi = [(powers[j - 1] - powers[j]) * mask for j in range(1, 5)]  # Psi_1..Psi_4
            lowpass = powers[3] * mask  # M^8
            ap = [p.abs() for p in psi]
            chans = [
                psi[0], psi[1], psi[2], lowpass,          # first-order
                psi[1] @ ap[0],   # S_{1,2}
                psi[2] @ ap[0],   # S_{1,3}
                psi[2] @ ap[1],   # S_{2,3}
                psi[3] @ ap[1],   # S_{2,4}
            ]
        else:
            raise ValueError(f"Unknown WalkPE mode {mode}")

        chans = [c * mask for c in chans]
        return torch.stack(chans, -1)


class NodeScattering:
    """Geometric-scattering NODE features (Test-2 Check B): cascaded |Psi_j x| on a
    node signal x, entering the node-feature slot -- NOT a pairwise bias. The modulus
    makes this a genuinely NONLINEAR multiscale transform (unlike the linear pairwise
    walk-PEs). Its budget is its own channel/param count, NOT matched to the trio.

      order 1: [ |Psi_j x| ]_{j=0..J}                         -> J+1 node channels
      order 2: + [ |Psi_j' |Psi_j x|| ]_{j'>j}                -> + J(J+1)/2 channels
    Shared lazy operator M = 0.5*(I + D^-1 A), same masking as the pairwise PEs.
    """

    def __init__(self, J=4, lazy=True, order=2, signal="degree"):
        self.J, self.lazy, self.order, self.signal = J, lazy, order, signal

    def __call__(self, E, node_mask):
        bs, n, _ = E.shape
        rowsum = E.sum(dim=-1).float()
        to_fill = 1 / rowsum
        to_fill[rowsum == 0] = 0
        degree = torch.diagonal_scatter(torch.zeros(bs, n, n, device=E.device),
                                        to_fill, dim1=1, dim2=2)
        P = degree @ E
        id = torch.eye(n, device=E.device).unsqueeze(0).repeat(bs, 1, 1)
        T = 0.5 * (id + P) if self.lazy else P
        powers = [T]
        for _ in range(self.J):
            powers.append(powers[-1] @ powers[-1])
        psis = [id - T] + [powers[j - 1] - powers[j] for j in range(1, self.J + 1)]

        vmask = node_mask.unsqueeze(-1).to(E.dtype)  # (bs, n, 1)
        deg = E.sum(dim=-1, keepdim=True).float()      # node signal
        x = deg if self.signal == "degree" else torch.ones_like(deg)
        x = x * vmask

        s1 = [(psi @ x).abs() for psi in psis]  # first order: J+1 x (bs, n, 1)
        feats = list(s1)
        if self.order >= 2:
            for j in range(len(psis)):
                for jp in range(j + 1, len(psis)):
                    feats.append((psis[jp] @ s1[j]).abs())
        return torch.cat(feats, dim=-1) * vmask  # (bs, n, C)


class NodeCycleFeatures:
    def __init__(self):
        self.kcycles = KNodeCycles()

    def __call__(self, noisy_data):
        adj_matrix = noisy_data["E_t"][..., 1:].sum(dim=-1).float()

        x_cycles, y_cycles = self.kcycles.k_cycles(
            adj_matrix=adj_matrix
        )  # (bs, n_cycles)
        x_cycles = x_cycles.type_as(adj_matrix) * noisy_data["node_mask"].unsqueeze(-1)
        # Avoid large values when the graph is dense
        x_cycles = x_cycles / 10
        y_cycles = y_cycles / 10
        x_cycles[x_cycles > 1] = 1
        y_cycles[y_cycles > 1] = 1
        return x_cycles, y_cycles


class EigenFeatures:
    """
    Code taken from : https://github.com/Saro00/DGN/blob/master/models/pytorch/eigen_agg.py
    """

    def __init__(self, mode):
        """mode: 'eigenvalues' or 'all'"""
        self.mode = mode

    def __call__(self, noisy_data):
        E_t = noisy_data["E_t"]
        mask = noisy_data["node_mask"]
        A = E_t[..., 1:].sum(dim=-1).float() * mask.unsqueeze(1) * mask.unsqueeze(2)
        # L = compute_laplacian(A, normalize="sym")
        L = compute_laplacian(A, normalize=False)
        mask_diag = 2 * L.shape[-1] * torch.eye(A.shape[-1]).type_as(L).unsqueeze(0)
        mask_diag = mask_diag * (~mask.unsqueeze(1)) * (~mask.unsqueeze(2))
        L = L * mask.unsqueeze(1) * mask.unsqueeze(2) + mask_diag

        if self.mode == "eigenvalues":
            eigvals = torch.linalg.eigvalsh(L)  # bs, n
            eigvals = eigvals.type_as(A) / torch.sum(mask, dim=1, keepdim=True)

            n_connected_comp, batch_eigenvalues = get_eigenvalues_features(
                eigenvalues=eigvals
            )
            return n_connected_comp.type_as(A), batch_eigenvalues.type_as(A)

        elif self.mode == "all":
            eigvals, eigvectors = torch.linalg.eigh(L)
            # print(eigvals)
            eigvals = eigvals.type_as(A) / torch.sum(mask, dim=1, keepdim=True)
            eigvectors = eigvectors * mask.unsqueeze(2) * mask.unsqueeze(1)
            # Retrieve eigenvalues features
            n_connected_comp, batch_eigenvalues = get_eigenvalues_features(
                eigenvalues=eigvals
            )

            # Retrieve eigenvectors features
            nonlcc_indicator, k_lowest_eigenvector = get_eigenvectors_features(
                vectors=eigvectors,
                node_mask=noisy_data["node_mask"],
                n_connected=n_connected_comp,
            )
            return (
                n_connected_comp,
                batch_eigenvalues,
                nonlcc_indicator,
                k_lowest_eigenvector,
            )
        else:
            raise NotImplementedError(f"Mode {self.mode} is not implemented")


def compute_laplacian(adjacency, normalize: bool):
    """
    adjacency : batched adjacency matrix (bs, n, n)
    normalize: can be None, 'sym' or 'rw' for the combinatorial, symmetric normalized or random walk Laplacians
    Return:
        L (n x n ndarray): combinatorial or symmetric normalized Laplacian.
    """
    diag = torch.sum(adjacency, dim=-1)  # (bs, n)
    n = diag.shape[-1]
    D = torch.diag_embed(diag)  # Degree matrix      # (bs, n, n)
    combinatorial = D - adjacency  # (bs, n, n)

    if not normalize:
        return (combinatorial + combinatorial.transpose(1, 2)) / 2

    diag0 = diag.clone()
    diag[diag == 0] = 1e-12

    diag_norm = 1 / torch.sqrt(diag)  # (bs, n)
    D_norm = torch.diag_embed(diag_norm)  # (bs, n, n)
    L = torch.eye(n, device=adjacency.device).unsqueeze(0) - D_norm @ adjacency @ D_norm
    L[diag0 == 0] = 0
    return (L + L.transpose(1, 2)) / 2


def get_eigenvalues_features(eigenvalues, k=5):
    """
    values : eigenvalues -- (bs, n)
    node_mask: (bs, n)
    k: num of non zero eigenvalues to keep
    """
    ev = eigenvalues
    bs, n = ev.shape
    n_connected_components = (ev < 1e-5).sum(dim=-1)
    try:
        assert (n_connected_components > 0).all(), (n_connected_components, ev)
    except:
        import pdb

        pdb.set_trace()

    to_extend = max(n_connected_components) + k - n
    if to_extend > 0:
        eigenvalues = torch.hstack(
            (eigenvalues, 2 * torch.ones(bs, to_extend).type_as(eigenvalues))
        )
    indices = torch.arange(k).type_as(eigenvalues).long().unsqueeze(
        0
    ) + n_connected_components.unsqueeze(1)
    first_k_ev = torch.gather(eigenvalues, dim=1, index=indices)
    return n_connected_components.unsqueeze(-1), first_k_ev


def get_eigenvectors_features(vectors, node_mask, n_connected, k=2):
    """
    vectors (bs, n, n) : eigenvectors of Laplacian IN COLUMNS
    returns:
        not_lcc_indicator : indicator vectors of largest connected component (lcc) for each graph  -- (bs, n, 1)
        k_lowest_eigvec : k first eigenvectors for the largest connected component   -- (bs, n, k)
    """
    bs, n = vectors.size(0), vectors.size(1)

    # Create an indicator for the nodes outside the largest connected components
    first_ev = torch.round(vectors[:, :, 0], decimals=3) * node_mask  # bs, n
    # Add random value to the mask to prevent 0 from becoming the mode
    random = torch.randn(bs, n, device=node_mask.device) * (~node_mask)  # bs, n
    first_ev = first_ev + random
    most_common = torch.mode(first_ev, dim=1).values  # values: bs -- indices: bs
    mask = ~(first_ev == most_common.unsqueeze(1))
    not_lcc_indicator = (mask * node_mask).unsqueeze(-1).float()

    # Get the eigenvectors corresponding to the first nonzero eigenvalues
    to_extend = max(n_connected) + k - n
    if to_extend > 0:
        vectors = torch.cat(
            (vectors, torch.zeros(bs, n, to_extend).type_as(vectors)), dim=2
        )  # bs, n , n + to_extend
    indices = torch.arange(k).type_as(vectors).long().unsqueeze(0).unsqueeze(
        0
    ) + n_connected.unsqueeze(
        2
    )  # bs, 1, k
    indices = indices.expand(-1, n, -1)  # bs, n, k
    first_k_ev = torch.gather(vectors, dim=2, index=indices)  # bs, n, k
    first_k_ev = first_k_ev * node_mask.unsqueeze(2)

    return not_lcc_indicator, first_k_ev


def batch_trace(X):
    """
    Expect a matrix of shape B N N, returns the trace in shape B
    :param X:
    :return:
    """
    diag = torch.diagonal(X, dim1=-2, dim2=-1)
    trace = diag.sum(dim=-1)
    return trace


def batch_diagonal(X):
    """
    Extracts the diagonal from the last two dims of a tensor
    :param X:
    :return:
    """
    return torch.diagonal(X, dim1=-2, dim2=-1)


class KNodeCycles:
    """Builds cycle counts for each node in a graph."""

    def __init__(self):
        super().__init__()

    def calculate_kpowers(self):
        self.k1_matrix = self.adj_matrix.float()
        self.d = self.adj_matrix.sum(dim=-1)
        self.k2_matrix = self.k1_matrix @ self.adj_matrix.float()
        self.k3_matrix = self.k2_matrix @ self.adj_matrix.float()
        self.k4_matrix = self.k3_matrix @ self.adj_matrix.float()
        self.k5_matrix = self.k4_matrix @ self.adj_matrix.float()
        self.k6_matrix = self.k5_matrix @ self.adj_matrix.float()

    def k3_cycle(self):
        """tr(A ** 3)."""
        c3 = batch_diagonal(self.k3_matrix)
        return (c3 / 2).unsqueeze(-1).float(), (torch.sum(c3, dim=-1) / 6).unsqueeze(
            -1
        ).float()

    def k4_cycle(self):
        diag_a4 = batch_diagonal(self.k4_matrix)
        c4 = (
            diag_a4
            - self.d * (self.d - 1)
            - (self.adj_matrix @ self.d.unsqueeze(-1)).sum(dim=-1)
        )
        return (c4 / 2).unsqueeze(-1).float(), (torch.sum(c4, dim=-1) / 8).unsqueeze(
            -1
        ).float()

    def k5_cycle(self):
        diag_a5 = batch_diagonal(self.k5_matrix)
        triangles = batch_diagonal(self.k3_matrix)
        c5 = (
            diag_a5
            - 2 * triangles * self.d
            - (self.adj_matrix @ triangles.unsqueeze(-1)).sum(dim=-1)
            + triangles
        )
        return (c5 / 2).unsqueeze(-1).float(), (c5.sum(dim=-1) / 10).unsqueeze(
            -1
        ).float()

    def k6_cycle(self):
        term_1_t = batch_trace(self.k6_matrix)
        term_2_t = batch_trace(self.k3_matrix**2)
        term3_t = torch.sum(self.adj_matrix * self.k2_matrix.pow(2), dim=[-2, -1])
        d_t4 = batch_diagonal(self.k2_matrix)
        a_4_t = batch_diagonal(self.k4_matrix)
        term_4_t = (d_t4 * a_4_t).sum(dim=-1)
        term_5_t = batch_trace(self.k4_matrix)
        term_6_t = batch_trace(self.k3_matrix)
        term_7_t = batch_diagonal(self.k2_matrix).pow(3).sum(-1)
        term8_t = torch.sum(self.k3_matrix, dim=[-2, -1])
        term9_t = batch_diagonal(self.k2_matrix).pow(2).sum(-1)
        term10_t = batch_trace(self.k2_matrix)

        c6_t = (
            term_1_t
            - 3 * term_2_t
            + 9 * term3_t
            - 6 * term_4_t
            + 6 * term_5_t
            - 4 * term_6_t
            + 4 * term_7_t
            + 3 * term8_t
            - 12 * term9_t
            + 4 * term10_t
        )
        return None, (c6_t / 12).unsqueeze(-1).float()

    def k_cycles(self, adj_matrix, verbose=False):
        self.adj_matrix = adj_matrix
        self.calculate_kpowers()

        k3x, k3y = self.k3_cycle()
        assert (k3x >= -0.1).all()

        k4x, k4y = self.k4_cycle()
        assert (k4x >= -0.1).all()

        k5x, k5y = self.k5_cycle()
        assert (k5x >= -0.1).all(), k5x

        _, k6y = self.k6_cycle()
        assert (k6y >= -0.1).all()

        kcyclesx = torch.cat([k3x, k4x, k5x], dim=-1)
        kcyclesy = torch.cat([k3y, k4y, k5y, k6y], dim=-1)
        return kcyclesx, kcyclesy
