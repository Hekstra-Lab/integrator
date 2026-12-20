"""`svae_merging_lorentz_d2` whose Laue harmonic overlaps are modelled as a sum of orders.

An observation indexed n*h0 at wavelength lam lies on the ray of every order m*h0, which diffracts
at lam*n/m and d*n/m.  When other orders fall in the spectrum's band the spot is their sum, and the
generative model of its pixels is

    c_p ~ Poisson( sum_k s_k I_{h_k} p_p + b ),      s_k = s(lam_k, x, y, d_k, image),

one profile (the orders share a ray, so a position and a footprint) and one background, with each
order's own scale: the spectrum and the Lorentz factor are evaluated at that order's wavelength and
d.  `svae_merging` credits the whole spot to the indexed order, which on hewl_1118 put reflections
whose observations are mostly overlapped 2.5 robust sd high in log F against |F_calc|.

The model stays conjugate.  Each pixel count is already split Binomially into signal r c and
background (1 - r) c; the signal part is split again, Multinomially, among the orders with
weights w_k = s_k I_k / sum_j s_j I_j, which is the Poisson superposition's own posterior split.
Given the split, every I_h has a Gamma posterior with

    alpha_h = alpha_W + sum_{(i,k): h_k = h} w_ik sum_p r_ip c_ip,
    beta_h  = tau_h   + sum_{(i,k): h_k = h} s_ik sum_p p_ip,

so an overlapped observation contributes its full exposure to every order it carries and a share
of its signal to each.  The weights depend on the I_h they produce; they are solved by EM inside the
batch (`harmonic_em_iters` passes from equal intensities, without gradient), then held fixed for one
differentiable pass, as `gate_em_iters` does for the signal/background split.  The joint posterior
over the orders of one spot is not a product of Gammas; this is the mean-field factorisation with
the split as the auxiliary variable.

Everything needs the orders of one spot in one batch, which the loader does by grouping on
`harmonic_group_id` (connected components of `nonanom_id` under "shares a spot with"; see
`scripts/poly/add_harmonic_orders.py`).  An observation without other orders has one weight equal
to 1 and reduces to the parent exactly.

Reads `harmonic_asu_id_k`, `harmonic_wavelength_k`, `harmonic_d_k` (k = 1, 2, ...) from the batch;
`n_hkl` must cover the ids the script added for orders never observed as a row, and
`asu_id_to_hkl_path` must point at the table that names them, which the merged exports read.
"""

from typing import Any

import torch
from torch import Tensor
from torch.distributions import Gamma

from integrator.model.integrators.hierarchical_integrator import _add_group_outputs
from integrator.model.integrators.integrator_utils import (
    IntegratorBaseOutputs,
    _assemble_outputs,
)
from integrator.model.scaling.svae_merging_lorentz_d2 import (
    SVAEMergingLorentzD2Integrator,
)

HARMONIC_EM_ITERS = 10


def harmonic_order_columns(metadata: dict) -> int:
    """How many `harmonic_asu_id_k` columns the batch carries (k = 1..K)."""
    k = 0
    while f"harmonic_asu_id_{k + 1}" in metadata:
        k += 1
    return k


class SVAEMergingLorentzD2HarmonicIntegrator(SVAEMergingLorentzD2Integrator):
    """`svae_merging_lorentz_d2` with harmonic overlaps as a sum of orders; see the module docstring."""

    harmonic_orders = True

    def __init__(self, cfg, loss, encoders, surrogates):
        super().__init__(cfg, loss, encoders, surrogates)
        unsupported = {
            "gate_em_iters": self.gate_em_iters,
            "wilson_prior_per_obs": self.wilson_prior_per_obs,
            "merge_error_model": self.merge_error_model,
            "merge_dump_terms": self.merge_dump_terms,
            "bg_from_metadata": self.bg_from_metadata,
        }
        on = [k for k, v in unsupported.items() if v]
        if on:
            raise ValueError(f"{type(self).__name__} does not implement {on}")
        self.asu_id_to_hkl_path = getattr(cfg, "asu_id_to_hkl_path", None)
        self._ctx: dict | None = None

    # -- orders --------------------------------------------------------------------------------

    def _orders(self, metadata: dict, device: torch.device):
        """(B, 1+K) asu id, wavelength, d and validity; column 0 is the indexed order itself."""
        asu = [metadata["asu_id"].long().to(device).reshape(-1)]
        wl = [metadata["wavelength"].to(device).float().reshape(-1)]
        d = [metadata["d"].to(device).float().reshape(-1)]
        for k in range(1, harmonic_order_columns(metadata) + 1):
            asu.append(metadata[f"harmonic_asu_id_{k}"].long().to(device).reshape(-1))
            wl.append(metadata[f"harmonic_wavelength_{k}"].to(device).float().reshape(-1))
            d.append(metadata[f"harmonic_d_{k}"].to(device).float().reshape(-1))
        asu, wl, d = torch.stack(asu, 1), torch.stack(wl, 1), torch.stack(d, 1)
        return asu, wl, d, asu >= 0

    def _get_scale(self, metadata: dict, device: torch.device) -> Tensor:
        """The indexed order's scale; every order's scale is kept for the merge and the rate.

        Both `_forward_impl` and `finalize_merge` call this before the merge, with the batch's
        metadata, which is where the orders are read.
        """
        s0 = super()._get_scale(metadata, device)
        asu, wl, d, valid = self._orders(metadata, device)
        b = asu.shape[0]
        scales = torch.zeros(asu.shape, device=device, dtype=s0.dtype)
        scales[:, 0] = s0
        rows, cols = torch.nonzero(valid[:, 1:], as_tuple=True)
        if rows.numel():
            sub = {}
            for key, v in metadata.items():
                if torch.is_tensor(v) and v.shape[:1] == (b,):
                    sub[key] = v.to(device)[rows]
            sub["wavelength"] = wl[rows, cols + 1]
            sub["d"] = d[rows, cols + 1]
            scales[rows, cols + 1] = super()._get_scale(sub, device)
        centric = metadata.get("centric")
        self._ctx = {
            "asu": asu,
            "wl": wl,
            "d": d,
            "valid": valid,
            "scale": scales,
            "centric": None if centric is None else torch.as_tensor(centric).bool().to(device).reshape(-1),
        }
        return s0

    # -- merge ---------------------------------------------------------------------------------

    def _responsibility_merge(
        self,
        logits: Tensor,
        gate: Tensor,
        counts: Tensor,
        scale: Tensor,  # noqa: ARG002 -- the indexed order's scale, also column 0 of the context
        profile_mean: Tensor,
        mask: Tensor,
        asu_ids: Tensor,  # noqa: ARG002 -- column 0 of the context
        d_per_obs: Tensor,  # noqa: ARG002 -- column 0 of the context
        group_labels: Tensor | None,
        wl_per_obs: Tensor | None = None,  # noqa: ARG002
        extras: dict | None = None,
        bg_pin: Tensor | None = None,
    ):
        """Conjugate merge with each overlapped observation's signal split among its orders.

        Returns `(qi_h, alpha_h, beta_h, inverse, unique, tau_h, qbg, r)` like the parent, with
        `inverse` the indexed order's row; the (observation, order) pairs are kept in `self._ctx`.
        """
        if extras is not None or bg_pin is not None:
            raise ValueError(f"{type(self).__name__} does not implement extras or a pinned background")
        ctx = self._ctx
        device = counts.device
        b = counts.shape[0]
        m = mask.reshape(b, -1).float()
        c = counts.clamp(min=0).reshape(b, -1).float() * m
        g = gate if gate.ndim == 2 else gate.unsqueeze(-1)
        r = torch.sigmoid(logits + g) * m
        total_counts = c.sum(dim=-1)
        sig_counts = (r * c).sum(dim=-1)
        bg_counts = total_counts - sig_counts
        n_pix = m.sum(dim=-1).clamp(min=1.0)

        # pairs: the indexed orders first (all b), then the other orders
        valid = ctx["valid"]
        rows, cols = torch.nonzero(valid[:, 1:], as_tuple=True)
        cols = cols + 1
        ar = torch.arange(b, device=device)
        pair_obs = torch.cat([ar, rows])
        pair_asu = torch.cat([ctx["asu"][:, 0], ctx["asu"][rows, cols]])
        pair_scale = torch.cat([ctx["scale"][:, 0], ctx["scale"][rows, cols]])
        pair_d = torch.cat([ctx["d"][:, 0], ctx["d"][rows, cols]])
        pair_wl = torch.cat([ctx["wl"][:, 0], ctx["wl"][rows, cols]])
        unique, pair_inv = torch.unique(pair_asu, return_inverse=True)
        n_h = unique.numel()

        def per_hkl(v):
            return torch.zeros(n_h, device=device, dtype=v.dtype).scatter_add_(0, pair_inv, v)

        def per_obs(v):
            return torch.zeros(b, device=device, dtype=v.dtype).scatter_add_(0, pair_obs, v)

        cnt = per_hkl(torch.ones_like(pair_d))
        extra = {"wavelength": per_hkl(pair_wl) / cnt.clamp(min=1.0)}
        tau_h = self._wilson_tau((per_hkl(pair_d) / cnt.clamp(min=1.0)).clamp(min=1e-6), extra)

        pair_exposure = pair_scale * (profile_mean * m).sum(dim=-1)[pair_obs]
        beta_h = tau_h + per_hkl(pair_exposure)

        # the Multinomial split of each observation's signal among its orders, by EM
        with torch.no_grad():
            sig_d = sig_counts.detach()
            beta_d = beta_h.detach().clamp(min=1e-12)
            expo_d = pair_exposure.detach()
            w = expo_d / per_obs(expo_d).clamp(min=1e-30)[pair_obs]
            if rows.numel():
                for _ in range(HARMONIC_EM_ITERS):
                    i_hat = (self.alpha_W + per_hkl(w * sig_d[pair_obs])) / beta_d
                    num = expo_d * i_hat[pair_inv]
                    w = num / per_obs(num).clamp(min=1e-30)[pair_obs]
            w[:b] = torch.where(valid[:, 1:].any(dim=1), w[:b], torch.ones_like(w[:b]))

        alpha_h = self.alpha_W + per_hkl(w * sig_counts[pair_obs])
        qi_h = Gamma(alpha_h.clamp(min=1e-6), beta_h.clamp(min=1e-12))

        bg_a0, bg_b0 = self._bg_prior(group_labels, b, device)
        qbg = Gamma((bg_a0 + bg_counts).clamp(min=1e-6), (bg_b0 + n_pix).clamp(min=1e-12))

        ctx.update(pair_obs=pair_obs, pair_inv=pair_inv, pair_scale=pair_scale, pair_weight=w, n_obs=b)
        return qi_h, alpha_h, beta_h, pair_inv[:b], unique, tau_h, qbg, r

    def _wilson_kl_per_hkl(self, qi_h: Gamma, tau_h: Tensor, centric: Tensor | None = None) -> Tensor:
        """The parent's KL, with the centric flag also set on rows reached only as another order.

        A multiple of a centric index is centric, so each order takes its observation's flag.
        """
        ctx = self._ctx
        if centric is not None and ctx is not None and ctx.get("centric") is not None and "pair_inv" in ctx:
            if ctx["pair_inv"].numel() and centric.shape[0] == tau_h.shape[0]:
                centric = centric.clone()
                centric[ctx["pair_inv"]] = ctx["centric"][ctx["pair_obs"]]
        return super()._wilson_kl_per_hkl(qi_h, tau_h, centric)

    # -- forward -------------------------------------------------------------------------------

    def _forward_impl(
        self,
        counts: Tensor,
        shoebox: Tensor,
        mask: Tensor,
        metadata: dict,
    ) -> dict[str, Any]:
        """`SVAEMergingIntegrator._forward_impl` with the signal rate summed over orders.

        The one change is `sum_k s_k I_{h_k}` in place of `s I_h` in the pixel rate.
        """
        counts = torch.clamp(counts, min=0)
        b = shoebox.shape[0]
        device = shoebox.device
        shoebox_reshaped = (shoebox * mask).reshape(b, 1, *self.shoebox_shape)

        x_profile = self.encoders["profile"](shoebox_reshaped)
        x_k_i = self.encoders["k_i"](shoebox_reshaped)
        qp = self.surrogates["qp"](x_profile, mc_samples=self.mc_samples, metadata=metadata, mask=mask)
        profile_mean, profile_logits, _ = self._profile_terms(qp, b, device)

        scale = self._get_scale(metadata, device)
        asu_ids = metadata["asu_id"].long().to(device)
        d_obs = metadata["d"].to(device).float()
        group_labels = metadata["group_label"].long().to(device) if "group_label" in metadata else None

        gate = self._gate(x_k_i)
        qi_h, alpha_h, beta_h, inverse, unique_hkls, tau_h, qbg, responsibility = self._responsibility_merge(
            profile_logits,
            gate,
            counts,
            scale,
            profile_mean,
            mask,
            asu_ids,
            d_obs,
            group_labels,
            metadata["wavelength"].to(device).float() if "wavelength" in metadata else None,
            bg_pin=self._get_bg_pin(metadata, device),
        )
        ctx = self._ctx

        zI_h = qi_h.rsample([self.mc_samples]).clamp(min=1e-10)
        # sum over each observation's orders of s_k I_{h_k}: (S, B)
        pair_sig = zI_h[:, ctx["pair_inv"]] * ctx["pair_scale"].unsqueeze(0)
        sig = torch.zeros(zI_h.shape[0], b, device=device, dtype=pair_sig.dtype).index_add_(
            1, ctx["pair_obs"], pair_sig
        )
        zI_scaled = sig.unsqueeze(-1).permute(1, 0, 2)
        zbg = qbg.rsample([self.mc_samples]).unsqueeze(-1).permute(1, 0, 2)
        _, _, zp = self._profile_terms(qp, b, device)
        rate = zI_scaled * zp + zbg

        if "is_coset" in metadata:
            coset = metadata["is_coset"].bool().view(-1, 1, 1)
            rate = torch.where(coset, zbg, rate)

        qi = Gamma(alpha_h[inverse].clamp(min=1e-6), beta_h[inverse].clamp(min=1e-12))
        out = IntegratorBaseOutputs(
            rates=rate,
            counts=counts,
            mask=mask,
            qbg=qbg,
            qp=qp,
            qi=qi,
            zp=zp,
            zbg=zbg,
            metadata=metadata,
        )
        out = _assemble_outputs(out)
        out["asu_id"] = asu_ids
        if "group_label" in metadata:
            _add_group_outputs(out, metadata, self.loss)

        return {
            "forward_out": out,
            "qp": qp,
            "qi": qi,
            "qbg": qbg,
            "qi_h": qi_h,
            "alpha_h": alpha_h,
            "beta_h": beta_h,
            "tau_h": tau_h,
            "inverse": inverse,
            "unique_hkls": unique_hkls,
            "scale": scale,
            "responsibility": responsibility,
            # (B, 1+K), column 0 the indexed order, -1 / 0 where there is none: for the rb export
            "order_asu": torch.where(ctx["valid"], ctx["asu"], torch.full_like(ctx["asu"], -1)),
            "order_scale": torch.where(ctx["valid"], ctx["scale"], torch.zeros_like(ctx["scale"])),
            "order_d": torch.where(ctx["valid"], ctx["d"], torch.zeros_like(ctx["d"])),
        }
