""" Losses and Metrics """

import torch
import torch.nn as nn
from typing import Tuple, List
import numpy as np
from utils import comm
from distributed.mappings import (
    allreduce_forward_identity_backward,
    allgather_forward_split_backward,
    split_forward_allgather_backward,
)
from torch_harmonics import RealSHT
import math
from utils.profiler_utils import profile_range

# Surface var weights used in graphcast
_GRAPHCAST_SFC = {
    "t2m": 1.0,
    "u10m": 0.1,
    "v10m": 0.1,
    "msl": 0.1,
    "tcwv": 0.1,
    "sp": 0.1,
}


def area_mean(field, weights=None):
    """Latitude-weighted mean over the last two dims. Weights average to 1."""
    if weights is not None:
        if isinstance(weights, torch.Tensor):
            weights = weights.to(dtype=field.dtype)
        field = field * weights
    num = field.sum(dim=(-1, -2))
    den = torch.tensor(
        field.shape[-2] * field.shape[-1], dtype=torch.float32, device=field.device
    )
    num = allreduce_forward_identity_backward(num, comm_name="sp1-sp2")
    den = allreduce_forward_identity_backward(den, comm_name="sp1-sp2")
    return num / den


def get_metric(metric, metadata, temporal_average=True):
    w = metadata["area_weights"]
    metrics = {
        "weighted_rmse": WeightedRMSE,
        "weighted_mse": WeightedMSE,
        "crps": CRPS,
        "ensemble_variance": EnsembleVariance,
        "spread_skill": SpreadSkillRatio,
    }
    if metric not in metrics:
        raise NotImplementedError("Metric %s is not implemented" % metric)
    return metrics[metric](weights=w, temporal_average=temporal_average)


def get_loss(cfg, metadata):

    if cfg.loss.loss_func in ["mse", "mse_weighted"]:
        return WeightedLoss.instantiate_from_cfg(
            cfg, channels=metadata["channels"], weights=metadata["area_weights"]
        )
    elif cfg.loss.loss_func in ["amse"]:
        return AMSELoss.instantiate_from_cfg(
            cfg,
            latitudes=metadata["global_latitudes"],
            longitudes=metadata["global_longitudes"],
            sp_shapes=metadata["sp_shapes"],
        )
    elif cfg.loss.loss_func == "crps":
        return CRPSLoss.instantiate_from_cfg(
            cfg, channels=metadata["channels"], weights=metadata["area_weights"]
        )
    elif cfg.loss.loss_func == "energy_score":
        return EnergyScoreLoss.instantiate_from_cfg(
            cfg, channels=metadata["channels"], weights=metadata["area_weights"]
        )
    else:
        raise NotImplementedError("Loss %s is not implemented" % cfg.loss.loss_func)


def build_ch_weights(channel_list, sfc_weights, pressure_weights):

    ch_idx = {var: channel_list.index(var) for var in channel_list}

    wt = np.ones((len(channel_list)))

    if sfc_weights:
        for var in channel_list:
            if var in _GRAPHCAST_SFC:
                wt[ch_idx[var]] *= _GRAPHCAST_SFC[var]

    if pressure_weights:
        for var in channel_list:
            if var not in _GRAPHCAST_SFC:
                level = int(var[1:])
                wt[ch_idx[var]] = 0.001 * level

    channel_weights = torch.from_numpy(wt)
    channel_weights = channel_weights[:, None, None] # CHW assumption
    channel_weights = channel_weights / torch.mean(channel_weights)
    return channel_weights


class WeightedLoss(nn.Module):

    @classmethod
    def instantiate_from_cfg(cls, cfg, channels, weights):
        return cls(
            sfc_weighting=cfg.loss.sfc_weights,
            pressure_weighting=cfg.loss.pressure_weights,
            area_weighting=cfg.loss.area_weights,
            channels=channels,
            weights=weights,
        )

    def __init__(
        self,
        sfc_weighting: bool = False,
        pressure_weighting: bool = False,
        area_weighting: bool = False,
        channels: List[str] = None,
        weights: torch.Tensor = None,
    ):
        """
        Args:
            sfc_weighting: bool, whether to weight surface variables
            pressure_weighting: bool, whether to weight pressure levels
            area_weighting: bool, whether to weight by area
            channels: List of channel names
            weights: Tensor of weights
        """

        super().__init__()

        # no area or channel weights by default
        self.area_weighting = area_weighting
        self.ch_weighting = pressure_weighting or sfc_weighting

        if area_weighting:
            assert weights is not None, "Weights needed for area weighting"
            self.register_buffer("weights", weights)

        if self.ch_weighting:
            assert channels is not None, "Channel list needed for ch weighting"
            self.register_buffer(
                "channel_weights",
                build_ch_weights(
                    channel_list=channels,
                    sfc_weights=sfc_weighting,
                    pressure_weights=pressure_weighting,
                ),
            )

    def forward(self, x, y):
        return self._reduce((x - y) ** 2)

    def _reduce(self, se):
        if self.area_weighting:
            se = se * self.weights
        if self.ch_weighting:
            se = se * self.channel_weights
        # careful: taking care of spatial parallel scaling and reduce since
        # shards could be uneven; batch parallel scaling is handled by DDP
        h, w = se.shape[-2], se.shape[-1]
        num_pixels = torch.tensor(h * w, dtype=torch.float32, device=se.device)
        num_pixels = allreduce_forward_identity_backward(num_pixels, comm_name="sp1-sp2")
        sse = allreduce_forward_identity_backward(torch.sum(se), comm_name="sp1-sp2")
        return sse / (num_pixels * math.prod(se.shape[:-2]))


def fair_crps(pred, target, dim):
    """Pointwise fair CRPS over the member dim of pred. target has no member dim.

    The spread term sum_ij |x_i - x_j| / (2E(E-1)) uses the sorted form, which is
    O(E log E) in compute and O(E) in memory instead of an E x E pairwise tensor.
    """
    e = pred.shape[dim]
    if e < 2:
        raise ValueError("CRPS requires at least 2 members")
    # float32: skill - spread cancels, which loses too much in bf16
    pred, target = pred.float(), target.float()
    skill = (pred - target.unsqueeze(dim)).abs().mean(dim=dim)
    order = torch.sort(pred, dim=dim).values
    coeff = 2 * torch.arange(1, e + 1, device=pred.device, dtype=pred.dtype) - e - 1
    shape = [1] * pred.ndim
    shape[dim] = e
    spread = (coeff.view(shape) * order).sum(dim=dim) / (e * (e - 1))
    return skill - spread


class CRPSLoss(WeightedLoss):
    """Fair CRPS loss. pred: (B, E, T, C, H, W), target: (B, T, C, H, W)."""

    def forward(self, pred, target):
        return self._reduce(fair_crps(pred, target, dim=1))


def _safe_sqrt(x, eps=1e-12):
    """Exact sqrt(0) == 0 in forward and finite zero gradient at x == 0 in backward."""
    return torch.where(x > 0, torch.sqrt(x.clamp_min(eps)), torch.zeros_like(x))


def fair_energy_score(pred, target, weights=None, dim=1, eps=1e-12):
    """Per-channel spatial fair Energy Score over the member dim of pred.

    Uses the area-weighted spatial RMS norm over the last two dims (H, W) so the
    loss is resolution-independent and on the same scale as RMSE / CRPS.
    Computes pairwise spread via a mean-centered Gram matrix (O(E * H * W) memory).
    pred: (..., E, ..., H, W) with member axis `dim`; target has no member dim.
    """
    e = pred.shape[dim]
    if e < 2:
        raise ValueError("Energy score requires at least 2 members")

    # float32 with autocast off: bmm would otherwise downcast to bf16, and
    # skill - spread cancellation needs float32 precision
    with torch.amp.autocast(pred.device.type, enabled=False):
        pred, target = pred.float(), target.float()
        pred_e = pred.movedim(dim, -3)  # (*lead, E, H, W)
        lead_shape = target.shape[:-2]
        n_loc = pred.shape[-2] * pred.shape[-1]

        diff = pred_e - target.unsqueeze(-3)
        centered = pred_e - pred_e.mean(dim=-3, keepdim=True)
        if weights is not None:
            weights = weights.to(device=pred.device, dtype=torch.float32).clamp_min(0.0)
            skill_sq = (diff * diff * weights).sum(dim=(-1, -2))
            centered = centered * torch.sqrt(weights)
        else:
            skill_sq = (diff * diff).sum(dim=(-1, -2))

        a = centered.reshape(-1, e, n_loc)
        gram = torch.bmm(a, a.transpose(1, 2))  # (N, E, E)

        # Single sp1-sp2 allreduce for skill sums and Gram matrix
        n_lead = a.shape[0]
        packed = torch.cat([skill_sq.reshape(n_lead, e), gram.reshape(n_lead, e * e)], dim=-1)
        packed = allreduce_forward_identity_backward(packed, comm_name="sp1-sp2")
        skill_sq = packed[:, :e]
        gram = packed[:, e:].reshape(n_lead, e, e)

        num_pixels = torch.tensor(n_loc, dtype=torch.float32, device=pred.device)
        num_pixels = allreduce_forward_identity_backward(num_pixels, comm_name="sp1-sp2")

        diag = gram.diagonal(dim1=-2, dim2=-1)
        tri_i, tri_j = torch.triu_indices(e, e, offset=1, device=pred.device)
        spread_sq = diag[:, tri_i] + diag[:, tri_j] - 2.0 * gram[:, tri_i, tri_j]

        skill = _safe_sqrt(skill_sq / num_pixels, eps=eps).mean(dim=-1)
        spread = _safe_sqrt(spread_sq / num_pixels, eps=eps).sum(dim=-1) / (e * (e - 1))
        return (skill - spread).reshape(lead_shape)


class EnergyScoreLoss(WeightedLoss):
    """Per-channel spatial fair Energy Score loss.

    pred: (B, E, T, C, H, W), target: (B, T, C, H, W).
    """

    def forward(self, pred, target):
        weights = self.weights if self.area_weighting else None
        es = fair_energy_score(pred, target, weights=weights, dim=1)
        if self.ch_weighting:
            es = es * self.channel_weights.view(-1)
        return es.mean()


class AMSELoss(nn.Module):

    @classmethod
    def instantiate_from_cfg(cls, cfg, latitudes, longitudes, sp_shapes):
        return cls(
            latitudes=latitudes,
            longitudes=longitudes,
            sp_shapes=sp_shapes,
            loss_type=cfg.loss.loss_func,
        )

    def __init__(
        self,
        latitudes: np.ndarray = None,
        longitudes: np.ndarray = None,
        sp_shapes: List[List[int]] = None,
        loss_type: str = None,
    ):
        """
        Args:
            latitudes: np.ndarray, latitudes : these are global latitudes not local
            longitudes: np.ndarray, longitudes : these are global longitudes not local
            sp_shapes: List[List[int]], spatial parallelism shapes for lat and lon
        """

        super().__init__()

        self.latitudes = latitudes
        self.longitudes = longitudes
        self.sp_shapes = sp_shapes
        self.loss_type = loss_type

        self.sht = RealSHT(
            len(latitudes),
            len(longitudes),
            lmax=len(latitudes),
            mmax=len(latitudes),
            grid="equiangular",
        )

    def _allgather_helper(self, x):
        x_gather = allgather_forward_split_backward(
            x, dim=-1, comm_name="sp2", shapes=self.sp_shapes[1]
        )
        x_gather = allgather_forward_split_backward(
            x_gather, dim=-2, comm_name="sp1", shapes=self.sp_shapes[0]
        )
        return x_gather

    def _split_helper(self, x):
        x_split = split_forward_allgather_backward(
            x, dim=-2, comm_name="sp1", shapes=self.sp_shapes[0]
        )
        x_split = split_forward_allgather_backward(
            x_split, dim=-1, comm_name="sp2", shapes=self.sp_shapes[1]
        )
        return x_split

    def forward(self, x, y):
        # WAR: allgather x and y for now instead of distributed SHT 
        x_gather = self._allgather_helper(x)
        y_gather = self._allgather_helper(y)

        x_gather = x_gather.to(torch.float64)
        y_gather = y_gather.to(torch.float64)
        with torch.autocast(
            "cuda", enabled=False
        ):
            xcoeffs = self.sht(x_gather)
            ycoeffs = self.sht(y_gather)

        xcoeffssq = torch.square(torch.abs(xcoeffs))
        ycoeffssq = torch.square(torch.abs(ycoeffs))
        xycohcoeffssq = torch.real(xcoeffs * ycoeffs.conj())

        # reduce over m
        xnorm2 = xcoeffssq[..., 0] + 2 * torch.sum(xcoeffssq[..., 1:], dim=-1)
        ynorm2 = ycoeffssq[..., 0] + 2 * torch.sum(ycoeffssq[..., 1:], dim=-1)
        xycoh = xycohcoeffssq[..., 0] + 2 * torch.sum(xycohcoeffssq[..., 1:], dim=-1)

        # compute sqrt
        xnorm = torch.sqrt(xnorm2)
        ynorm = torch.sqrt(ynorm2)
        xycoh = xycoh / (xnorm * ynorm)

        # compute equation (6) from the paper
        loss = torch.square(xnorm - ynorm) + 2 * torch.maximum(xnorm2, ynorm2) * (1 - xycoh)

        # sum over l
        loss = torch.sum(loss, dim=-1)

        return loss.mean()

def _reduce_metric(x, temporal_average):
    if temporal_average:
        while x.dim() > 1:
            x = torch.mean(x, dim=0)
    elif x.dim() > 1:
        x = torch.mean(x, dim=0)
    return x


class WeightedRMSE(nn.Module):
    """Weighted RMSE function"""

    def __init__(
        self,
        weights: torch.Tensor = None,
        temporal_average: bool = True,
    ):
        super().__init__()
        assert weights is not None, "Weights needed!"
        self.temporal_average = temporal_average
        self.register_buffer("weights", weights)

    @profile_range("weighted_rmse")
    def forward(self, pred, target):
        rmse = torch.sqrt(area_mean((pred - target) ** 2.0, self.weights))
        return _reduce_metric(rmse, self.temporal_average)


class WeightedMSE(nn.Module):
    """Weighted MSE function"""

    def __init__(
        self,
        weights: torch.Tensor = None,
        temporal_average: bool = True,
    ):
        super().__init__()
        self.temporal_average = temporal_average
        if weights is not None:
            self.register_buffer("weights", weights)
        else:
            self.weights = None

    def forward(self, pred, target):
        mse = area_mean((pred - target) ** 2.0, self.weights)
        return _reduce_metric(mse, self.temporal_average)


class CRPS(nn.Module):
    """WeatherBench 2 fair CRPS metric. pred: (E, ..., C, H, W), target: (..., C, H, W)."""

    def __init__(self, weights: torch.Tensor, temporal_average: bool = True):
        super().__init__()
        assert weights is not None, "Weights needed!"
        self.temporal_average = temporal_average
        self.register_buffer("weights", weights)

    def forward(self, pred, target):
        crps = area_mean(fair_crps(pred, target, dim=0), self.weights)
        return _reduce_metric(crps, self.temporal_average)


class EnsembleVariance(nn.Module):
    """Unbiased (ddof=1) area-weighted ensemble variance. pred: (E, ..., C, H, W)."""

    def __init__(self, weights: torch.Tensor, temporal_average: bool = True):
        super().__init__()
        assert weights is not None, "Weights needed!"
        self.temporal_average = temporal_average
        self.register_buffer("weights", weights)

    def forward(self, pred):
        e = pred.shape[0]
        if e < 2:
            raise ValueError("EnsembleVariance requires at least 2 members")
        pred = pred.float()
        mean = pred.mean(dim=0)
        var = area_mean(((pred - mean) ** 2).sum(dim=0) / (e - 1), self.weights)
        return _reduce_metric(var, self.temporal_average)


class SpreadSkillRatio(nn.Module):
    """WeatherBench 2 spread-skill ratio: sqrt(((E + 1) / E) * mean var / mean mse).

    A ratio of averages, not an average of ratios: sum forward()'s parts over all
    samples, then call ratio() once. pred: (E, ..., C, H, W), target: (..., C, H, W).
    """

    def __init__(self, weights: torch.Tensor, temporal_average: bool = True):
        super().__init__()
        self.mse = WeightedMSE(weights=weights, temporal_average=temporal_average)
        self.var = EnsembleVariance(weights=weights, temporal_average=temporal_average)

    def forward(self, pred, target):
        return {"var": self.var(pred), "mse": self.mse(pred.mean(dim=0), target)}

    @staticmethod
    def ratio(var, mse, ensemble_size):
        return torch.sqrt(((ensemble_size + 1) / ensemble_size) * var / mse)
