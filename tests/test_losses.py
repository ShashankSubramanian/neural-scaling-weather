import os
import numpy as np
import torch
import torch.distributed as dist
import unittest
from utils import comm
from utils.losses import (
    AMSELoss,
    CRPSLoss,
    EnergyScoreLoss,
    CRPS,
    EnsembleVariance,
    SpreadSkillRatio,
    WeightedMSE,
    area_mean,
)
from parameterized import parameterized
from test_helpers import (
    setup_test_class,
)
from utils.misc_utils import (
    create_dummy_metadata,
    split_dummy_metadata,
)

from distributed.helpers import (
    compute_split_shapes,
)
from distributed.mappings import (
    split_forward_allgather_backward,
    allgather_forward_split_backward,
)


class TestLosses(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        setup_test_class(cls, True, "test_losses")

    @classmethod
    def tearDownClass(cls):
        dist.destroy_process_group(None)


    @parameterized.expand(
        [
            [4, 2, 32, 720, 1440, "amse", 1e-4],
        ]
    )
    def test_amse_loss(
        self,
        B,
        T,
        C,
        H,
        W,
        loss_type,
        tolerance,
    ):

        #############################################################
        # non-distributed op
        #############################################################
        old_groups = {}
        comm_groups = list(comm._COMM_GROUPS.keys())
        for old_group in comm_groups:
            old_groups[old_group] = comm._COMM_GROUPS.pop(old_group, None)

        # create a random tensor
        pred = torch.randn(B, T, C, H, W, dtype=torch.float32, device=self.device)
        target = torch.randn(B, T, C, H, W, dtype=torch.float32, device=self.device)
        pred.requires_grad = True

        lats = torch.linspace(-90, 90, H)
        lons = torch.linspace(-180, 180, W)

        # create an AMSE loss
        metadata = create_dummy_metadata(H, W, C)
        metric = AMSELoss(
            latitudes=lats,
            longitudes=lons,
            sp_shapes=metadata["sp_shapes"],
            loss_type=loss_type,
        ).to(self.device)
        
        # forward pass
        loss = metric(pred, target)

        # backward pass
        loss.backward()
        pred_grad = pred.grad.clone()

        #############################################################
        # distributed op
        #############################################################
        # restore groups for distributed version
        for gr_name in old_groups:
            comm._COMM_GROUPS[gr_name] = old_groups[gr_name]

        sp1_shapes = compute_split_shapes(H, comm.get_size("sp1"))
        sp2_shapes = compute_split_shapes(W, comm.get_size("sp2"))
        with torch.no_grad():
            pred_local = split_forward_allgather_backward(
                pred, dim=0, comm_name="dp", shapes=None
            )
            pred_local = split_forward_allgather_backward(
                pred_local, dim=-2, comm_name="sp1", shapes=sp1_shapes
            )
            pred_local = split_forward_allgather_backward(
                pred_local, dim=-1, comm_name="sp2", shapes=sp2_shapes
            )
            target_local = split_forward_allgather_backward(
                target, dim=0, comm_name="dp", shapes=None
            )
            target_local = split_forward_allgather_backward(
                target_local, dim=-2, comm_name="sp1", shapes=sp1_shapes
            )
            target_local = split_forward_allgather_backward(
                target_local, dim=-1, comm_name="sp2", shapes=sp2_shapes
            )
        pred_local.requires_grad = True

        metadata = split_dummy_metadata(metadata, sp1_shapes, sp2_shapes)
        metric = AMSELoss(
            latitudes=lats, # global vals so don't split
            longitudes=lons,
            sp_shapes=metadata["sp_shapes"],
            loss_type=loss_type,
        ).to(self.device)
        loss_distributed = metric(pred_local, target_local)

        # backward pass
        loss_distributed.backward()
        pred_grad_local = pred_local.grad.clone()


        #############################################################
        # evaluate forward pass
        #############################################################
        dist.all_reduce(
            loss_distributed,
            op=torch.distributed.ReduceOp.AVG,
            group=comm.get_group("dp"),
        )
        err = (loss - loss_distributed).norm().item()
        if self.print_to_screen:
            print(f"final relative error of loss: {err}")

        self.assertTrue(err <= tolerance)

        #############################################################
        # evaluate backward pass
        #############################################################
        with torch.no_grad():
            pred_grad_gather = allgather_forward_split_backward(
                pred_grad_local, dim=0, shapes=None, comm_name="dp"
            ) / comm.get_size("dp")
            # sp1 and sp2 gather
            pred_grad_gather = allgather_forward_split_backward(
                pred_grad_gather, dim=-2, shapes=sp1_shapes, comm_name="sp1"
            ) 
            pred_grad_gather = allgather_forward_split_backward(
                pred_grad_gather, dim=-1, shapes=sp2_shapes, comm_name="sp2"
            ) 
            err = torch.mean(
                torch.norm(pred_grad - pred_grad_gather, p=2, dim=(1, 2, 3, 4))
                / torch.norm(pred_grad, p=2, dim=(1, 2, 3, 4))
            )
            if self.print_to_screen:
                print(f"final relative error of pred gradients in model: {err.item()}")

        self.assertTrue(err.item() <= tolerance)


    def test_crps_identities(self):
        b, c, h, w = 2, 3, 8, 8
        y = torch.randn(b, 1, c, h, w, device=self.device)
        loss = CRPSLoss().to(self.device)
        same = y.unsqueeze(1).expand(b, 2, 1, c, h, w).contiguous()
        self.assertEqual(loss(same, y).item(), 0.0)

        x = torch.randn(b, 1, c, h, w, device=self.device)
        tied = x.unsqueeze(1).expand(b, 2, 1, c, h, w).contiguous()
        mae = (x - y).abs().mean()
        self.assertTrue(torch.allclose(loss(tied, y), mae))

        a = torch.randn(b, 1, c, h, w, device=self.device)
        bmem = torch.randn(b, 1, c, h, w, device=self.device)
        pred = torch.stack([a, bmem], dim=1)
        manual = (0.5 * (a - y).abs() + 0.5 * (bmem - y).abs() - 0.5 * (a - bmem).abs()).mean()
        self.assertTrue(torch.allclose(loss(pred, y), manual))

    def test_ensemble_scores_match_weatherbench(self):
        members, chans, height, width = 4, 2, 5, 6
        pred = torch.randn(members, chans, height, width, device=self.device)
        target = torch.randn(chans, height, width, device=self.device)
        weights = torch.ones(height, 1, device=self.device)
        crps = CRPS(weights).to(self.device)(pred, target)
        mse = WeightedMSE(weights).to(self.device)(pred.mean(dim=0), target)
        var = EnsembleVariance(weights).to(self.device)(pred)
        parts = SpreadSkillRatio(weights).to(self.device)(pred, target)

        skill = (pred - target).abs().mean(dim=0)
        order = torch.sort(pred, dim=0).values
        coeff = (
            2 * torch.arange(1, members + 1, device=self.device) - members - 1
        ).view(members, 1, 1, 1)
        lam2 = (coeff * order).sum(dim=0) / (members * (members - 1))
        self.assertTrue(torch.allclose(crps, area_mean(skill - lam2, weights)))
        mean = pred.mean(dim=0)
        self.assertTrue(torch.allclose(mse, area_mean((mean - target) ** 2, weights)))
        self.assertTrue(
            torch.allclose(
                var, area_mean(((pred - mean) ** 2).sum(dim=0) / (members - 1), weights)
            )
        )
        self.assertTrue(torch.allclose(parts["var"], var))
        self.assertTrue(torch.allclose(parts["mse"], mse))

        # ratio of averages over samples (WeatherBench 2), not an average of per-sample ratios
        ssr_metric = SpreadSkillRatio(weights).to(self.device)
        pred2 = 3 * torch.randn(members, chans, height, width, device=self.device)
        parts2 = ssr_metric(pred2, target)
        ssr = SpreadSkillRatio.ratio(
            (parts["var"] + parts2["var"]) / 2,
            (parts["mse"] + parts2["mse"]) / 2,
            members,
        )
        per_sample = (
            SpreadSkillRatio.ratio(parts["var"], parts["mse"], members)
            + SpreadSkillRatio.ratio(parts2["var"], parts2["mse"], members)
        ) / 2
        self.assertFalse(torch.allclose(ssr, per_sample))

        tied = target.unsqueeze(0).expand(members, -1, -1, -1).contiguous()
        crps_tied = CRPS(weights).to(self.device)(tied, target)
        var_tied = EnsembleVariance(weights).to(self.device)(tied)
        self.assertTrue(torch.allclose(crps_tied, torch.zeros_like(crps_tied)))
        self.assertTrue(torch.allclose(var_tied, torch.zeros_like(var_tied)))

    @parameterized.expand(
        [
            [2, 2, 4, 16, 32, 1e-4],
        ]
    )
    def test_crps_distributed(self, batch, ensemble, chans, H, W, tolerance):
        metadata = create_dummy_metadata(H, W, chans)
        y = torch.randn(batch, 1, chans, H, W, device=self.device)
        pred = torch.randn(batch, ensemble, 1, chans, H, W, device=self.device)
        pred.requires_grad = True
        loss_fn = CRPSLoss(area_weighting=True, weights=metadata["area_weights"]).to(self.device)

        old_groups = {}
        for name in list(comm._COMM_GROUPS.keys()):
            old_groups[name] = comm._COMM_GROUPS.pop(name, None)
        loss = loss_fn(pred, y)
        loss.backward()
        pred_grad = pred.grad.clone()
        for name, group in old_groups.items():
            if group is not None:
                comm._COMM_GROUPS[name] = group

        sp1_shapes = compute_split_shapes(H, comm.get_size("sp1"))
        sp2_shapes = compute_split_shapes(W, comm.get_size("sp2"))
        with torch.no_grad():
            pred_local = split_forward_allgather_backward(pred, dim=0, comm_name="dp", shapes=None)
            pred_local = split_forward_allgather_backward(pred_local, dim=-2, comm_name="sp1", shapes=sp1_shapes)
            pred_local = split_forward_allgather_backward(pred_local, dim=-1, comm_name="sp2", shapes=sp2_shapes)
            y_local = split_forward_allgather_backward(y, dim=0, comm_name="dp", shapes=None)
            y_local = split_forward_allgather_backward(y_local, dim=-2, comm_name="sp1", shapes=sp1_shapes)
            y_local = split_forward_allgather_backward(y_local, dim=-1, comm_name="sp2", shapes=sp2_shapes)
        pred_local.requires_grad = True
        metadata = split_dummy_metadata(metadata, sp1_shapes, sp2_shapes)
        loss_local = CRPSLoss(area_weighting=True, weights=metadata["area_weights"]).to(self.device)(pred_local, y_local)
        loss_local.backward()

        dist.all_reduce(loss_local, op=torch.distributed.ReduceOp.AVG, group=comm.get_group("dp"))
        self.assertTrue((loss - loss_local).abs().item() <= tolerance)

        with torch.no_grad():
            grad = allgather_forward_split_backward(pred_local.grad, dim=0, shapes=None, comm_name="dp")
            grad = grad / comm.get_size("dp")
            grad = allgather_forward_split_backward(grad, dim=-2, shapes=sp1_shapes, comm_name="sp1")
            grad = allgather_forward_split_backward(grad, dim=-1, shapes=sp2_shapes, comm_name="sp2")
            err = torch.norm(pred_grad - grad) / torch.norm(pred_grad)
        self.assertTrue(err.item() <= tolerance)

    def test_energy_score_identities(self):
        b, c, h, w = 2, 3, 8, 8
        y = torch.randn(b, 1, c, h, w, device=self.device)
        loss = EnergyScoreLoss().to(self.device)

        # Exact 0 when all members equal target, and finite zero gradient
        same = y.unsqueeze(1).expand(b, 2, 1, c, h, w).clone().detach().requires_grad_(True)
        out_same = loss(same, y)
        self.assertEqual(out_same.item(), 0.0)
        out_same.backward()
        self.assertTrue(torch.isfinite(same.grad).all())
        self.assertTrue(torch.allclose(same.grad, torch.zeros_like(same.grad)))

        # Tied ensemble collapses to per-channel spatial RMSE
        x = torch.randn(b, 1, c, h, w, device=self.device)
        tied = x.unsqueeze(1).expand(b, 3, 1, c, h, w).clone().detach().requires_grad_(True)
        out_tied = loss(tied, y)
        rmse = ((x - y) ** 2).mean(dim=(-1, -2)).sqrt().mean()
        self.assertTrue(torch.allclose(out_tied, rmse))
        out_tied.backward()
        self.assertTrue(torch.isfinite(tied.grad).all())

        # E = 2 manual formula
        a = torch.randn(b, 1, c, h, w, device=self.device)
        bmem = torch.randn(b, 1, c, h, w, device=self.device)
        pred2 = torch.stack([a, bmem], dim=1)
        rms = lambda d: (d ** 2).mean(dim=(-1, -2)).sqrt()
        manual2 = (0.5 * rms(a - y) + 0.5 * rms(bmem - y) - 0.5 * rms(a - bmem)).mean()
        self.assertTrue(torch.allclose(loss(pred2, y), manual2))

        # E = 3 manual formula
        cmem = torch.randn(b, 1, c, h, w, device=self.device)
        pred3 = torch.stack([a, bmem, cmem], dim=1)
        manual3 = (
            (rms(a - y) + rms(bmem - y) + rms(cmem - y)) / 3.0
            - (rms(a - bmem) + rms(a - cmem) + rms(bmem - cmem)) / 6.0
        ).mean()
        self.assertTrue(torch.allclose(loss(pred3, y), manual3))

        # 1D reduction (H = W = 1) matches fair CRPS identically
        y1 = torch.randn(b, 1, c, 1, 1, device=self.device)
        pred1 = torch.randn(b, 4, 1, c, 1, 1, device=self.device)
        self.assertTrue(torch.allclose(loss(pred1, y1), CRPSLoss().to(self.device)(pred1, y1)))

        # float32 pole latitudes (cos(90 deg) can underflow negative in fp32) stay finite
        from utils.misc_utils import build_spherical_area_weights
        lats_fp32 = np.linspace(90.0, -89.75, h, dtype=np.float32)
        pole_w = build_spherical_area_weights(lats_fp32)[:, None].to(self.device)
        loss_pole = EnergyScoreLoss(area_weighting=True, weights=pole_w).to(self.device)
        p_pole = torch.randn(b, 2, 1, c, h, w, device=self.device, requires_grad=True)
        out_pole = loss_pole(p_pole, y)
        out_pole.backward()
        self.assertTrue(torch.isfinite(out_pole))
        self.assertTrue(torch.isfinite(p_pole.grad).all())

    @parameterized.expand(
        [
            [2, 2, 4, 16, 32, 1e-4],
            [2, 4, 4, 16, 32, 1e-4],
        ]
    )
    def test_energy_score_distributed(self, batch, ensemble, chans, H, W, tolerance):
        metadata = create_dummy_metadata(H, W, chans)
        y = torch.randn(batch, 1, chans, H, W, device=self.device)
        pred = torch.randn(batch, ensemble, 1, chans, H, W, device=self.device)
        pred.requires_grad = True
        loss_fn = EnergyScoreLoss(area_weighting=True, weights=metadata["area_weights"]).to(self.device)

        old_groups = {}
        for name in list(comm._COMM_GROUPS.keys()):
            old_groups[name] = comm._COMM_GROUPS.pop(name, None)
        loss = loss_fn(pred, y)
        loss.backward()
        pred_grad = pred.grad.clone()
        for name, group in old_groups.items():
            if group is not None:
                comm._COMM_GROUPS[name] = group

        sp1_shapes = compute_split_shapes(H, comm.get_size("sp1"))
        sp2_shapes = compute_split_shapes(W, comm.get_size("sp2"))
        with torch.no_grad():
            pred_local = split_forward_allgather_backward(pred, dim=0, comm_name="dp", shapes=None)
            pred_local = split_forward_allgather_backward(pred_local, dim=-2, comm_name="sp1", shapes=sp1_shapes)
            pred_local = split_forward_allgather_backward(pred_local, dim=-1, comm_name="sp2", shapes=sp2_shapes)
            y_local = split_forward_allgather_backward(y, dim=0, comm_name="dp", shapes=None)
            y_local = split_forward_allgather_backward(y_local, dim=-2, comm_name="sp1", shapes=sp1_shapes)
            y_local = split_forward_allgather_backward(y_local, dim=-1, comm_name="sp2", shapes=sp2_shapes)
        pred_local.requires_grad = True
        metadata = split_dummy_metadata(metadata, sp1_shapes, sp2_shapes)
        loss_local = EnergyScoreLoss(
            area_weighting=True, weights=metadata["area_weights"]
        ).to(self.device)(pred_local, y_local)
        loss_local.backward()

        dist.all_reduce(loss_local, op=torch.distributed.ReduceOp.AVG, group=comm.get_group("dp"))
        self.assertTrue((loss - loss_local).abs().item() <= tolerance)

        with torch.no_grad():
            grad = allgather_forward_split_backward(pred_local.grad, dim=0, shapes=None, comm_name="dp")
            grad = grad / comm.get_size("dp")
            grad = allgather_forward_split_backward(grad, dim=-2, shapes=sp1_shapes, comm_name="sp1")
            grad = allgather_forward_split_backward(grad, dim=-1, shapes=sp2_shapes, comm_name="sp2")
            err = torch.norm(pred_grad - grad) / torch.norm(pred_grad)
        self.assertTrue(err.item() <= tolerance)


if __name__ == "__main__":
    unittest.main()
