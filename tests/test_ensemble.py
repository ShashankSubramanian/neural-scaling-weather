import torch
import torch.distributed as dist
import unittest
from utils import comm

from utils.losses import EnergyScoreLoss

from models.swin import SwinTransformer, sample_z
from parameterized import parameterized

from distributed.helpers import (
    init_params_for_shared_weights,
    compute_split_shapes_for_patching,
)
from distributed.mappings import (
    split_forward_allgather_backward,
    allgather_forward_split_backward,
    init_ddp_model_and_reduction_hooks,
)
from test_helpers import DistributedTestBase
from utils.misc_utils import (
    create_dummy_metadata,
    split_dummy_metadata,
)


class TestEnsemble(DistributedTestBase):
    """Tests for the noise-conditioned ensemble model and the ``up`` (ensemble-member)
    parallel axis. Run with ``up > 1`` to exercise the distributed Energy Score test."""

    test_prefix = "test_ensemble"

    def test_sample_z(self):
        """sample_z is deterministic in (seed, dp_rank, up_rank, step), gives the same
        draw on every rank of a tp-sp1-sp2 group, and different draws across up and dp ranks."""
        noise_dim = 32
        batch = 4
        #############################################################
        # same seed/up_rank/step gives the same draw, other up_rank differs
        #############################################################
        z_same = sample_z(batch, noise_dim, 1, 0, 0, self.device)
        z_again = sample_z(batch, noise_dim, 1, 0, 0, self.device)
        z_other = sample_z(batch, noise_dim, 1, 1, 0, self.device)
        z_other_dp = sample_z(batch, noise_dim, 1, 0, 0, self.device, dp_rank=1)
        self.assertTrue(torch.equal(z_same, z_again))
        self.assertFalse(torch.equal(z_same, z_other))
        self.assertFalse(torch.equal(z_same, z_other_dp))

        #############################################################
        # draws agree across tp-sp1-sp2 and differ across up
        #############################################################
        drawn = sample_z(batch, noise_dim, 7, comm.get_rank("up"), 0, self.device)
        if comm.get_size("tp-sp1-sp2") > 1:
            bufs = [
                torch.empty_like(drawn) for _ in range(comm.get_size("tp-sp1-sp2"))
            ]
            dist.all_gather(bufs, drawn, group=comm.get_group("tp-sp1-sp2"))
            for buf in bufs:
                self.assertTrue(torch.equal(buf, drawn))
        if comm.get_size("up") > 1:
            bufs = [torch.empty_like(drawn) for _ in range(comm.get_size("up"))]
            dist.all_gather(bufs, drawn, group=comm.get_group("up"))
            self.assertFalse(all(torch.equal(buf, drawn) for buf in bufs))

    def test_noise_conditioning_init(self):
        """At init, a noise-conditioned model gives the same output as the same model
        without noise conditioning, for any noise input (noise_scale starts at zero).
        Single-GPU check on a small 16x16 model."""
        H, W, chans, noise_dim = 16, 16, 6, 32
        tolerance = 1e-4

        #############################################################
        # noise conditioning is a no-op at init
        #############################################################
        with self._without_comm_groups():
            metadata = create_dummy_metadata(H, W, chans)
            model_kwargs = dict(
                window_size=(2, 2),
                patch_size=4,
                in_chans=chans,
                out_chans=chans,
                embed_dim=8,
                depth=2,
                num_heads=2,
                temporal_context_window_size=1,
                domain_metadata=metadata,
            )
            model = SwinTransformer(
                noise_dim=noise_dim, noise_seed=1, **model_kwargs
            ).to(self.device)
            model_bare = SwinTransformer(noise_dim=0, **model_kwargs).to(self.device)
            model_bare.load_state_dict(
                {k: v for k, v in model.state_dict().items() if "noise_scale" not in k}
            )
            probe = torch.randn(1, 1, chans, H, W, device=self.device)
            with torch.no_grad():
                y0 = model_bare(probe)
                y1 = model(probe, torch.randn(1, noise_dim, device=self.device))
                y2 = model(probe, torch.randn(1, noise_dim, device=self.device))

        self.assertTrue(torch.allclose(y0, y1, rtol=tolerance, atol=tolerance))
        self.assertTrue(torch.allclose(y0, y2, rtol=tolerance, atol=tolerance))

    # tests to run with input parameterization
    # inputs are batch, H, W, patch_size, window_size1, window_size2, channels,
    # embed, num_heads, depth, coord_pos_embed, tolerance
    @parameterized.expand(
        [
            [4, 16, 16, 4, 2, 2, 6, 8, 2, 2, False, 1e-4],
            [4, 16, 16, 4, 2, 2, 6, 8, 2, 2, True, 1e-4],
            [4, 720, 1440, 4, 9, 18, 20, 32, 8, 2, False, 1e-4],
            [4, 720, 1440, 4, 9, 18, 20, 32, 8, 2, True, 1e-4],
        ]
    )
    def test_distributed_energy_score_up(
        self,
        batch,
        H,
        W,
        patch_size,
        w1,
        w2,
        chans,
        embed,
        heads,
        depth,
        coord_pos_embed,
        tolerance,
    ):
        """A noise-conditioned model trained with fair Energy Score, with ensemble members
        split over ``up`` (plus dp/tp/sp1/sp2), matches a single-GPU reference that
        runs the whole ensemble: outputs, input gradients and weight gradients.
        Skipped when up == 1. The 16x16 cases need sp1, sp2 <= 2."""
        noise_dim = 32
        temporal_context_window = 1
        if comm.get_size("up") <= 1:
            self.skipTest("energy score up test requires up > 1")
        ensemble = comm.get_size("up")
        e_local = ensemble // comm.get_size("up")

        # same noise on every rank; each up rank later takes its own members
        z_all = torch.randn(ensemble, batch, noise_dim, device=self.device)
        dist.broadcast(z_all, src=0)

        #############################################################
        # non-distributed op
        #############################################################
        # remove comm groups for the non-distributed version
        with self._without_comm_groups():
            # single gpu domain
            metadata = create_dummy_metadata(H, W, chans)
            model = SwinTransformer(
                noise_dim=noise_dim,
                noise_seed=1,
                window_size=(w1, w2),
                patch_size=patch_size,
                in_chans=chans,
                out_chans=chans,
                embed_dim=embed,
                depth=depth,
                num_heads=heads,
                temporal_context_window_size=temporal_context_window,
                coord_pos_embed=coord_pos_embed,
                domain_metadata=metadata,
            ).to(self.device)
            model.zero_grad(set_to_none=True)

            # create tensor in BTCHW format, one copy per ensemble member
            inp = torch.randn(
                (batch, temporal_context_window, chans, H, W),
                dtype=torch.float32,
                device=self.device,
            )
            target = torch.randn_like(inp)
            inp_ens = inp.repeat_interleave(ensemble, dim=0)
            z_ens = z_all.permute(1, 0, 2).reshape(batch * ensemble, noise_dim)
            inp_ens.requires_grad = True

            # forward pass: output is (batch, ensemble, T, C, H, W)
            out = model(inp_ens, z_ens)
            out = out.reshape(batch, ensemble, *out.shape[1:])
            loss_func = EnergyScoreLoss(
                area_weighting=True, weights=metadata["area_weights"]
            ).to(self.device)
            loss = loss_func(out, target)
            loss.backward()

            non_dist_grads = self._get_flattened_grads(model)

            inp_grad = inp_ens.grad.reshape(batch, ensemble, *inp.shape[1:]).clone()
            out = out.detach()

        #############################################################
        # distributed op
        #############################################################
        # compute split shapes : split the input image based on what the patch size will be
        sp1_shapes = compute_split_shapes_for_patching(
            H, comm.get_size("sp1"), patch_size
        )
        sp2_shapes = compute_split_shapes_for_patching(
            W, comm.get_size("sp2"), patch_size
        )

        # split domain data
        metadata = split_dummy_metadata(metadata, sp1_shapes, sp2_shapes)

        model_distributed = SwinTransformer(
            noise_dim=noise_dim,
            noise_seed=1,
            window_size=(w1, w2),
            patch_size=patch_size,
            in_chans=chans,
            out_chans=chans,
            embed_dim=embed,
            depth=depth,
            num_heads=heads,
            temporal_context_window_size=temporal_context_window,
            coord_pos_embed=coord_pos_embed,
            domain_metadata=metadata,
        ).to(self.device)
        model_distributed.zero_grad(set_to_none=True)

        # do some comm checks to make sure all groups are initialized
        model_distributed = comm.all_model_groups_exist(model_distributed)

        # wrap in DDP
        init_params_for_shared_weights(model_distributed)  # mark shared params
        model_distributed = init_ddp_model_and_reduction_hooks(
            model_distributed,
            device_ids=[self.local_rank],
            output_device=self.device,
            backend=self.backend,
            verbose=True,
        )

        # sync the weights
        self._copy_swin_weights(model, model_distributed.module)

        # forward pass
        with torch.no_grad():
            # dp split
            inp_local = split_forward_allgather_backward(
                inp, dim=0, comm_name="dp", shapes=None
            )
            target_local = split_forward_allgather_backward(
                target, dim=0, comm_name="dp", shapes=None
            )
            # sp1 and sp2 split
            inp_local = split_forward_allgather_backward(
                inp_local, dim=-2, comm_name="sp1", shapes=sp1_shapes
            )
            inp_local = split_forward_allgather_backward(
                inp_local, dim=-1, comm_name="sp2", shapes=sp2_shapes
            )
            target_local = split_forward_allgather_backward(
                target_local, dim=-2, comm_name="sp1", shapes=sp1_shapes
            )
            target_local = split_forward_allgather_backward(
                target_local, dim=-1, comm_name="sp2", shapes=sp2_shapes
            )
            # up split: this rank's ensemble members, then dp split over batch
            start = comm.get_rank("up") * e_local
            z_local = z_all[start : start + e_local].contiguous()
            z_local = split_forward_allgather_backward(
                z_local, dim=1, comm_name="dp", shapes=None
            )
        batch_local = inp_local.shape[0]
        inp_ens_local = inp_local.repeat_interleave(e_local, dim=0)
        z_ens_local = z_local.permute(1, 0, 2).reshape(-1, noise_dim)
        inp_ens_local.requires_grad = True
        out_local = model_distributed(inp_ens_local, z_ens_local)
        out_local = out_local.reshape(batch_local, e_local, *out_local.shape[1:])
        # up gather: every up rank sees the full ensemble for the loss
        out_local = allgather_forward_split_backward(
            out_local, dim=1, comm_name="up", shapes=None
        )

        loss_func = EnergyScoreLoss(
            area_weighting=True, weights=metadata["area_weights"]
        ).to(self.device)
        loss = loss_func(out_local, target_local)
        loss.backward()
        inp_grad_local = inp_ens_local.grad.reshape(
            batch_local, e_local, *inp_ens_local.grad.shape[1:]
        ).clone()

        #############################################################
        # evaluate forward pass
        #############################################################
        with torch.no_grad():
            # compute error over spatial dimensions
            out_gather = allgather_forward_split_backward(
                out_local, dim=0, shapes=None, comm_name="dp"
            )
            # sp1 and sp2 gather
            out_gather = allgather_forward_split_backward(
                out_gather, dim=-2, shapes=sp1_shapes, comm_name="sp1"
            )
            out_gather = allgather_forward_split_backward(
                out_gather, dim=-1, shapes=sp2_shapes, comm_name="sp2"
            )
            err = torch.mean(
                torch.norm(out - out_gather, p=2, dim=(1, 2, 3, 4, 5))
                / torch.norm(out, p=2, dim=(1, 2, 3, 4, 5))
            )
            if self.print_to_screen:
                print(f"final relative error of output in energy score model: {err.item()}")
        self.assertTrue(err.item() <= tolerance)

        #############################################################
        # evaluate backward pass
        #############################################################
        with torch.no_grad():
            # up gather
            inp_grad_gather = allgather_forward_split_backward(
                inp_grad_local, dim=1, shapes=None, comm_name="up"
            )
            inp_grad_gather = allgather_forward_split_backward(
                inp_grad_gather, dim=0, shapes=None, comm_name="dp"
            ) / comm.get_size("dp")
            # sp1 and sp2 gather
            inp_grad_gather = allgather_forward_split_backward(
                inp_grad_gather, dim=-2, shapes=sp1_shapes, comm_name="sp1"
            )
            inp_grad_gather = allgather_forward_split_backward(
                inp_grad_gather, dim=-1, shapes=sp2_shapes, comm_name="sp2"
            )
            err = torch.mean(
                torch.norm(inp_grad - inp_grad_gather, p=2, dim=(1, 2, 3, 4, 5))
                / torch.norm(inp_grad, p=2, dim=(1, 2, 3, 4, 5))
            )
            if self.print_to_screen:
                print(
                    f"final relative error of input gradients in energy score model: {err.item()}"
                )

        self.assertTrue(err.item() <= tolerance)

        #############################################################
        # evaluate wgrads
        #############################################################
        dist_grads_full = self._get_reconstructed_grads(model_distributed.module)
        # Compare with the non-distributed gradients
        grad_diff = non_dist_grads - dist_grads_full
        err = grad_diff.norm().item() / non_dist_grads.norm().item()
        if self.print_to_screen:
            print(f"final relative error of weight gradients in energy score model: {err}")

        self.assertTrue(err <= tolerance)


if __name__ == "__main__":
    unittest.main()
