import os
import torch
import unittest
from utils import comm

from utils.losses import WeightedLoss, AMSELoss

from models.swin import SwinTransformer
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

# from ic_logger import setup_ic_logger


class TestDistributed(DistributedTestBase):
    """End-to-end correctness of the deterministic distributed SwinTransformer
    (dp/tp/sp1/sp2) against a single-GPU reference. Run with ``up = 1``."""

    test_prefix = "test_distributed"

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
    def test_distributed_model(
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
        """A distributed SwinTransformer trained with an area-weighted loss matches a
        single-GPU reference: outputs, input gradients and weight gradients.
        Skipped when up > 1. The 16x16 cases need sp1, sp2 <= 2."""
        if comm.get_size("up") > 1:
            self.skipTest("deterministic test does not split members")
        #############################################################
        # non-distributed op
        #############################################################
        # remove comm groups for the non-distributed version
        temporal_context_window = 2
        with self._without_comm_groups():
            # single gpu domain
            metadata = create_dummy_metadata(H, W, chans)
            model = SwinTransformer(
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

            # create tensor in BTCHW format
            inp = torch.randn(
                (batch, temporal_context_window, chans, H, W),
                dtype=torch.float32,
                device=self.device,
            )
            inp.requires_grad = True

            # forward pass
            out = model(inp)
            target = torch.randn_like(out)
            loss_func = WeightedLoss(
                area_weighting=True, weights=metadata["area_weights"]
            ).to(self.device)
            # loss_func = AMSELoss(
            #     latitudes=torch.linspace(-90, 90, H),
            #     longitudes=torch.linspace(-180, 180, W),
            #     sp_shapes=metadata["sp_shapes"],
            # ).to(self.device)
            loss = loss_func(out, target)
            loss.backward()

            non_dist_grads = self._get_flattened_grads(model)

            inp_grad = inp.grad.clone()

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
        inp_local.requires_grad = True
        out_local = model_distributed(inp_local)

        loss_func = WeightedLoss(
            area_weighting=True, weights=metadata["area_weights"]
        ).to(self.device)
        # loss_func = AMSELoss(
            # latitudes=torch.linspace(-90, 90, H),
            # longitudes=torch.linspace(-180, 180, W),
            # sp_shapes=metadata["sp_shapes"],
        # ).to(self.device)
        loss = loss_func(out_local, target_local)
        loss.backward()
        inp_grad_local = inp_local.grad.clone()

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
                torch.norm(out - out_gather, p=2, dim=(1, 2, 3, 4))
                / torch.norm(out, p=2, dim=(1, 2, 3, 4))
            )
            if self.print_to_screen:
                print(f"final relative error of output in model: {err.item()}")
        self.assertTrue(err.item() <= tolerance)

        #############################################################
        # evaluate backward pass
        #############################################################
        with torch.no_grad():
            inp_grad_gather = allgather_forward_split_backward(
                inp_grad_local, dim=0, shapes=None, comm_name="dp"
            ) / comm.get_size("dp")
            # sp1 and sp2 gather
            inp_grad_gather = allgather_forward_split_backward(
                inp_grad_gather, dim=-2, shapes=sp1_shapes, comm_name="sp1"
            )
            inp_grad_gather = allgather_forward_split_backward(
                inp_grad_gather, dim=-1, shapes=sp2_shapes, comm_name="sp2"
            )
            err = torch.mean(
                torch.norm(inp_grad - inp_grad_gather, p=2, dim=(1, 2, 3, 4))
                / torch.norm(inp_grad, p=2, dim=(1, 2, 3, 4))
            )
            if self.print_to_screen:
                print(f"final relative error of input gradients in model: {err.item()}")

        self.assertTrue(err.item() <= tolerance)

        #############################################################
        # evaluate wgrads
        #############################################################
        dist_grads_full = self._get_reconstructed_grads(model_distributed.module)
        # Compare with the non-distributed gradients
        grad_diff = non_dist_grads - dist_grads_full
        err = grad_diff.norm().item() / non_dist_grads.norm().item()
        if self.print_to_screen:
            print(f"final relative error of weight gradients: {err}")

        self.assertTrue(err <= tolerance)


if __name__ == "__main__":
    unittest.main()
