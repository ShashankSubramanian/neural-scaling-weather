from contextlib import contextmanager
from typing import Optional
import os
import unittest
import torch
import torch.distributed as dist
from utils import comm

# from ic_logger import setup_ic_logger


def setup_test_class(cls, ic_logger: bool=False, prefix: Optional[str]=None):
    backend = os.getenv("BACKEND", "nccl")
    use_cuda = backend == "nccl" and torch.cuda.is_available()

    comm.init_process_group(backend)

    # if ic_logger:
    #     setup_ic_logger(prefix)

    cls.backend = backend
    cls.world_size = comm.get_world_size()
    cls.world_rank = comm.get_world_rank()
    cls.local_rank = comm.get_local_rank()

    # get model parallel sizes
    tp = int(os.getenv("TP", 1))
    sp1 = int(os.getenv("SP1", 1))
    sp2 = int(os.getenv("SP2", 1))
    up = int(os.getenv("UP", 1))
    pp = 1
    order = "sp1-sp2-tp-up-dp-pp"
    model_parallel_size = tp * sp1 * sp2 * pp * up
    dp = cls.world_size // model_parallel_size
    assert dp >= 1, "ERROR: data parallel wireup failed since dp = {}".format(dp)

    cls.print_to_screen = cls.world_rank == 0
    if cls.print_to_screen:
        print(
            "Distributed unit tests with DP = {}, TP = {}, SP = {}, {}, PP = {}, UP = {}".format(
                dp, tp, sp1, sp2, pp, up
            )
        )
        print(f"{backend=}")

    if use_cuda:
        if cls.print_to_screen:
            print("Running test on GPU")
        cls.device = torch.device(f"cuda:{cls.local_rank}")
        torch.cuda.set_device(cls.local_rank)
        torch.cuda.manual_seed(333)
    else:
        if cls.print_to_screen:
            print("Running test on CPU")
        cls.device = torch.device("cpu")
    torch.manual_seed(333)

    # init model parallel grps with dp grps
    comm.init_model_parallel_info(
        tp=tp, sp1=sp1, sp2=sp2, dp=dp, pp=pp, up=up, order=order
    )


class DistributedTestBase(unittest.TestCase):
    """Shared setup and helpers for tests that compare a distributed SwinTransformer
    against a single-GPU reference built on every rank.

    Subclasses set ``test_prefix``. Every test starts from the same RNG state on every
    rank, so ranks build identical reference inputs and weights regardless of test order.
    """

    test_prefix = "distributed"
    seed = 333

    @classmethod
    def setUpClass(cls):
        setup_test_class(cls, True, cls.test_prefix)

    @classmethod
    def tearDownClass(cls):
        dist.destroy_process_group(None)

    def setUp(self):
        # reseed per test: distributed model init can draw different amounts of
        # randomness on different ranks (e.g. uneven spatial shards)
        torch.manual_seed(self.seed)
        if self.device.type == "cuda":
            torch.cuda.manual_seed(self.seed)

    @contextmanager
    def _without_comm_groups(self):
        """Temporarily remove all comm groups so models built inside are single-GPU.
        Groups are restored even if the body raises."""
        old_groups = {}
        for group_name in list(comm._COMM_GROUPS.keys()):
            old_groups[group_name] = comm._COMM_GROUPS.pop(group_name, None)
        try:
            yield
        finally:
            for group_name, group in old_groups.items():
                if group is not None:
                    comm._COMM_GROUPS[group_name] = group

    def _get_flattened_grads(self, model):
        """Get flattened gradients from a model"""
        grads = []
        for name, p in model.named_parameters():
            if p.grad is not None:
                grads.append(p.grad.view(-1))
        return torch.cat(grads) if grads else torch.tensor([], device=self.device)

    def _get_reconstructed_grads(self, model):
        """Get reconstructed gradients from a distributed model, handling shared parameters"""
        all_grads = []

        for name, param in model.named_parameters():
            if param.grad is not None:
                # check which param is sharded
                is_sharded = len(param.comm_metadata["sharded"]) > 0

                if not is_sharded:
                    # just append since the grad is shared as well
                    all_grads.append(param.grad.view(-1))
                else:
                    # sharded params, so gather them
                    current_grad = param.grad
                    sharded_info = param.comm_metadata["sharded"]

                    # Process each sharding dimension
                    for i, sharded_comm in enumerate(sharded_info):
                        if sharded_comm is not None:
                            sharded_comm_size = comm.get_size(sharded_comm)
                            gathered_grads = [
                                torch.zeros_like(current_grad)
                                for _ in range(sharded_comm_size)
                            ]
                            dist.all_gather(
                                gathered_grads,
                                current_grad,
                                group=comm.get_group(sharded_comm),
                            )
                            gather_dim = i
                            current_grad = torch.cat(gathered_grads, dim=gather_dim)

                    # after all communication groups are done, flatten the final result
                    all_grads.append(current_grad.view(-1))

        return (
            torch.cat(all_grads) if all_grads else torch.tensor([], device=self.device)
        )

    def _copy_param_weights(self, param_src, param_dst):
        """Copy weights from source parameter to destination parameter using comm_metadata"""
        if (
            not hasattr(param_dst, "comm_metadata")
            or len(param_dst.comm_metadata["sharded"]) == 0
        ):
            # not sharded, copy directly
            param_dst.copy_(param_src)
            return

        with torch.no_grad():
            sharded_info = param_dst.comm_metadata["sharded"]
            current_tensor = param_src.clone()

            for i, sharded_comm in enumerate(sharded_info):
                if sharded_comm is not None:
                    comm_size = comm.get_size(sharded_comm)
                    rank = comm.get_rank(sharded_comm)
                    if sharded_comm in ["sp1", "sp2"]:
                        # use context_patch_shapes since shapes may not be uniform
                        start = sum(self.local_patch_shapes[sharded_comm][:rank])
                        local_size = self.local_patch_shapes[sharded_comm][rank]
                        end = start + local_size
                    else:
                        # local sizes are uniform
                        dim_size = current_tensor.shape[i]
                        local_size = dim_size // comm_size
                        start = rank * local_size
                        end = start + local_size

                    # create slice indices
                    slice_indices = [slice(None)] * len(current_tensor.shape)
                    slice_indices[i] = slice(start, end)

                    # extract the local slice
                    current_tensor = current_tensor[slice_indices]

            # copy the final sharded tensor
            param_dst.copy_(current_tensor)

    def _copy_model_weights(self, model_src, model_dst):
        """Copy all weights from source model to destination model using comm_metadata"""
        with torch.no_grad():
            # Get all parameters from both models
            src_params = dict(model_src.named_parameters())
            dst_params = dict(model_dst.named_parameters())

            # Copy each parameter
            for name, dst_param in dst_params.items():
                if name in src_params:
                    src_param = src_params[name]
                    self._copy_param_weights(src_param, dst_param)
                else:
                    print(f"Warning: Parameter {name} not found in source model")

    def _copy_swin_weights(self, model, model_distributed):
        """Copy all weights from a SwinTransformer model to its distributed version"""
        # get local patch shapes in sp1 and sp2 (for pos_embed)
        self.local_patch_shapes = {
            "sp1": model_distributed.patch_embed.sp1_patch_shapes,
            "sp2": model_distributed.patch_embed.sp2_patch_shapes,
        }
        self._copy_model_weights(model, model_distributed)
