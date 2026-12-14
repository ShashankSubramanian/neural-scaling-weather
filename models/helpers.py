import logging
import torch
import torch.nn as nn

# networks
from models.swin import SwinTransformer
from collections import OrderedDict


def _strip_ddp_prefix(state_dict):
    """Remove the DistributedDataParallel prefix from a model state dict."""
    if all(key.startswith("module.") for key in state_dict):
        return OrderedDict(
            (key.removeprefix("module."), value)
            for key, value in state_dict.items()
        )
    return OrderedDict(state_dict)


_LEGACY_KEY_REPLACEMENTS = (
    (".norm1.norm.weight", ".norm1.weight"),
    (".attn.q_norm.norm.weight", ".attn.q_norm.weight"),
    (".attn.k_norm.norm.weight", ".attn.k_norm.weight"),
    (".norm2.norm.weight", ".rms_norm_mlp.layer_norm_weight"),
    (".mlp.fc1.weight", ".rms_norm_mlp.fc1_weight"),
    (".mlp.fc1.bias", ".rms_norm_mlp.fc1_bias"),
    (".mlp.fc2.weight", ".rms_norm_mlp.fc2_weight"),
    (".mlp.fc2.bias", ".rms_norm_mlp.fc2_bias"),
)


def _is_legacy_hybrid_te(state_dict, model):
    has_legacy = any(".mlp.fc1.weight" in k or ".norm1.norm.weight" in k for k in state_dict)
    has_te = any(".rms_norm_mlp." in k for k in model.state_dict())
    return has_legacy and has_te


def _convert_legacy_state(state_dict, model):
    """Convert legacy hybrid TE keys to current TE Swin keys."""
    converted = OrderedDict()
    for key, value in state_dict.items():
        # TE metadata is version-specific and contains no learned parameters.
        if key.endswith("._extra_state"):
            continue
        for old, new in _LEGACY_KEY_REPLACEMENTS:
            if old in key:
                key = key.replace(old, new)
                break
        converted[key] = value
    # Initialize version-specific TE metadata from the current modules.
    for key, value in model.state_dict().items():
        if key.endswith("._extra_state"):
            converted[key] = value
    return converted


def load_legacy_model(model, state_dict):
    """Load a hybrid Transformer Engine Swin checkpoint into the current model."""
    converted_state = _convert_legacy_state(_strip_ddp_prefix(state_dict), model)
    model.load_state_dict(converted_state, strict=True)
    return model


def load_model_state(model, state_dict):
    """Load a model state dict, accepting an optional DDP prefix or legacy hybrid TE keys.

    noise_scale weights may be absent. They stay at their initial value.
    """
    state_dict = _strip_ddp_prefix(state_dict)
    if _is_legacy_hybrid_te(state_dict, model):
        state_dict = _convert_legacy_state(state_dict, model)
    incompat = model.load_state_dict(state_dict, strict=False)
    missing = [k for k in incompat.missing_keys if "noise_scale" not in k]
    if missing or incompat.unexpected_keys:
        raise RuntimeError(
            f"checkpoint mismatch missing={missing} unexpected={list(incompat.unexpected_keys)}"
        )
    no_noise = [k for k in incompat.missing_keys if "noise_scale" in k]
    if no_noise:
        # expected when branching from a deterministic checkpoint; at inference, members would be identical
        logging.warning(f"checkpoint has no noise_scale weights ({len(no_noise)} tensors); they keep their init (zero)")
    return model


def load_optimizer_state(optimizer, opt_state, model, model_state):
    """Load optimizer state, remapping by parameter name when the checkpoint has
    fewer parameters than the model (e.g. branching a deterministic checkpoint into
    a noise-conditioned model) or legacy hybrid TE parameter ordering.
    """
    assert (
        len(optimizer.param_groups) == 1 and len(opt_state["param_groups"]) == 1
    ), "optimizer state remap assumes a single param group"
    n_saved = len(opt_state["param_groups"][0]["params"])
    model_state = _strip_ddp_prefix(model_state)
    legacy = _is_legacy_hybrid_te(model_state, model)
    if not legacy and n_saved == len(optimizer.param_groups[0]["params"]):
        optimizer.load_state_dict(opt_state)
        return
    if legacy:
        model_state = _convert_legacy_state(model_state, model)

    # optimizer state is indexed by position in model.parameters(), which follows
    # state_dict order, so the checkpoint's parameter names give the old positions
    names = [n for n, _ in model.named_parameters()]
    known = set(names)
    saved_names = [k for k in model_state if k in known]
    assert len(saved_names) == n_saved, "checkpoint parameters do not match its optimizer state"
    new_pos = {n: i for i, n in enumerate(names)}
    state = optimizer.state_dict()
    state["state"] = {
        new_pos[name]: opt_state["state"][i]
        for i, name in enumerate(saved_names)
        if i in opt_state["state"]
    }
    state["param_groups"][0].update(
        {k: v for k, v in opt_state["param_groups"][0].items() if k != "params"}
    )
    optimizer.load_state_dict(state)


class TimeStepper(nn.Module):
    """Wrapper for time stepping during training"""

    def __init__(self, cfg, model_handle):
        super(TimeStepper, self).__init__()
        self.model = model_handle
        self.num_rollout_steps = cfg.train.num_rollout_steps
        self.num_invariants = len(cfg.data.invariants)

    def forward(self, inp):
        result = []
        inpt = inp
        c_in = inp.shape[2]

        # stepper
        for step in range(self.num_rollout_steps):
            pred = self.model(inpt)
            c_out = pred.shape[2] # can be different if there are invariants
            result.append(pred)
            if step == self.num_rollout_steps:
                break
            # add back invariants at every step
            n_invariants = (c_in - c_out)
            assert (n_invariants == self.num_invariants), "number of invariants does not match"
            invars = inp[:, :, -n_invariants:, :, :]
            inpt = torch.cat([pred, invars], dim=2)

        result = torch.cat(result, dim=1)
        return result


def get_model(cfg, domain_metadata=None):
    name = cfg.model.arch
    if name == "swin":
        model = SwinTransformer.instantiate_from_cfg(cfg, domain_metadata=domain_metadata)
    else:
        raise NotImplementedError(f"model type {name} not implemented")

    # wrap the model into a time stepper to deal with
    # multistep finetuning etc
    model = TimeStepper(cfg, model)
    return model


def load_model(model, checkpoint_file, local_rank):
    map_location = "cuda:{}".format(local_rank) if torch.cuda.is_available() else "cpu"
    checkpoint = torch.load(
        checkpoint_file,
        map_location=map_location,
        weights_only=False,
    )
    return load_model_state(model, checkpoint["model_state"])
