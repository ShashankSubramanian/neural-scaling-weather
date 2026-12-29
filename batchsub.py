import os, sys, subprocess
import pprint
import math

def get_window_size(
    new_p, sp1, sp2, img_size=[720, 1440], base_p=4, base_window_size=[9, 18]
):
    """
    Get an appropriate window size for a patch size and check if its possible 
    inputs:
        new_p: int, the new patch size
        sp1: int, the spatial parallelism in dimension 1
        sp2: int, the spatial parallelism in dimension 2
        img_size: list of ints, the image size
        base_p: int, the base patch size
        base_window_size: list of ints, the base window size
    returns:
        wh: int, the window height
        ww: int, the window width
    """
    H, W = img_size
    base_wh, _ = base_window_size
    # scaled window height in patches
    scaled_wh = max(1, math.ceil(base_wh * base_p / new_p))
    # grid size for new patch size
    H_grid, W_grid = H // new_p, W // new_p
    # find all possible window heights that divide H_grid
    possible_wh = [h for h in range(1, H_grid + 1) if H_grid % h == 0]
    # keep only those whose double divides W_grid
    valid_wh = [h for h in possible_wh if (2 * h) <= W_grid and W_grid % (2 * h) == 0]
    # choose the largest height <= scaled_wh
    wh = max([h for h in valid_wh if h <= scaled_wh], default=1)
    ww = wh * 2

    # check divisibility of image sizes, window sizes, and local sizes
    assert (H // new_p) % wh == 0, "global sizes and window sizes not divisible"
    assert (W // new_p) % ww == 0, "global sizes and window sizes not divisible"
    assert ((H // sp1) // new_p) % wh == 0, "local sizes and window sizes not divisible"
    assert ((W // sp2) // new_p) % ww == 0, "local sizes and window sizes not divisible"

    return wh, ww

##########################################################################################
# Configuration
##########################################################################################
mode = "train" # or "inference"
benchmark = None # "graphcast", "hres", "ifs_ens", "fgn", or None
include_cooldown = False
loss = "mse" # "mse", "mse_weighted", "amse", "crps", "energy_score"
is_ensemble = loss in ("crps", "energy_score")
run_name = "pe-scaling-adamw-clip1-qknorm"
run_tag = "p4-e1024-d16-lr5em4"
scheduler_selector = ("-C", "gpu&hbm40g")
nodes = 32 if mode == "inference" else 16
batch_size = 16
rollout_steps = 1
head_dim = 64  # let's fix
embed_dim = 1024
depth = 16
num_heads = embed_dim // head_dim
patch_size = 4
lr = 5e-4
sp1 = 1
sp2 = 2
up = 2 if is_ensemble else 1
ensemble_size = 2 if is_ensemble else 1
noise_dim = 32 if is_ensemble else 0
# get an appropriate window size based on some base sizes
# as patch size reduces, window size increases to keep the physical area roughly the same
window_size = get_window_size(
    patch_size, sp1, sp2, img_size=[720, 1440], base_p=4, base_window_size=[9, 18]
)
# cooldown parameters
if include_cooldown:
    cooldown_to_iter = 46071
    cooldown_from_iter = 43768
    cooldown_fraction = 0.05
    cooldown_branch_from = (
        f"/registry/{run_name}/scaling-checkpoints/{run_tag}-cool{cooldown_to_iter}-base/checkpoints/ckpt_base_iter{cooldown_from_iter}.tar"
    )
    # change the run_tag
    loss_suffix = {"crps": "-crps", "energy_score": "-es", "amse": "-amse"}.get(loss, "")
    ar_suffix = f"-ar{rollout_steps}" if rollout_steps > 1 else ""
    noise_suffix = f"-noise{noise_dim}" if is_ensemble and noise_dim != 32 else ""
    ens_suffix = f"-ens{ensemble_size}" if is_ensemble and ensemble_size != 2 else ""
    run_tag += f"-cool{cooldown_to_iter}{loss_suffix}{ar_suffix}{noise_suffix}{ens_suffix}"
##########################################################################################


# Setup
# Training hyperparameters
train_params = {
    "data.batch_size": batch_size,
    "optimizer.lr": lr,
    "parallelism.sp2": sp2,
    "parallelism.sp1": sp1,
    "parallelism.up": up,
    "train.ensemble_size": ensemble_size,
    "train.num_rollout_steps": rollout_steps,
    "model.patch_size": patch_size,
    "model.embed_dim": embed_dim,
    "model.depth": depth,
    "model.num_heads": num_heads,
    "model.noise_dim": noise_dim,
    "model.window_size": f"[{window_size[0]},{window_size[1]}]",
    "optimizer": "adamw",
    "loss": loss,
    "train.clip_grad_norm": 1.0,
    "optimizer.max_iterations": 200000,
    "parallelism.micro_batch_size": 1,
}

if include_cooldown:
    cooldown_params = {
        "train.branch_from": cooldown_branch_from,
        "optimizer.scheduler": "cooldown",
        "optimizer.cooldown_to_iter": cooldown_to_iter,
        "optimizer.cooldown_from_iter": cooldown_from_iter,
        "optimizer.cooldown_fraction": cooldown_fraction,
    }

# Inference parameters
inference_params = {
    "parallelism.sp2": 1,
    "parallelism.sp1": 1,
    "parallelism.up": 1,
    "parallelism.timeout_minutes": 120,
}
if benchmark is not None:
    inference_params["inference.run_benchmark"] = benchmark
    if benchmark in ("fgn", "ifs_ens"):
        # 2022.h5 is the last ERA5 test file; Dec 21 + 240h = Dec 31
        inference_params["inference.start_date"] = "2022-01-01T00"
        inference_params["inference.end_date"] = "2022-12-21T12"
if benchmark is None:
    inference_params.update(
        {
            "inference.checkpoint": f"/registry/{run_name}/{run_tag}/checkpoints/ckpt_best.tar",
            "inference.checkpoint_hyperparams": f"/registry/{run_name}/{run_tag}/hyperparameters.yaml",
            "inference.checkpoint_version": "null" if is_ensemble else "legacy",
        }
    )
    if is_ensemble:
        inference_params.update(
            {
                "inference.ensemble_size": 50,
                "inference.member_chunk": 4,
                "inference.start_date": "2022-01-01T00",
                "inference.end_date": "2022-12-21T12",
            }
        )

if mode == "inference":
    if benchmark is not None:
        run_name = benchmark
        run_tag = "year2022" if benchmark in ("fgn", "ifs_ens") else "year2020"
    else:
        run_name = "swin"


def kv_to_arg_strings(params: dict) -> list[str]:
    return [f"{k}={v}" for k, v in params.items()]


def build_args_array(mode_val: str) -> list[str]:
    if mode_val == "train":
        args = kv_to_arg_strings(train_params)
        if include_cooldown:
            args += kv_to_arg_strings(cooldown_params)
        return args
    else:
        return kv_to_arg_strings(inference_params)


def build_sbatch_command(
    run_tag: str, args_list: list[str], submit_script: str
) -> list[str]:
    """
    Construct the sbatch command list with args expanded.
    """
    return [
        "sbatch",
        f"--job-name={run_name}",
        f"--nodes={nodes}",
        *scheduler_selector,
        submit_script,
        f"run_name={run_name}",
        f"run_tag={run_tag}",
        *args_list,
    ]


args_list = build_args_array(mode)
print("-" * 100)
print(f"Submitting with args for {run_name}/{run_tag} in {mode} mode:")
pprint.pprint(args_list)
print("-" * 100)
submit_script = (
    "submit_batch_inference.sh" if mode == "inference" else "submit_batch.sh"
)

cmd = build_sbatch_command(run_tag, args_list, submit_script)
print("-" * 100)
print("Sbatch command:", " ".join(cmd))
print("-" * 100)

try:
    resp = input("Proceed to submit with sbatch? [y/N]: ").strip().lower()
except EOFError:
    resp = ""
if resp in ("y", "yes"):
    try:
        subprocess.run(cmd, check=True)
        print(f"Submitted {run_name}")
    except subprocess.CalledProcessError as e:
        print(f"Submission failed with exit code {e.returncode}", file=sys.stderr)
        sys.exit(e.returncode)
else:
    print("Cancelled; not submitted.")
