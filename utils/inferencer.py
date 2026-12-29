import os
from typing import Dict, List, Union, Optional
import numpy as np
import torch
import torch.distributed as dist
from distributed.mappings import allgather_forward_split_backward
import logging
from utils.data_utils import (
    get_dataset,
    get_data_loader,
    get_preprocessor,
)
from models.helpers import get_model, load_legacy_model, load_model_state
import time
import wandb
from utils import comm
from utils.losses import SpreadSkillRatio, get_metric
from utils.misc_utils import (
    compute_power_spectrum,
    vis_fields,
)
import pynvml
from omegaconf import OmegaConf
import matplotlib.pyplot as plt
import torch_harmonics as th
import xarray as xr


# WeatherBench 2 forecast stores. Ensemble sizes match the published stores.
BENCHMARKS = {
    "graphcast": {
        "path": "gs://weatherbench2/datasets/graphcast/2020/date_range_2019-11-16_2021-02-01_12_hours.zarr",
        "ensemble_size": 1,
    },
    "hres": {
        "path": "gs://weatherbench2/datasets/hres/2016-2022-0012-1440x721.zarr",
        "ensemble_size": 1,
    },
    "ifs_ens": {
        "path": "gs://weatherbench2/datasets/ifs_ens/2018-2022-1440x721.zarr",
        "ensemble_size": 50,
    },
    "fgn": {
        "path": "gs://weatherbench2/datasets/fgn/2022-1440x721.zarr",
        "ensemble_size": 64,
    },
}

# map btw weatherbench2 and ours
variable_mapping = {
    "10m_u_component_of_wind": "u10m",
    "10m_v_component_of_wind": "v10m",
    "2m_temperature": "t2m",
    "mean_sea_level_pressure": "msl",
    "surface_pressure": "sp",
    "total_column_water_vapour": "tcwv",
    "geopotential": "z",
    "specific_humidity": "q",
    "temperature": "t",
    "u_component_of_wind": "u",
    "v_component_of_wind": "v",
}


class Inferencer:
    """inferencer class"""

    def __init__(self, cfg):
        """Initialize variables for inference and scoring."""
        # path vars
        self.cfg = cfg
        self.exp_dir = os.path.join("/expts", cfg.run_name, cfg.run_tag)

        # init the communicator groups (with model parallel if needed)
        comm.init(cfg)

        self.world_size = comm.get_world_size()
        self.local_rank = comm.get_local_rank()
        self.world_rank = comm.get_world_rank()

        if torch.cuda.is_available():
            torch.cuda.set_device(self.local_rank)
            torch.backends.cudnn.benchmark = True
            self.device = torch.device("cuda:%d" % self.local_rank)
        else:
            self.device = torch.device("cpu")

        pynvml.nvmlInit()
        self.nvml_handle = pynvml.nvmlDeviceGetHandleByIndex(self.device.index)

        self.log_to_screen = cfg.logging.log_to_screen and self.world_rank == 0
        self.log_to_wandb = cfg.logging.log_to_wandb and self.world_rank == 0
        self.cfg = cfg

    def init_exp_dir(self, exp_dir):
        self.checkpoint_file = self.cfg.inference.checkpoint

        # get the trained model's config
        hyperparams_path = self.cfg.inference.checkpoint_hyperparams
        if os.path.exists(hyperparams_path):
            trained_cfg = OmegaConf.load(hyperparams_path)
            # the model is the same as the trained config's model
            self.cfg.model = trained_cfg.model
            # use the same context windows as the trained config
            self.cfg.train = trained_cfg.train
            # no rollout steps in inference
            self.cfg.train.num_rollout_steps = 1
            if self.log_to_screen:
                logging.info(f"Loaded trained model's config from {hyperparams_path}")
        else:
            if self.log_to_screen:
                logging.info(
                    f"No hyperparameters.yaml found at {hyperparams_path}, using CLI only!"
                )

        if self.world_rank == 0:
            if not os.path.isfile(self.checkpoint_file) and not self.cfg.inference.run_benchmark:
                raise FileNotFoundError(
                    f"Checkpoint file not found at {self.checkpoint_file}"
                )
            wandb_dir = os.path.join(self.exp_dir, "wandb/")
            if not os.path.isdir(wandb_dir):
                os.makedirs(os.path.join(self.exp_dir, "wandb/"))

    def launch(self):
        self.init_exp_dir(self.exp_dir)
        if self.log_to_wandb:
            wandb_config = OmegaConf.to_container(
                self.cfg, resolve=True, throw_on_missing=True
            )
            wandb.init(
                dir=os.path.join(self.exp_dir, "wandb"),
                name=self.cfg.run_name + "_" + self.cfg.run_tag,
                config=wandb_config,
                group=self.cfg.run_name,
                project=self.cfg.logging.project_inference,
                entity=self.cfg.logging.entity,
                resume=False,
            )
        self.build_and_run()

    def build_and_run(self):
        if self.world_rank == 0:
            logging.info("------------------ Config ------------------")
            _ = [logging.info(l) for l in OmegaConf.to_yaml(self.cfg).split("\n")]
            logging.info("--------------------------------------------")

        # dump the full config to disk/wandb
        if self.world_rank == 0:
            OmegaConf.save(self.cfg, os.path.join(self.exp_dir, "hyperparameters.yaml"))
            if self.log_to_wandb:
                wandb.save(os.path.join(self.exp_dir, "hyperparameters.yaml"))

        # mode test will take 12 hourly data from the year (or the full year if dt > 12)
        self.test_dataset = get_dataset(self.cfg, mode="test")
        self.test_data_loader, self.test_sampler = get_data_loader(
            self.cfg,
            self.test_dataset,
            mode="test",
        )

        # inference metadata
        self.metadata = self.test_dataset.metadata
        self.n_channels = self.metadata["n_channels"]
        self.n_lat = len(self.metadata["global_latitudes"])
        self.n_lon = len(self.metadata["global_longitudes"])
        self.context_window = self.metadata["temporal_context_window"]
        self.dt_hours = int(self.metadata["dt_hours"] * self.metadata["dt_scale"] / np.timedelta64(1, "h"))
        self.lead_times = list(
            range(
                self.dt_hours,
                self.cfg.inference.time_horizon_in_hours + 1,
                self.dt_hours,
            )
        )
        self.n_inference_steps = len(self.lead_times)

        start_date = np.datetime64(self.cfg.inference.start_date)
        end_date = np.datetime64(self.cfg.inference.end_date)
        # ics are at 12h intervals between start and end date
        self.ics = np.arange(
            start_date, end_date + np.timedelta64(12, "h"), np.timedelta64(12, "h")
        )
        # self.ics = self.ics[0:8] # cut short for debugging
        self.total_ic_count = len(self.ics)
        # use dp for sharding IC list
        self.ics = self.ics[comm.get_rank("dp") :: comm.get_size("dp")]
        logging.info(
            f"rank {comm.get_rank('dp')} running inference for {len(self.ics)} ICs"
        )

        # logs
        self.set_log_channels()
        self.ic_count = 0

        # metrics: scores are stored per IC and averaged over ICs at the end,
        # so RMSE is a mean of per-IC RMSEs (same as older runs)
        self.weighted_rmse = get_metric(
            "weighted_rmse", self.metadata, temporal_average=False
        ).to(self.device)
        self.crps_metric = get_metric("crps", self.metadata).to(self.device)
        self.spread_skill = get_metric("spread_skill", self.metadata).to(self.device)
        self.mean = torch.as_tensor(self.test_dataset.means).to(self.device)
        self.std = torch.as_tensor(self.test_dataset.stds).to(self.device)
        if comm.get_size("up") > 1:
            raise ValueError("Inference does not support up > 1; set parallelism.up=1")
        self.run_benchmark = self.cfg.inference.run_benchmark
        inf_ens = getattr(self.cfg.inference, "ensemble_size", None)
        if inf_ens is not None:
            self.n_ens = int(inf_ens)
        elif self.run_benchmark in BENCHMARKS:
            self.n_ens = BENCHMARKS[self.run_benchmark]["ensemble_size"]
        else:
            self.n_ens = int(getattr(self.cfg.train, "ensemble_size", 1))
        self.ensemble = self.n_ens > 1
        if self.ensemble and self.run_benchmark in BENCHMARKS:
            if BENCHMARKS[self.run_benchmark]["ensemble_size"] == 1:
                raise ValueError(
                    f"{self.run_benchmark} is deterministic; set inference.ensemble_size to 1 or null"
                )
        if self.ensemble and not self.run_benchmark:
            if not getattr(self.cfg.model, "noise_dim", 0):
                raise ValueError(
                    "ensemble_size > 1 needs a noise-conditioned model (model.noise_dim > 0)"
                )
        if self.log_to_screen:
            logging.info(f"Inference ensemble_size={self.n_ens}")
        # rmse is of the forecast, or of the ensemble mean; mse and var feed the
        # WeatherBench 2 spread-skill ratio
        score_names = ["rmse", "rmse_member", "crps", "mse", "var"] if self.ensemble else ["rmse"]
        score_shape = (len(self.ics), self.n_channels, len(self.lead_times))
        self.scores = {
            name: torch.zeros(score_shape, dtype=torch.float32, device=self.device)
            for name in score_names
        }
        self.sht = th.RealSHT(
            self.n_lat,
            self.n_lon,
            lmax=self.n_lat,
            mmax=self.n_lat,
            grid="equiangular",
        ).to(self.device)
        # spectra only at selected lead times. Ensemble stores the mean, the
        # first member, and the target. Deterministic stores the forecast and the target.
        self.spectrum_sources = (
            ["mean", "member0", "target"] if self.ensemble else ["prediction", "target"]
        )
        self.spectra = {}
        for lead_time in self.spectra_times_in_hours:
            self.spectra[lead_time] = torch.zeros(
                (
                    len(self.ics),
                    len(self.spectrum_sources),
                    self.n_channels,
                    self.sht.lmax,
                ),
                dtype=torch.float32,
                device=self.device,
            )

        # init model
        if not self.run_benchmark:
            self.model = get_model(self.cfg, domain_metadata=self.metadata).to(
                self.device
            )
            self.model = comm.all_model_groups_exist(self.model)
            self.preprocessor = get_preprocessor(self.cfg, self.test_dataset).to(
                self.device
            )
            logging.info("Loading checkpoint %s" % self.checkpoint_file)
            self.restore_checkpoint(self.checkpoint_file)
            if self.log_to_screen:
                logging.info(self.model)
            self.model.eval()
        else:
            # get preds directly from gc
            if self.run_benchmark not in BENCHMARKS:
                raise ValueError(
                    f"Invalid benchmark: {self.run_benchmark}. "
                    f"Expected one of {tuple(BENCHMARKS)}"
                )
            storage_options = {"token": "anon", "requests_timeout": 120}
            self.benchmark = xr.open_zarr(
                BENCHMARKS[self.run_benchmark]["path"], storage_options=storage_options
            )
            lat = (
                self.benchmark["latitude"]
                if "latitude" in self.benchmark.coords
                else self.benchmark["lat"]
            )
            self.benchmark_lat_south_first = float(lat.values[0]) < float(lat.values[-1])
            if not self.ensemble:
                self.benchmark_pred = torch.zeros(
                    (len(self.lead_times), self.n_channels, self.n_lat, self.n_lon),
                    dtype=torch.float32,
                )

        self.inference()

    def _on_model_grid(self, array):
        """Orient a WeatherBench field north-to-south and drop the south pole."""
        if self.benchmark_lat_south_first:
            array = np.flip(array, axis=-2)
        return torch.from_numpy(np.ascontiguousarray(array[..., :-1, :], dtype=np.float32))

    def _select_benchmark_lead(self, ic, leads):
        coord = self.benchmark["prediction_timedelta"]
        if np.issubdtype(coord.dtype, np.timedelta64):
            sel = (
                [np.timedelta64(int(t), "h") for t in leads]
                if isinstance(leads, (list, tuple))
                else np.timedelta64(int(leads), "h")
            )
        else:
            sel = leads
        return self.benchmark.sel(time=ic, prediction_timedelta=sel)

    def _fill_benchmark_tensor(self, forecast, leading_dim, out):
        """Fill (leading, channel, lat, lon) from an xarray benchmark slice."""
        out.fill_(torch.nan)
        lat_name = "latitude" if "latitude" in forecast.dims else "lat"
        lon_name = "longitude" if "longitude" in forecast.dims else "lon"
        model_to_benchmark = {v: k for k, v in variable_mapping.items()}
        channels_by_var = {}
        missing_channels = []

        for ch_idx, ch_name in enumerate(self.metadata["channels"]):
            if isinstance(ch_name, bytes):
                ch_name = ch_name.decode("utf-8")
            if len(ch_name) > 1 and ch_name[-1].isdigit():
                model_var = ch_name.rstrip("0123456789")
                level = int(ch_name[len(model_var) :])
            else:
                model_var, level = ch_name, None
            bench_var = model_to_benchmark.get(model_var)
            if bench_var is None or bench_var not in forecast.data_vars:
                missing_channels.append(ch_name)
                continue
            channels_by_var.setdefault(bench_var, []).append((ch_idx, ch_name, level))

        for bench_var, channels in channels_by_var.items():
            da = forecast[bench_var]
            levels = [lvl for _, _, lvl in channels if lvl is not None]
            if levels:
                available = set(da["level"].values)
                valid = [c for c in channels if c[2] in available]
                missing_channels.extend(name for _, name, lvl in channels if lvl not in available)
                if not valid:
                    continue
                da = da.sel(level=[c[2] for c in valid]).transpose(
                    leading_dim, "level", lat_name, lon_name
                )
                tensor = self._on_model_grid(np.asarray(da.values, dtype=np.float32))
                for lvl_idx, (ch_idx, _, _) in enumerate(valid):
                    out[:, ch_idx] = tensor[:, lvl_idx]
            else:
                da = da.transpose(leading_dim, lat_name, lon_name)
                tensor = self._on_model_grid(np.asarray(da.values, dtype=np.float32))
                for ch_idx, ch_name, _ in channels:
                    if tensor.ndim != 3:
                        missing_channels.append(ch_name)
                        continue
                    out[:, ch_idx] = tensor

        if missing_channels and not getattr(self, "_logged_missing_channels", False):
            self._logged_missing_channels = True
            if self.log_to_screen:
                logging.info(
                    f"Benchmark does not provide channels: {missing_channels}; "
                    "their metrics will be NaN"
                )
        if missing_channels:
            missing_set = set(missing_channels)
            self.log_channels = [ch for ch in self.log_channels if ch not in missing_set]

    def _load_ensemble_lead(self, ic, lead_time):
        """One lead of an ensemble benchmark, shaped (member, channel, lat, lon)."""
        forecast = self._select_benchmark_lead(ic, lead_time)
        member_dim = next(
            name for name in ("sample", "number", "realization") if name in forecast.dims
        )
        n_avail = forecast.sizes[member_dim]
        if self.n_ens > n_avail:
            raise ValueError(
                f"ensemble_size={self.n_ens} exceeds available members ({n_avail}) "
                f"in {self.run_benchmark}"
            )
        forecast = forecast.isel({member_dim: slice(0, self.n_ens)})
        out = torch.empty(
            (self.n_ens, self.n_channels, self.n_lat, self.n_lon),
            dtype=torch.float32,
        )
        self._fill_benchmark_tensor(forecast, member_dim, out)
        return out

    def set_benchmark_pred(self, ic, lead_times):
        """Load all leads of a deterministic benchmark into self.benchmark_pred."""
        forecast = self._select_benchmark_lead(ic, lead_times)
        self._fill_benchmark_tensor(forecast, "prediction_timedelta", self.benchmark_pred)

    def all_gather_helper(self, x):
        with torch.no_grad():
            x_ag = allgather_forward_split_backward(
                x, dim=-1, comm_name="sp2", shapes=self.metadata["sp_shapes"][1]
            )
            x_ag = allgather_forward_split_backward(
                x_ag, dim=-2, comm_name="sp1", shapes=self.metadata["sp_shapes"][0]
            )
            return x_ag


    def set_log_channels(self):
        """Generate log channels from config: surface vars + atmospheric vars at specified levels"""
        log_channels = []
        # surface variables
        log_channels.extend(self.cfg.inference.log_sfc)
        # pressure level variables
        for var in self.cfg.inference.log_var:
            for level in self.cfg.inference.log_levels:
                log_channels.append(f"{var}{level}")

        # quick check that all log_channels exist in metadata["channels"]
        missing = [ch for ch in log_channels if ch not in self.metadata["channels"]]
        if self.log_to_screen:
            if missing:
                logging.info(
                    f"Some log channels are not there in the dataset: {missing}"
                )
            log_channels = [
                ch for ch in log_channels if ch in self.metadata["channels"]
            ]
            logging.info(f"Logging available channels: {log_channels}")
        self.log_channels = log_channels
        self.spectra_times_in_hours = self.cfg.inference.spectra_times_in_hours

    def log_memory_usage(self):
        """Logs the memory usage of the GPU"""
        if self.log_to_screen:
            all_mem_gb = pynvml.nvmlDeviceGetMemoryInfo(self.nvml_handle).used / (
                1024.0 * 1024.0 * 1024.0
            )
            max_reserved_gb = torch.cuda.max_memory_reserved(device=self.device) / (
                1024.0 * 1024.0 * 1024.0
            )
            max_mem_gb = torch.cuda.max_memory_allocated(device=self.device) / (
                1024.0 * 1024.0 * 1024.0
            )
            logging.info(
                f"pynvml mem: {all_mem_gb} GB, torch allocated: {max_mem_gb} GB, torch reserved: {max_reserved_gb} GB"
            )

    def _predict(self, window, out=None):
        """One model step for every member. window: (E, T, C, H, W), normalized.

        Members run as a batch, in chunks of inference.member_chunk (null: all at once).
        If ``out`` is given, chunk outputs are written into it in-place to avoid
        double-allocating all E members in RAM.
        """
        chunk = getattr(self.cfg.inference, "member_chunk", None) or window.shape[0]
        if out is not None:
            offset = 0
            for x in window.split(chunk):
                y = self.model(
                    self.preprocessor(x.to(self.device), device=self.device, mode="inference")
                )
                n = y.shape[0]
                out[offset : offset + n].copy_(y, non_blocking=False)
                offset += n
            return out
        return torch.cat(
            [
                self.model(
                    self.preprocessor(x.to(self.device), device=self.device, mode="inference")
                )
                for x in window.split(chunk)
            ]
        )

    def _score(self, members, target, step_idx):
        """Score one lead. members: (E, C, H, W) in physical units (E=1 when
        deterministic), target: (C, H, W). Ensemble members on the CPU (benchmarks)
        move to the GPU one channel at a time to bound memory."""
        step = 1 if self.ensemble and not members.is_cuda else self.n_channels
        for c in range(0, self.n_channels, step):
            field = members[:, c : c + step].to(self.device)
            truth = target[c : c + step]
            mean = field.mean(dim=0)
            scores = {"rmse": self.weighted_rmse(mean, truth)}
            if self.ensemble:
                scores.update(
                    rmse_member=self.weighted_rmse(field[0], truth),
                    crps=self.crps_metric(field, truth),
                    **self.spread_skill(field, truth),  # var, mse
                )
            for name, value in scores.items():
                self.scores[name][self.ic_count, c : c + step, step_idx] = value

    def inference(self):
        with torch.inference_mode():
            visualize = True
            for ic in self.ics:
                inference_time = time.time()
                if self.log_to_screen:
                    logging.info(f"Running inference for IC {ic}")

                dt_hours = self.dt_hours
                past = self.context_window - 1
                ts_input_window = (
                    ic
                    - np.timedelta64(past * dt_hours, "h")
                    + np.timedelta64(dt_hours, "h") * np.arange(self.context_window)
                )
                input_window = (
                    self.test_dataset.get_samples(ts_input_window)
                    .unsqueeze(0)
                    .to(self.device)
                )

                if self.run_benchmark and not self.ensemble:
                    logging.info(f"Getting benchmark prediction for IC {ic}")
                    self.set_benchmark_pred(ic, self.lead_times)
                    logging.info(
                        f"Benchmark prediction shape: {self.benchmark_pred.shape}"
                    )

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

                # all members start from the same input window: (E, T, C, H, W)
                # keep ensemble state on CPU and reuse one output buffer to bound RAM
                win_src = input_window.cpu() if self.ensemble else input_window
                window = None if self.run_benchmark else win_src.repeat(self.n_ens, 1, 1, 1, 1)
                gen_buf = (
                    torch.empty((self.n_ens, 1, *window.shape[2:]), dtype=torch.float32)
                    if self.ensemble and not self.run_benchmark
                    else None
                )
                std = self.std.cpu() if self.ensemble else self.std
                mean = self.mean.cpu() if self.ensemble else self.mean
                for i, lead_time in enumerate(self.lead_times):
                    target_ts = [ic + np.timedelta64(lead_time, "h")]
                    target = self.test_dataset.get_samples(target_ts).to(self.device)
                    target = (target * self.std + self.mean)[0]  # (C, H, W), physical units

                    # members: (E, C, H, W) in physical units, E=1 when deterministic
                    if self.run_benchmark and self.ensemble:
                        members = self._load_ensemble_lead(ic, lead_time)
                    elif self.run_benchmark:
                        members = self.benchmark_pred[i : i + 1]
                    else:
                        gen = self._predict(window, out=gen_buf)  # (E, 1, C, H, W), normalized
                        if window.shape[1] > 1:
                            window = torch.roll(window, shifts=-1, dims=1)
                        window[:, -1].copy_(gen[:, 0])
                        members = gen[:, 0].mul_(std).add_(mean)
                    self._score(members, target, i)

                    if self.log_to_screen:
                        if i == 0:
                            self.log_memory_usage()
                        if i % 10 == 0:
                            label = "crps" if self.ensemble else "rmse"
                            value = self.scores[label][self.ic_count, 0, i].item()
                            logging.info(f"{label.upper()} for u10m at step {lead_time}h = {value}")

                    if lead_time in self.spectra_times_in_hours:
                        if self.log_to_screen:
                            logging.info(
                                f"Computing spectra for lead time {lead_time}h"
                            )
                        # (1, C, H, W) each, in the order of self.spectrum_sources
                        fields = [members[:1], target.unsqueeze(0)]
                        if self.ensemble:
                            fields.insert(0, members.mean(dim=0, keepdim=True))
                        fields = [self.all_gather_helper(f.to(self.device)) for f in fields]
                        for s, field in enumerate(fields):
                            self.spectra[lead_time][self.ic_count, s] = compute_power_spectrum(
                                field, self.sht
                            )[0]

                        if visualize and comm.get_world_rank() == 0:
                            fig = vis_fields(
                                [fields[0][0, 0].cpu().numpy(), fields[-1][0, 0].cpu().numpy()]
                            )
                            plt.savefig(os.path.join(self.exp_dir, f"vis_{ic}_{lead_time}h.png"))
                            plt.close(fig)

                inference_time = time.time() - inference_time
                if self.log_to_screen:
                    logging.info(
                        f"Inference time for IC {ic}: {inference_time} seconds"
                    )

                self.ic_count += 1
                visualize = False # only visualize the first IC

        self.compute_final_metrics()

        if self.log_to_wandb:
            wandb.finish()
        pynvml.nvmlShutdown()

    def compute_final_metrics(self):
        """Average scores over initial conditions and data-parallel ranks."""
        assert self.ic_count > 0, "No initial conditions processed"

        # some ics may be unstable - track them and remove them from the metrics
        unstable_count = 0
        for ic in range(self.ic_count):
            if (self.scores["rmse"][ic, 0] > 10).any():
                unstable_count += 1
                for score in self.scores.values():
                    score[ic] = 0
                for lead_time in self.spectra:
                    self.spectra[lead_time][ic] = 0

        self.ic_count -= unstable_count

        dp = comm.get_group("dp")
        for name in self.scores:
            self.scores[name] = self.scores[name].sum(dim=0)
            dist.all_reduce(self.scores[name], op=dist.ReduceOp.SUM, group=dp)
        for lead_time in self.spectra:
            self.spectra[lead_time] = self.spectra[lead_time].sum(dim=0)
        for lead_time in self.spectra:
            dist.all_reduce(self.spectra[lead_time], op=dist.ReduceOp.SUM, group=dp)
        ic_count_tensor = torch.tensor(
            self.ic_count, dtype=torch.int32, device=self.device
        )
        dist.all_reduce(ic_count_tensor, op=dist.ReduceOp.SUM, group=dp)
        total_ic_count = ic_count_tensor.item()

        unstable_tensor = torch.tensor(unstable_count, dtype=torch.int32, device=self.device)
        dist.all_reduce(unstable_tensor, op=dist.ReduceOp.SUM, group=dp)
        total_unstable = unstable_tensor.item()

        if self.log_to_screen:
            print(f"Number of unstable ICs (RMSE > 10): {total_unstable} out of {self.total_ic_count}")

        assert total_ic_count == self.total_ic_count - total_unstable, f"Total IC count mismatch: {total_ic_count} != {self.total_ic_count} - {total_unstable}"

        # mean over ICs: rmse, rmse_member, crps (each (n_channels, n_steps))
        self.results = {name: total / total_ic_count for name, total in self.scores.items()}
        if self.ensemble:
            var, mse = self.results.pop("var"), self.results.pop("mse")
            self.results["spread"] = torch.sqrt(var)
            self.results["spread_skill"] = SpreadSkillRatio.ratio(var, mse, self.n_ens)
        for lead_time in self.spectra:
            self.spectra[lead_time] /= total_ic_count

        if self.world_rank == 0:
            channels = [
                channel.decode("utf-8") if isinstance(channel, bytes) else channel
                for channel in self.metadata["channels"]
            ]
            saved = dict(
                channels=np.asarray(channels),
                lead_times_hours=np.asarray(self.lead_times),
                total_ic_count=total_ic_count,
                unstable_ic_count=total_unstable,
            )
            spectra = torch.stack(
                [self.spectra[t] for t in self.spectra_times_in_hours], dim=0
            )
            saved.update(
                spectra=spectra.detach().cpu().numpy(),
                spectra_times_hours=np.asarray(self.spectra_times_in_hours),
                spherical_degree=np.arange(self.sht.lmax),
                spectrum_sources=np.asarray(self.spectrum_sources),
            )
            saved.update({k: v.detach().cpu().numpy() for k, v in self.results.items()})
            np.savez(os.path.join(self.exp_dir, "inference_metrics.npz"), **saved)

        for i, lead_time in enumerate(self.lead_times):
            logs = {}
            for channel in self.log_channels:
                if channel not in self.metadata["channels"]:
                    continue
                channel_idx = self.metadata["channels"].index(channel)
                for name, values in self.results.items():
                    logs[f"{name}_{channel}"] = values[channel_idx, i].item()

            if self.log_to_wandb:
                wandb.log(logs, step=int(lead_time), commit=True)

        if self.log_to_wandb:
            for name in ("rmse", "rmse_member"):
                if name not in self.results:
                    continue
                values = self.results[name]
                for channel in self.log_channels:
                    if channel not in self.metadata["channels"]:
                        continue
                    channel_idx = self.metadata["channels"].index(channel)
                    np.save(
                        os.path.join(self.exp_dir, f"{name}_{channel}.npy"),
                        values[channel_idx].detach().cpu().numpy(),
                    )

            for lead_time in self.spectra_times_in_hours:
                for channel in self.log_channels:
                    if channel not in self.metadata["channels"]:
                        continue
                    channel_idx = self.metadata["channels"].index(channel)
                    curves = [
                        self.spectra[lead_time][s, channel_idx].detach().cpu().numpy()
                        for s in range(len(self.spectrum_sources))
                    ]
                    np.save(
                        os.path.join(self.exp_dir, f"spectra_{channel}_{lead_time}h.npy"),
                        np.stack(curves, axis=0),
                    )
                    x = np.arange(1, len(curves[0]))
                    spectrum_plot = wandb.plot.line_series(
                        xs=np.log10(x),
                        ys=[np.log10(curve[1:]) for curve in curves],
                        keys=list(self.spectrum_sources),
                        title=f"Spectrum {channel} at {lead_time}h",
                        xname="log10(Wavenumber)",
                    )
                    wandb.log({f"spectrum_{channel}_{lead_time}h": spectrum_plot})

    def restore_checkpoint(self, checkpoint_path):
        checkpoint = torch.load(
            checkpoint_path,
            map_location="cuda:{}".format(self.local_rank),
            weights_only=False,
        )
        checkpoint_version = getattr(
            self.cfg.inference, "checkpoint_version", None
        )
        if checkpoint_version is None:
            load_model_state(self.model, checkpoint["model_state"])
        elif checkpoint_version == "legacy":
            load_legacy_model(self.model, checkpoint["model_state"])
        else:
            raise ValueError(
                f"Unsupported checkpoint_version: {checkpoint_version!r}"
            )
