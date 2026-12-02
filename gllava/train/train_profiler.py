import json
import os
import time
from datetime import datetime

import torch
from transformers import TrainerCallback

try:
    import pynvml
    _HAS_NVML = True
except ImportError:  # profiling must never take the training run down
    _HAS_NVML = False


def _is_main_process(args):
    return args.local_rank in (-1, 0)


class _GpuSampler(object):
    def __init__(self, device_indices, interval=30.0):
        self.device_indices = device_indices
        self.interval = interval
        self._handles = None
        self._last_sample = 0.0
        self.n_samples = 0
        self.util_sum = 0.0
        self.util_max = 0.0
        self.per_gpu_peak_mem = {}  # index -> peak used bytes
        self.gpu_names = {}
        self.total_mem = {}
        self.failed = None

    def start(self):
        if not _HAS_NVML:
            self.failed = "pynvml not available -- utilization not recorded"
            return
        try:
            pynvml.nvmlInit()
            self._handles = {
                i: pynvml.nvmlDeviceGetHandleByIndex(i) for i in self.device_indices
            }
            for i, h in self._handles.items():
                name = pynvml.nvmlDeviceGetName(h)
                self.gpu_names[i] = name.decode() if isinstance(name, bytes) else name
                self.total_mem[i] = pynvml.nvmlDeviceGetMemoryInfo(h).total
        except Exception as exc:
            self._handles = None
            self.failed = f"NVML init failed: {exc}"

    def maybe_sample(self, now=None):
        """Take a reading if `interval` has elapsed since the last one."""
        if self._handles is None:
            return
        now = now or time.time()
        if now - self._last_sample < self.interval:
            return
        self._last_sample = now
        try:
            utils = []
            for i, h in self._handles.items():
                utils.append(pynvml.nvmlDeviceGetUtilizationRates(h).gpu)
                used = pynvml.nvmlDeviceGetMemoryInfo(h).used
                self.per_gpu_peak_mem[i] = max(self.per_gpu_peak_mem.get(i, 0), used)
            if utils:
                mean_util = sum(utils) / len(utils)
                self.util_sum += mean_util
                self.util_max = max(self.util_max, mean_util)
                self.n_samples += 1
        except Exception as exc:
            self.failed = f"NVML sampling failed: {exc}"
            self._handles = None  # stop trying after the first failure

    def stop(self):
        if self._handles is not None:
            self.maybe_sample(now=float("inf"))  # final reading before teardown
        self._handles = None
        try:
            pynvml.nvmlShutdown()
        except Exception:
            pass

    @property
    def util_mean(self):
        return self.util_sum / self.n_samples if self.n_samples else None


class ResourceProfilerCallback(TrainerCallback):
    def __init__(self, output_path, run_name, extra_info=None, sample_interval=30.0):
        self.output_path = output_path
        self.run_name = run_name
        self.extra_info = extra_info or {}
        self.sample_interval = sample_interval

        self.sampler = None
        self.enabled = False
        self.train_start = None
        self.epoch_start = None
        self.epoch_times = []
        self.step_times = []
        self._last_step_time = None
        self.num_gpus = 0

    # -- helpers ---------------------------------------------------------
    @staticmethod
    def _local_device_indices():
        visible = os.environ.get("CUDA_VISIBLE_DEVICES")
        if visible:
            out = []
            for tok in visible.split(","):
                tok = tok.strip()
                if tok.isdigit():
                    out.append(int(tok))
            if out:
                return out
        return list(range(torch.cuda.device_count()))

    # -- callbacks -------------------------------------------------------
    def on_train_begin(self, args, state, control, **kwargs):
        if not _is_main_process(args):
            return
        self.enabled = True
        self.train_start = time.time()
        self._last_step_time = self.train_start
        self.epoch_start = self.train_start

        # world_size counts the processes in the job -- one per GPU here --
        # which is what GPU-hours should be billed against.
        self.num_gpus = max(getattr(args, "world_size", 1) or 1, 1)

        torch.cuda.reset_peak_memory_stats()
        self.sampler = _GpuSampler(self._local_device_indices(), self.sample_interval)
        self.sampler.start()

    def on_step_end(self, args, state, control, **kwargs):
        if not self.enabled:
            return
        now = time.time()
        self.step_times.append(now - self._last_step_time)
        self._last_step_time = now
        # Rate-limited internally, so this is a no-op on most steps.
        self.sampler.maybe_sample(now)

    def on_epoch_end(self, args, state, control, **kwargs):
        if not self.enabled:
            return
        now = time.time()
        self.epoch_times.append(now - self.epoch_start)
        self.epoch_start = now

    def on_train_end(self, args, state, control, **kwargs):
        if not self.enabled:
            return
        total_seconds = time.time() - self.train_start
        if self.sampler is not None:
            self.sampler.stop()
        try:
            self._write_report(args, state, total_seconds)
        except Exception as exc:  # never fail a finished run over a report
            print(f"[profiler] failed to write report: {exc}")

    # -- reporting -------------------------------------------------------
    def _write_report(self, args, state, total_seconds):
        per_device_bs = args.per_device_train_batch_size
        grad_accum = args.gradient_accumulation_steps
        global_bs = per_device_bs * grad_accum * self.num_gpus

        gpu_hours = total_seconds / 3600.0 * self.num_gpus

        # Prefer measured epochs; fall back to dividing the total when the run
        # stopped mid-epoch (walltime, max_steps) so the field is never empty.
        if self.epoch_times:
            sec_per_epoch = sum(self.epoch_times) / len(self.epoch_times)
        elif state.epoch:
            sec_per_epoch = total_seconds / state.epoch
        else:
            sec_per_epoch = float("nan")

        steady_steps = self.step_times[1:] if len(self.step_times) > 1 else self.step_times
        sec_per_step = sum(steady_steps) / len(steady_steps) if steady_steps else float("nan")

        torch_peak = torch.cuda.max_memory_allocated()
        torch_reserved = torch.cuda.max_memory_reserved()

        s = self.sampler
        util_mean = util_max = nvml_peak = None
        gpu_name = total_mem = None
        per_gpu_peak = {}
        sampler_error = None
        if s is not None:
            sampler_error = s.failed
            if s.n_samples:
                util_mean = s.util_mean
                util_max = s.util_max
            if s.per_gpu_peak_mem:
                nvml_peak = max(s.per_gpu_peak_mem.values())
                per_gpu_peak = dict(s.per_gpu_peak_mem)
            if s.gpu_names:
                gpu_name = sorted(set(s.gpu_names.values()))[0]
                total_mem = max(s.total_mem.values()) if s.total_mem else None

        gb = lambda b: b / 1024 ** 3  # noqa: E731

        record = {
            "run_name": self.run_name,
            "finished_at": datetime.now().isoformat(timespec="seconds"),
            "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
            "gpu_name": gpu_name,
            "num_gpus": self.num_gpus,
            "per_device_train_batch_size": per_device_bs,
            "gradient_accumulation_steps": grad_accum,
            "global_batch_size": global_bs,
            "num_train_epochs": args.num_train_epochs,
            "epochs_completed": state.epoch,
            "global_steps": state.global_step,
            "total_train_seconds": total_seconds,
            "total_train_hours": total_seconds / 3600.0,
            "seconds_per_epoch": sec_per_epoch,
            "measured_epoch_seconds": self.epoch_times,
            "seconds_per_step": sec_per_step,
            "gpu_hours": gpu_hours,
            "torch_peak_allocated_gb": gb(torch_peak),
            "torch_peak_reserved_gb": gb(torch_reserved),
            "nvml_peak_used_gb": gb(nvml_peak) if nvml_peak else None,
            "gpu_total_memory_gb": gb(total_mem) if total_mem else None,
            "gpu_memory_utilization_pct": (100.0 * nvml_peak / total_mem)
            if (nvml_peak and total_mem) else None,
            "gpu_sm_utilization_mean_pct": util_mean,
            "gpu_sm_utilization_max_pct": util_max,
            "nvml_samples": s.n_samples if s else 0,
            "sampler_error": sampler_error,
        }
        record.update(self.extra_info)

        os.makedirs(os.path.dirname(os.path.abspath(self.output_path)) or ".", exist_ok=True)

        def fmt(v, spec=".2f"):
            if v is None:
                return "n/a"
            if isinstance(v, float) and v != v:  # NaN
                return "n/a"
            return format(v, spec) if isinstance(v, float) else str(v)

        lines = [
            "=" * 66,
            f"Resource report: {self.run_name}",
            "=" * 66,
            f"Finished at            : {record['finished_at']}",
            f"SLURM job id           : {record['slurm_job_id'] or 'n/a'}",
            "",
            "-- Batch size ----------------------------------------------------",
            f"Per-device batch size  : {per_device_bs}",
            f"Gradient accumulation  : {grad_accum}",
            f"Number of GPUs         : {self.num_gpus}",
            f"Global (effective) bs  : {global_bs}",
            "",
            "-- Time ----------------------------------------------------------",
            f"Epochs requested       : {args.num_train_epochs}",
            f"Epochs completed       : {fmt(state.epoch, '.3f')}",
            f"Optimizer steps        : {state.global_step}",
            f"Training Time (s/epoch): {fmt(sec_per_epoch)}",
            f"Time per step (s)      : {fmt(sec_per_step, '.3f')}",
            f"Total wall-clock (s)   : {fmt(total_seconds)}",
            f"Total wall-clock (h)   : {fmt(total_seconds / 3600.0, '.3f')}",
            f"GPU hours              : {fmt(gpu_hours, '.3f')}  ({fmt(total_seconds / 3600.0, '.3f')} h x {self.num_gpus} GPU)",
            "",
            "-- GPU memory ----------------------------------------------------",
            f"GPU model              : {gpu_name or 'n/a'}",
            f"Torch peak allocated   : {fmt(gb(torch_peak))} GB",
            f"Torch peak reserved    : {fmt(gb(torch_reserved))} GB",
            f"NVML peak used / GPU   : {fmt(gb(nvml_peak) if nvml_peak else None)} GB",
            f"GPU total memory       : {fmt(gb(total_mem) if total_mem else None)} GB",
            f"Memory utilization     : {fmt(record['gpu_memory_utilization_pct'], '.1f')} %",
            "",
            "-- GPU compute utilization ---------------------------------------",
            f"SM utilization (mean)  : {fmt(util_mean, '.1f')} %",
            f"SM utilization (max)   : {fmt(util_max, '.1f')} %",
            f"NVML samples           : {record['nvml_samples']} (>= {self.sample_interval:g}s apart, at step boundaries)",
        ]
        if per_gpu_peak:
            lines.append("")
            lines.append("-- Per-GPU peak memory (NVML) ------------------------------------")
            for idx in sorted(per_gpu_peak):
                lines.append(f"  GPU {idx}                : {fmt(gb(per_gpu_peak[idx]))} GB")
        if sampler_error:
            lines += ["", f"NOTE: {sampler_error}"]
        if self.extra_info:
            lines += ["", "-- Run config ----------------------------------------------------"]
            for k, v in self.extra_info.items():
                lines.append(f"{k:23s}: {v}")
        lines.append("=" * 66)
        lines.append("")

        with open(self.output_path, "w") as f:
            f.write("\n".join(lines))

        json_path = os.path.splitext(self.output_path)[0] + ".json"
        with open(json_path, "w") as f:
            json.dump(record, f, indent=2)

        print("\n".join(lines))
        print(f"[profiler] wrote {self.output_path} and {json_path}")


def attach_resource_profiler(trainer, training_args, run_name, extra_info=None):
    """Attach the profiler to `trainer`, writing into the run's output_dir."""
    report_dir = os.environ.get("PROFILE_REPORT_DIR", training_args.output_dir)
    stamp = os.environ.get("SLURM_JOB_ID") or datetime.now().strftime("%Y%m%d-%H%M%S")

    run_tag = os.environ.get("RUN_TAG")
    label = run_tag if run_tag else f"{run_name}_{stamp}"
    output_path = os.path.join(report_dir, f"resource_report_{label}.txt")
    interval = float(os.environ.get("PROFILE_SAMPLE_INTERVAL", "30"))

    trainer.add_callback(
        ResourceProfilerCallback(
            output_path=output_path,
            run_name=run_name,
            extra_info=extra_info,
            sample_interval=interval,
        )
    )
    return output_path
