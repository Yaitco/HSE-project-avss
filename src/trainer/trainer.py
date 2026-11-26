"""
Separation training steps, validation metrics and model performance reporting.
"""

from src.metrics.tracker import MetricTracker
from src.metrics.separation_metric import calculate_metrics
from src.trainer.base_trainer import BaseTrainer

import torch
from torch.utils.flop_counter import FlopCounterMode
from torch.nn.attention import SDPBackend, sdpa_kernel

import pandas as pd
from time import perf_counter


class Trainer(BaseTrainer):
    """
    Run separation batches with optional FP16 AMP, gradient clipping and metric
    tracking.
    """

    def process_batch(self, batch, metrics: MetricTracker):
        """
        Move inputs, run the model and loss, and update the optimizer in training mode.

        AMP applies to the model forward pass. Training timings cover zero_grad,
        forward, loss, backward, clipping and the optimizer step, with CUDA synchronization;
        data transfer, metric evaluation and logging are outside this timer.

        Args:
            batch (dict): Collated mixtures, reference sources and optional videos.
            metrics (MetricTracker): Accumulator for losses and partition metrics.

        Returns:
            batch (dict): Device-side batch with predictions and scalar losses added.
        """
        batch = self.move_batch_to_device(batch)
        batch = self.transform_batch(batch)  # transform batch on device -- faster

        metric_funcs = self.metrics["inference"]
        if self.is_train:
            metric_funcs = self.metrics["train"]

            torch.cuda.synchronize(self.device)
            step_start = perf_counter()

            self.optimizer.zero_grad()

        with torch.autocast(
            device_type="cuda", dtype=torch.float16, enabled=self.use_amp
        ):
            outputs = self.model(**batch)

        batch.update(outputs)

        all_losses = self.criterion(**batch)
        batch.update(all_losses)

        if self.is_train:
            self.scaler.scale(
                batch["loss"]
            ).backward()  # sum of all losses is always called loss
            self.scaler.unscale_(self.optimizer)
            self._clip_grad_norm()
            self.scaler.step(self.optimizer)
            self.scaler.update()
            torch.cuda.synchronize(self.device)
            training_step_time_ms = (perf_counter() - step_start) * 1000
            self.training_step_times.append(training_step_time_ms)

        # update metrics for each loss (in case of multiple losses)
        for loss_name in self.config.writer.loss_names:
            metrics.update(
                loss_name, batch[loss_name].item(), n=batch["mixture"].size(0)
            )

        for name, value in calculate_metrics(metric_funcs, batch).items():
            metrics.update(name, value, n=batch["mixture"].size(0))
        return batch

    def _log_batch(self, batch_idx, batch, mode="train"):
        """
        Update the training performance table at a logging boundary.

        Args:
            batch_idx (int): Batch position in the partition.
            batch (dict): Processed batch.
            mode (str): Partition name; only train updates step timing.
        """
        if mode == "train":  # the method is called only every self.log_step steps
            self.log_training_time()
        else:
            pass

    def log_performance(self):
        """
        Save initial weights and log parameter count, FLOPs, inference time and memory.

        Uses a single 32000-sample input plus configured performance_inputs. Timing
        uses five warmup and ten measured forwards with the configured AMP setting.
        The caller invokes this before model compilation; model mode is restored.
        """
        self.training_step_times = []
        weights_path = self.checkpoint_dir / "model_weights.pth"
        weights_path.parent.mkdir(parents=True, exist_ok=True)

        torch.save(self.model.state_dict(), weights_path)
        model_size_mb = weights_path.stat().st_size / (1024**2)

        device = next(self.model.parameters()).device
        mixture = torch.randn(1, 32000, device=device)
        model_inputs = {"mixture": mixture}
        for name, shape in self.config.trainer.get("performance_inputs", {}).items():
            model_inputs[name] = torch.randn(*shape, device=device)
        was_training = self.model.training
        self.model.eval()

        fastpath = torch.backends.mha.get_fastpath_enabled()
        torch.backends.mha.set_fastpath_enabled(False)

        with torch.no_grad(), sdpa_kernel(SDPBackend.MATH):
            with FlopCounterMode(display=False) as counter:
                self.model(**model_inputs)

        flops = counter.get_total_flops()
        torch.backends.mha.set_fastpath_enabled(fastpath)

        with torch.inference_mode(), torch.autocast(
            device_type="cuda", dtype=torch.float16, enabled=self.use_amp
        ):
            for _ in range(5):
                self.model(**model_inputs)

            torch.cuda.synchronize(device)

            torch.cuda.reset_peak_memory_stats(device)
            start = perf_counter()

            for _ in range(10):
                self.model(**model_inputs)
                torch.cuda.synchronize(device)

            inference_time_ms = (perf_counter() - start) * 1000 / 10
            peak_gpu_memory_mb = torch.cuda.max_memory_allocated(device) / (1024**2)

        self.model.train(was_training)

        self.performance = {
            type(self.model).__name__: {
                "num_parameters": sum(p.numel() for p in self.model.parameters()),
                "model_size_mb": model_size_mb,
                "inference_time_ms": inference_time_ms,
                "peak_gpu_memory_mb": peak_gpu_memory_mb,
                "training_step_time_ms": None,
                "FLOPs": flops,
            }
        }

        self.writer.add_table(
            "performance",
            pd.DataFrame.from_dict(self.performance, orient="index"),
            overwrite=True,
        )

    def log_training_time(self):
        """
        Log mean synchronized training-step time, excluding the first five steps.
        """
        times = self.training_step_times[5:]

        if not times:
            return

        model_name = type(self.model).__name__

        self.performance[model_name]["training_step_time_ms"] = sum(times) / len(times)

        self.writer.add_table(
            "performance",
            pd.DataFrame.from_dict(self.performance, orient="index"),
            overwrite=True,
        )
