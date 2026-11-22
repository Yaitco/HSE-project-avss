from time import perf_counter

import pandas as pd
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.utils.flop_counter import FlopCounterMode

from src.metrics.separation_metric import calculate_metrics
from src.metrics.tracker import MetricTracker
from src.trainer.base_trainer import BaseTrainer


class Trainer(BaseTrainer):
    """
    Trainer class. Defines the logic of batch logging and processing.
    """

    def process_batch(self, batch, metrics: MetricTracker):
        """
        Run batch through the model, compute metrics, compute loss,
        and do training step (during training stage).

        The function expects that criterion aggregates all losses
        (if there are many) into a single one defined in the 'loss' key.

        Args:
            batch (dict): dict-based batch containing the data from
                the dataloader.
            metrics (MetricTracker): MetricTracker object that computes
                and aggregates the metrics. The metrics depend on the type of
                the partition (train or inference).
        Returns:
            batch (dict): dict-based batch containing the data from
                the dataloader (possibly transformed via batch transform),
                model outputs, and losses.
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
        Log data from batch. Calls self.writer.add_* to log data
        to the experiment tracker.

        Args:
            batch_idx (int): index of the current batch.
            batch (dict): dict-based batch after going through
                the 'process_batch' function.
            mode (str): train or inference. Defines which logging
                rules to apply.
        """
        # method to log data from you batch
        # such as audio, text or images, for example

        # logging scheme might be different for different partitions
        if mode == "train":  # the method is called only every self.log_step steps
            # Log Stuff
            self.log_training_time()
        else:
            # Log Stuff
            pass

    def log_performance(self):
        self.training_step_times = []
        weights_path = self.checkpoint_dir / "model_weights.pth"
        weights_path.parent.mkdir(parents=True, exist_ok=True)

        torch.save(self.model.state_dict(), weights_path)
        model_size_mb = weights_path.stat().st_size / (1024**2)

        device = next(self.model.parameters()).device
        if "mouths1" in self.cfg_trainer.device_tensors:
            val_loader = self.evaluation_dataloaders["val"]
            batch = val_loader.collate_fn([val_loader.dataset[0]])
            model_inputs = {
                key: batch[key].to(device) for key in ("mixture", "mouths1", "mouths2")
            }
        else:
            model_inputs = {"mixture": torch.randn(1, 32000, device=device)}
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
