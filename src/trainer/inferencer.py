"""
Reference-optional separation inference, metric evaluation and audio export.
"""

from pathlib import Path

import torch
import soundfile as sf
from tqdm.auto import tqdm

from src.metrics.tracker import MetricTracker
from src.metrics.separation_metric import calculate_metrics
from src.trainer.base_trainer import BaseTrainer


class Inferencer(BaseTrainer):
    """
    Evaluate dataset partitions and optionally save separated audio without an
    optimizer.
    """

    def __init__(
        self,
        model,
        config,
        device,
        dataloaders,
        save_path,
        metrics=None,
        batch_transforms=None,
        skip_model_load=False,
    ):
        """
        Configure evaluation, optional export and checkpoint loading.

        Args:
            model (nn.Module): Separation model returning predicted_sources.
            config (DictConfig): Configuration containing an inferencer section.
            device (str | torch.device): Device for model inputs.
            dataloaders (dict[str, DataLoader]): Evaluation loaders keyed by partition.
            save_path (Path | None): Output root; None disables audio export.
            metrics (dict | None): Metrics under inference; None disables scoring.
            batch_transforms (dict | None): Device-side transforms keyed by partition
                and tensor name.
            skip_model_load (bool): Keep already loaded model weights instead of reading
                from_pretrained.
        """
        assert (
            skip_model_load or config.inferencer.get("from_pretrained") is not None
        ), "Provide checkpoint or set skip_model_load=True"

        self.config = config
        self.cfg_trainer = self.config.inferencer

        self.device = device

        self.model = model
        self.batch_transforms = batch_transforms

        # define dataloaders
        self.evaluation_dataloaders = {k: v for k, v in dataloaders.items()}

        # path definition

        self.save_path = save_path

        # define metrics
        self.metrics = metrics
        if self.metrics is not None:
            self.evaluation_metrics = MetricTracker(
                *[m.name for m in self.metrics["inference"]],
                writer=None,
            )
        else:
            self.evaluation_metrics = None

        if not skip_model_load:
            # init model
            self._from_pretrained(config.inferencer.get("from_pretrained"))

    def run_inference(self):
        """
        Run inference on each partition.

        Returns:
            part_logs (dict): part_logs[part_name] contains logs
                for the part_name partition.
        """
        part_logs = {}
        for part, dataloader in self.evaluation_dataloaders.items():
            logs = self._inference_part(part, dataloader)
            part_logs[part] = logs
        return part_logs

    def move_batch_to_device(self, batch):
        """
        Move configured tensor fields that exist in this batch.

        Args:
            batch (dict): Collated model inputs and optional references.

        Returns:
            batch (dict): The same dictionary with configured tensors on the inference
                device.
        """
        for name in self.cfg_trainer.device_tensors:
            if name in batch:
                batch[name] = batch[name].to(self.device)
        return batch

    def process_batch(self, batch_idx, batch, metrics, part):
        """
        Separate one batch, score available references and optionally export audio.

        Files retain their mixture names under <save_path>/<part>/s1 and s2. WAV
        outputs use FLOAT encoding; other formats use SoundFile defaults.

        Args:
            batch_idx (int): Batch position in the partition.
            batch (dict): Mixture, lengths, filenames and optional references/videos.
            metrics (MetricTracker | None): Accumulator for source-reference scores.
            part (str): Dataset partition and output subdirectory name.

        Returns:
            batch (dict): Device-side batch with model predictions added.
        """
        batch = self.move_batch_to_device(batch)
        batch = self.transform_batch(batch)  # transform batch on device -- faster

        outputs = self.model(**batch)
        batch.update(outputs)

        if metrics is not None and "sources" in batch:
            for name, value in calculate_metrics(
                self.metrics["inference"], batch
            ).items():
                metrics.update(name, value, n=batch["mixture"].size(0))

        if self.save_path is not None:
            batch_size = batch["mixture"].shape[0]

            for i in range(batch_size):
                filename = Path(batch["filename"][i])
                output_id = filename.name
                subtype = "FLOAT" if filename.suffix.lower() == ".wav" else None

                length = int(batch["lengths"][i])
                predicted_sources = (
                    batch["predicted_sources"][i, :, :length].detach().cpu().numpy()
                )
                sf.write(
                    self.save_path / part / "s1" / output_id,
                    predicted_sources[0],
                    samplerate=batch["sample_rate"],
                    subtype=subtype,
                )
                sf.write(
                    self.save_path / part / "s2" / output_id,
                    predicted_sources[1],
                    samplerate=batch["sample_rate"],
                    subtype=subtype,
                )

        return batch

    def _inference_part(self, part, dataloader):
        """
        Evaluate one partition in eval mode without gradients.

        Args:
            part (str): Partition name.
            dataloader (DataLoader): Collated evaluation batches.

        Returns:
            scores (dict): Sample-weighted metrics, or an empty dictionary when no
                references
                or metrics are available.
        """

        self.is_train = False
        self.model.eval()
        if self.evaluation_metrics:
            self.evaluation_metrics.reset()

        # create Save dir
        if self.save_path is not None:
            (self.save_path / part).mkdir(exist_ok=True, parents=True)
            (self.save_path / part / "s1").mkdir(exist_ok=True, parents=True)
            (self.save_path / part / "s2").mkdir(exist_ok=True, parents=True)

        has_references = False
        with torch.no_grad():
            for batch_idx, batch in tqdm(
                enumerate(dataloader),
                desc=part,
                total=len(dataloader),
            ):
                has_references = has_references or "sources" in batch
                batch = self.process_batch(
                    batch_idx=batch_idx,
                    batch=batch,
                    part=part,
                    metrics=self.evaluation_metrics,
                )
        if self.evaluation_metrics and has_references:
            return self.evaluation_metrics.result()
        return {}
