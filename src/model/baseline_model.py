"""
Legacy vector-classification baseline with parameter-count reporting.
"""

from torch import nn
from torch.nn import Sequential


class BaselineModel(nn.Module):
    """
    Legacy three-layer MLP classifier for vector inputs.
    """

    def __init__(self, n_feats, n_class, fc_hidden=512):
        """
        Args:
            n_feats (int): number of input features.
            n_class (int): number of classes.
            fc_hidden (int): number of hidden features.
        """
        super().__init__()

        self.net = Sequential(
            # Two hidden ReLU layers followed by class logits.
            nn.Linear(in_features=n_feats, out_features=fc_hidden),
            nn.ReLU(),
            nn.Linear(in_features=fc_hidden, out_features=fc_hidden),
            nn.ReLU(),
            nn.Linear(in_features=fc_hidden, out_features=n_class),
        )

    def forward(self, data_object, **batch):
        """
        Classify a batch of feature vectors.

        Args:
            data_object (Tensor): Feature vectors (B, n_feats).
            **batch: Additional batch fields, ignored.

        Returns:
            output (dict): logits with shape (B, n_class).
        """
        return {"logits": self.net(data_object)}

    def __str__(self):
        """
        Append total and trainable parameter counts to the module representation.
        """
        all_parameters = sum([p.numel() for p in self.parameters()])
        trainable_parameters = sum(
            [p.numel() for p in self.parameters() if p.requires_grad]
        )

        result_info = super().__str__()
        result_info = result_info + f"\nAll parameters: {all_parameters}"
        result_info = result_info + f"\nTrainable parameters: {trainable_parameters}"

        return result_info
