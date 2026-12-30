"""MAGIC ablation that learns masks over a fixed random recurrent backbone."""

import torch

from models.magic.magic_net import MagicNet
from models.magic.manager import MagicManager


class _RandomMagicManager(MagicManager):
    """Reuse MAGIC's lifecycle while keeping every recurrent weight fixed."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        # Train masks from task one, using the same initialization as Mask-Random.
        freeze_masks = self.model.create_freezemask()
        for mask in freeze_masks.values():
            mask.fill_(1)
        self.mask_list[1] = freeze_masks
        self.model.reinit_piggymask(freeze_masks=freeze_masks)
        self.model_optim = self._create_optimizer(self.model)
        # Task one already learns masks, so Mask-Last is valid at the first drift.
        self.previous_piggy = True

    def _create_optimizer(self, model):
        # Applied to initial training, Ignore, Mask-Last and Mask-Random alike.
        for name, parameter in model.classifier[0].named_parameters():
            parameter.requires_grad_(name.startswith("mask_real_"))
        for task_id, head in model.heads.items():
            head.requires_grad_(task_id == str(self.curr_task_idx))
        return torch.optim.Adam(
            (parameter for parameter in model.parameters() if parameter.requires_grad),
            lr=self.lr,
        )


class RandomMagicNet(MagicNet):
    """Learn recurrent masks and task heads without training backbone weights.

    Supports GRU and LSTM through MAGIC's existing model-class inference. The
    recurrent weights and biases are fixed from initialization, including when
    supplied through ``base_learner_weights``. Use an untrained shared base learner
    to compare random backbones with the same initialization as other methods.

    The first concept learns masks immediately. Drift comparisons include
    Mask-Random (``PiggyMask``), Mask-Last (``PiggyMask_last``), and optionally
    Ignore, using the existing rollback, selection, logging and retention rules.
    Hidden size never grows. Retained concepts share the fixed backbone and
    store masks and heads rather than full forgotten models.

    Streaming methods are inherited from MagicNet. Pickle retains pending
    comparisons and optimizer states. InferenceMagicNet supports CL evaluation,
    including resolving an unfinished comparison on its evaluation copy.
    """

    def __init__(
        self,
        model_class=None,
        base_learner_weights=None,
        ignore_option=True,
        name="Random_MAGIC_Net",
        **kwargs,
    ):
        """Configure mask learning on a fixed recurrent network.

        model_class defaults to PiggyBackGRU, or PiggyBackLSTM when inferred
        from the supplied base learner. base_learner_weights accepts the same
        independent recurrent-column or cPNN source as MagicNet. Its recurrent
        parameters are copied and frozen; the source is never trained or changed.
        ignore_option includes continued adaptation of current masks and head.
        name identifies this variant in diagnostic output.

        kwargs forwards MagicNet's learning, masking, checkpoint, grace-period,
        ensemble and sequence settings. This experiment uses trainable task
        heads (multi_head=True) and disables expansion (expand_option=False).
        Conflicting settings and a custom manager_class raise ValueError.
        """
        if kwargs.pop("expand_option", False):
            raise ValueError("RandomMagicNet does not expand its recurrent backbone")
        if not kwargs.pop("multi_head", True):
            raise ValueError(
                "RandomMagicNet requires trainable task heads (multi_head=True)"
            )
        if "manager_class" in kwargs:
            raise ValueError("RandomMagicNet manages backbone freezing internally")
        super().__init__(
            model_class=model_class,
            base_learner_weights=base_learner_weights,
            ignore_option=ignore_option,
            expand_option=False,
            multi_head=True,
            manager_class=_RandomMagicManager,
            name=name,
            **kwargs,
        )
