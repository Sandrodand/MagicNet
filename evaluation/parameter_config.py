import os
import pickle
from functools import partial
from tempfile import NamedTemporaryFile

import torch
from river import forest, stream
from river import tree
from river.drift import ADWIN

from detectors.sentinel import Sentinel
from models.crnn.cgru import cGRULinear
from models.crnn.clstm import cLSTMLinear
from models.cpnn.cpnn import cPNN
from models.cpnn.dynamic_cpnn import DynamicCPNN
from evaluation.learner_config import LearnerConfig
from models.magic.magic_net import MagicNet
from models.magic.random_magic_net import RandomMagicNet
from models.mh_crnn.mhcrnn import MultiHeadCrnn
from models.sml.temporally_augmented_classifier import TemporallyAugmentedClassifier
from models.sml.temporally_augmented_features_classifier import (
    TemporallyAugmentedFeaturesClassifier,
)


_UNSET = object()


class Config:
    """Configure data streams, detectors, and learner factories for an experiment."""
    def __init__(self, base_learner="clstm", *, base_rnn=None):
        """Enable one or more GRU or LSTM architectures, accepting cGRU and cLSTM aliases."""
        selected = base_learner if base_rnn is None else base_rnn
        if isinstance(selected, str):
            selected = [selected]
        self.base_rnn = [self._normalize_rnn(rnn) for rnn in selected]
        if not self.base_rnn or len(set(self.base_rnn)) != len(self.base_rnn):
            raise ValueError("Select at least one RNN without duplicates")
        self.ta_order = 9
        self.seq_len = 10
        self.num_features = 2
        self.batch_size = 128
        self.iterations = 1
        self.initial_task = 1
        self.eval_cl = None
        self.eval_preq = None
        self.path = None
        self.converters = None
        self.delta = 0.002
        self.output_size = 2
        self.hidden_size = {rnn: 50 for rnn in self.base_rnn}
        self.threshold_fn = "sigmoid"
        self.hidden_mult = {rnn: None for rnn in self.base_rnn}
        self.device = "cpu"
        self.mask_init = "uniform"
        self.ensemble_batches = {rnn: 50 for rnn in self.base_rnn}
        self.selection_batches = {rnn: 25 for rnn in self.base_rnn}
        self.save_ensemble_masks = False
        self.dyncpnn_selection_batches = {rnn: 50 for rnn in self.base_rnn}
        self.ensemble_th = {rnn: 1.05 for rnn in self.base_rnn}
        self.drift_delay = 1200
        self.save_column_freq = 500
        self.base_learner = {
            rnn: BaseLearner(partial(self.create_cpnn_for_dynamic, rnn=rnn))
            for rnn in self.base_rnn
        }

    @staticmethod
    def _normalize_rnn(rnn):
        aliases = {"gru": "gru", "cgru": "gru", "lstm": "lstm", "clstm": "lstm"}
        if not isinstance(rnn, str) or rnn.lower() not in aliases:
            raise ValueError("RNN must be 'gru' or 'lstm'")
        return aliases[rnn.lower()]

    def _resolve_rnn(self, rnn=None):
        if rnn is None:
            if len(self.base_rnn) != 1:
                raise ValueError("Select rnn explicitly when multiple RNNs are configured")
            return self.base_rnn[0]
        rnn = self._normalize_rnn(rnn)
        if rnn not in self.base_rnn:
            raise ValueError(f"RNN '{rnn}' is not enabled")
        return rnn

    def _update_rnn_parameter(self, name, value):
        if isinstance(value, dict):
            values = {self._normalize_rnn(key): item for key, item in value.items()}
            missing = set(self.base_rnn) - values.keys()
            if missing:
                raise ValueError(f"Missing {name} for: {', '.join(sorted(missing))}")
        else:
            values = {rnn: value for rnn in self.base_rnn}
        for rnn in self.base_rnn:
            if values[rnn] is not None or name == "hidden_mult":
                getattr(self, name)[rnn] = values[rnn]

    def set_params(
        self,
        ta_order=None,
        device=None,
        seq_len=None,
        num_features=None,
        batch_size=None,
        iterations=None,
        initial_task=None,
        path=None,
        converters=None,
        delta=None,
        output_size=None,
        hidden_size=None,
        threshold_fn=None,
        hidden_mult=None,
        ensemble_batches=None,
        ensemble_th=None,
        save_column_freq=_UNSET,
        drift_delay=_UNSET,
        selection_batches=None,
        dyncpnn_selection_batches=None,
        save_ensemble_masks=None,
    ):
        """Update the experiment configuration.

        Hidden size, expansion width, ensemble length, selection length, and
        expansion threshold accept either one value for all RNNs or a mapping
        with an entry for each enabled RNN. selection_batches applies to
        MAGIC Net and MultiHeadCRNN. dyncpnn_selection_batches applies to DYNcPNN.
        Omit save_column_freq or drift_delay to keep its current value, or pass
        None to clear it. Changes to data paths or model input and shape
        settings invalidate the affected cached base learners.
        """
        previous = (self.path, self.num_features, self.output_size, self.seq_len,
                    self.batch_size, self.device)
        previous_hidden = self.hidden_size.copy()
        if ta_order is not None:
            self.ta_order = ta_order
        if device is not None:
            self.device = device
        if seq_len is not None:
            self.seq_len = seq_len
        if num_features is not None:
            self.num_features = num_features
        if batch_size is not None:
            self.batch_size = batch_size
        if iterations is not None:
            self.iterations = iterations
        if initial_task is not None:
            self.initial_task = initial_task
        if path is not None:
            self.path = path
        if converters is not None:
            self.converters = converters
        if delta is not None:
            self.delta = delta
        if output_size is not None:
            self.output_size = output_size
        if hidden_size is not None:
            self._update_rnn_parameter("hidden_size", hidden_size)
        if threshold_fn is not None:
            self.threshold_fn = threshold_fn
        if hidden_mult is not None:
            self._update_rnn_parameter("hidden_mult", hidden_mult)
        if ensemble_batches is not None:
            self._update_rnn_parameter("ensemble_batches", ensemble_batches)
        if selection_batches is not None:
            self._update_rnn_parameter("selection_batches", selection_batches)
        if save_ensemble_masks is not None:
            self.save_ensemble_masks = save_ensemble_masks
        if dyncpnn_selection_batches is not None:
            self._update_rnn_parameter(
                "dyncpnn_selection_batches", dyncpnn_selection_batches
            )
        if ensemble_th is not None:
            self._update_rnn_parameter("ensemble_th", ensemble_th)
        if save_column_freq is not _UNSET:
            self.save_column_freq = save_column_freq
        if drift_delay is not _UNSET:
            self.drift_delay = drift_delay
        current = (self.path, self.num_features, self.output_size, self.seq_len,
                   self.batch_size, self.device)
        for rnn in self.base_rnn:
            if previous != current or previous_hidden[rnn] != self.hidden_size[rnn]:
                self.base_learner[rnn].invalidate()
            elif self.base_learner[rnn].base_learner is not None:
                self.base_learner[rnn].base_learner.set_save_column_freq(
                    self.save_column_freq, self.drift_delay
                )

    def initialize_callback(self, eval_cl_, eval_preq_):
        """Register the continual and prequential evaluators used by callbacks."""
        self.eval_cl = eval_cl_
        self.eval_preq = eval_preq_

    @staticmethod
    def create_hat():
        """Create a Hoeffding adaptive tree classifier."""
        return tree.HoeffdingAdaptiveTreeClassifier(
            grace_period=100,
            delta=1e-5,
            leaf_prediction="nb",
            nb_threshold=10,
        )

    def create_hat_ta(self):
        """Create a Hoeffding adaptive tree augmented with past labels."""
        return TemporallyAugmentedClassifier(
            base_learner=self.create_hat(),
            num_old_labels=self.ta_order,
        )

    @staticmethod
    def create_arf():
        """Create an adaptive random forest classifier."""
        return forest.ARFClassifier(leaf_prediction="nb")

    @staticmethod
    def create_arf_no_adwin():
        """Create an adaptive random forest with drift and warning detectors disabled."""
        return forest.ARFClassifier(
            leaf_prediction="nb", drift_detector=None, warning_detector=None
        )

    def create_arf_ta(self):
        """Create an adaptive random forest augmented with past labels."""
        return TemporallyAugmentedClassifier(
            base_learner=self.create_arf(),
            num_old_labels=self.ta_order,
        )

    def create_arf_ta_no_adwin(self):
        """Create a label-augmented random forest with drift and warning detectors disabled."""
        return TemporallyAugmentedClassifier(
            base_learner=self.create_arf_no_adwin(),
            num_old_labels=self.ta_order,
        )

    def _create_cpnn(self, rnn, quantize=False, checkpoints=True):
        rnn = self._resolve_rnn(rnn)
        column = cGRULinear if rnn == "gru" else cLSTMLinear
        return cPNN(
            column_class=column,
            device=self.device,
            seq_len=self.seq_len,
            acpnn=True,
            qcpnn=quantize,
            batch_size=self.batch_size,
            save_column_freq=self.save_column_freq if checkpoints else None,
            drift_delay=self.drift_delay,
            input_size=self.num_features,
            output_size=self.output_size,
            hidden_size=self.hidden_size[rnn],
        )

    def create_qcpnn_clstm(self):
        """Create a quantized LSTM cPNN without periodic rollback snapshots."""
        return self._create_cpnn("lstm", quantize=True, checkpoints=False)

    def create_acpnn_clstm(self):
        """Create an active LSTM cPNN without periodic rollback snapshots."""
        return self._create_cpnn("lstm", checkpoints=False)

    def create_cpnn_for_dynamic(self, rnn=None):
        """Create an active cPNN with the selected recurrent architecture and rollback settings."""
        return self._create_cpnn(rnn)

    def create_cpnn_clstm_for_dynamic(self):
        """Create the LSTM base learner with the configured rollback settings."""
        return self.create_cpnn_for_dynamic("lstm")

    def create_cpnn_cgru_for_dynamic(self):
        """Create the GRU base learner with the configured rollback settings."""
        return self.create_cpnn_for_dynamic("gru")

    def create_base_cpnn(self, rnn=None):
        """Return an independent copy of the selected shared base learner."""
        return self.base_learner[self._resolve_rnn(rnn)].get_cpnn()

    def create_dynamic_cpnn(self, rnn=None, name=None):
        """Create DYNcPNN from the shared base learner for the selected RNN."""
        rnn = self._resolve_rnn(rnn)
        return DynamicCPNN(
            [self.base_learner[rnn].get_base_learner()],
            ensemble_batches=self.ensemble_batches[rnn],
            selection_batches=self.dyncpnn_selection_batches[rnn],
            name=f"DYNcPNN_{rnn}" if name is None else name,
        )

    def _magic_parameters(self, rnn, default_name, name=None):
        rnn = self._resolve_rnn(rnn)
        return dict(
            name=f"{default_name}_{rnn}" if name is None else name,
            device=self.device,
            seq_len=self.seq_len,
            input_size=self.num_features,
            train_verbose=False,
            batch_size=self.batch_size,
            hidden_size=self.hidden_size[rnn],
            hidden_mult=self.hidden_mult[rnn],
            ensemble_batches=self.ensemble_batches[rnn],
            selection_batches=self.selection_batches[rnn],
            save_ensemble_masks=self.save_ensemble_masks,
            ensemble_th=self.ensemble_th[rnn],
            base_learner_weights=self.base_learner[rnn].get_base_learner(),
            checkpoint_freq=self.save_column_freq,
            drift_delay=self.drift_delay,
            output_size=self.output_size,
        )

    def create_magic_net(self, rnn=None, name=None):
        """Create multi-head MAGIC Net with capped sigmoid masks."""
        return MagicNet(
            threshold_fn="sigmoid", multi_head=True,
            **self._magic_parameters(rnn, "MAGIC_Net", name),
        )

    def create_magic_net_no_ignore(self, rnn=None, name=None):
        """Create multi-head MAGIC Net with the Ignore candidate disabled."""
        return MagicNet(
            threshold_fn="sigmoid", multi_head=True, ignore_option=False,
            **self._magic_parameters(rnn, "MAGIC_Net_no_ignore", name),
        )

    def create_random_magic_net(self, rnn=None, name=None):
        """Create MAGIC with learned masks over the fixed shared random backbone."""
        return RandomMagicNet(
            threshold_fn="sigmoid",
            **self._magic_parameters(rnn, "Random_MAGIC_Net", name),
        )

    def create_magic_net_no_expand(self, rnn=None, name=None):
        """Create multi-head MAGIC Net with recurrent expansion disabled."""
        return MagicNet(
            threshold_fn="sigmoid", multi_head=True, expand_option=False,
            **self._magic_parameters(rnn, "MAGIC_Net_no_expand", name),
        )

    def create_multihead_crnn_frozen(self, rnn=None, name=None):
        """Create the mask-free ablation that freezes previously learned recurrent parameters on adaptation."""
        return MultiHeadCrnn(
            freeze_backbone=True,
            **self._magic_parameters(rnn, "MultiHeadCRNN_frozen", name),
        )

    def create_multihead_crnn_learnable(self, rnn=None, name=None):
        """Create the mask-free ablation with a continually trainable recurrent backbone."""
        return MultiHeadCrnn(
            freeze_backbone=False,
            **self._magic_parameters(rnn, "MultiHeadCRNN_learnable", name),
        )

    def create_magic_net_binary(self, rnn=None, name=None):
        """Create multi-head MAGIC Net with binary masks."""
        return MagicNet(
            threshold_fn="binarizer", multi_head=True,
            **self._magic_parameters(rnn, "MAGIC_Net_binary", name),
        )

    def create_magic_net_single_head(self, rnn=None, name=None):
        """Create MAGIC Net with a shared classifier and capped sigmoid masks."""
        return MagicNet(
            threshold_fn="sigmoid", multi_head=False,
            **self._magic_parameters(rnn, "MAGIC_Net_sh", name),
        )

    def create_magic_net_binary_single_head(self, rnn=None, name=None):
        """Create single-head MAGIC Net with binary recurrent and classifier masks."""
        return MagicNet(
            threshold_fn="binarizer", multi_head=False,
            **self._magic_parameters(rnn, "MAGIC_Net_binary_sh", name),
        )

    def create_learners(self, rnn_methods, stream_methods=()):
        """Return learner configurations with lazily bound factories.

        Pass registered recurrent method names in rnn_methods and stream
        baseline names in stream_methods. Each recurrent method is registered
        once per enabled architecture with its RNN suffix. Each stream baseline
        is registered once. Unknown or duplicate names raise ValueError.
        """
        rnn_factories = {
            "cRNN": (self.create_base_cpnn, dict(cpnn=True, drift=False)),
            "cPNN": (self.create_base_cpnn, dict(cpnn=True, drift=True)),
            "MAGIC_Net": (self.create_magic_net, dict(magic=True, drift=True)),
            "Random_MAGIC_Net": (self.create_random_magic_net, dict(magic=True, drift=True)),
            "MAGIC_Net_sh": (self.create_magic_net_single_head, dict(magic=True, drift=True)),
            "MAGIC_Net_binary": (self.create_magic_net_binary, dict(magic=True, drift=True)),
            "MAGIC_Net_binary_sh": (self.create_magic_net_binary_single_head, dict(magic=True, drift=True)),
            "MAGIC_Net_no_ignore": (self.create_magic_net_no_ignore, dict(magic=True, drift=True)),
            "MAGIC_Net_no_expand": (self.create_magic_net_no_expand, dict(magic=True, drift=True)),
            "MultiHeadCRNN_frozen": (self.create_multihead_crnn_frozen, dict(magic=True, drift=True)),
            "MultiHeadCRNN_learnable": (self.create_multihead_crnn_learnable, dict(magic=True, drift=True)),
            "DYNcPNN": (self.create_dynamic_cpnn, dict(dyn_cpnn=True)),
        }
        stream_factories = {
            "ARF": (self.create_arf, False),
            "ARF_TA": (self.create_arf_ta, True),
            "HAT": (self.create_hat, False),
            "HAT_TA": (self.create_hat_ta, True),
        }
        if len(set(rnn_methods)) != len(rnn_methods) or len(set(stream_methods)) != len(stream_methods):
            raise ValueError("Learner names must not be duplicated")
        if set(rnn_methods) - rnn_factories.keys() or set(stream_methods) - stream_factories.keys():
            raise ValueError("Unknown learner name")
        learners = [
            LearnerConfig(name, model=stream_factories[name][0], numeric=False, drift=False,
                          temp_dep=stream_factories[name][1])
            for name in stream_methods
        ]
        for rnn in self.base_rnn:
            for name in rnn_methods:
                factory, flags = rnn_factories[name]
                learners.append(LearnerConfig(f"{name}_{rnn}", model=partial(factory, rnn=rnn), **flags))
        if not learners:
            raise ValueError("Select at least one learner")
        return learners

    def prepare_base_learners(self, root, dataset, load=True, save=True):
        """Load or save initial column weights in <root>/<rnn>/<dataset>.pt.

        Archives contain CPU tensors and architecture/dimension metadata only.
        Loading constructs a fresh learner with the current training settings;
        optimizers, metrics, buffers and counters are never restored. When load
        is True, every requested archive must exist or FileNotFoundError is raised.
        New prototypes are initialized only when load is False. Legacy pickle
        files are ignored.
        save writes new initializations atomically and leaves loaded files intact.
        """
        if load:
            for rnn in self.base_rnn:
                filename = os.path.join(root, rnn, f"{dataset}.pt")
                if not os.path.isfile(filename):
                    raise FileNotFoundError(
                        f"UPLOAD_BASE_LEARNER=True requires an existing weights file: {filename}. "
                        "Prepare the base learners first or set UPLOAD_BASE_LEARNER=False."
                    )
        for rnn in self.base_rnn:
            filename = os.path.join(root, rnn, f"{dataset}.pt")
            metadata = dict(
                rnn=rnn, input_size=int(self.num_features),
                hidden_size=int(self.hidden_size[rnn]), output_size=int(self.output_size),
                seq_len=int(self.seq_len), batch_size=int(self.batch_size),
            )
            if load:
                archive = torch.load(filename, map_location="cpu", weights_only=True)
                if (
                    not isinstance(archive, dict)
                    or archive.get("metadata") != metadata
                    or "state_dict" not in archive
                ):
                    raise ValueError(f"Saved {rnn.upper()} weights do not match the configured architecture and dimensions: {filename}")
                self.base_learner[rnn].set_base_learner(archive["state_dict"])
                print(f"{rnn.upper()} base learner loaded.")
            else:
                self.base_learner[rnn].reset_base_learner()
                print(f"{rnn.upper()} base learner initialized.")
            if save and not load:
                os.makedirs(os.path.dirname(filename), exist_ok=True)
                column = self.base_learner[rnn].base_learner.columns.columns[0]
                archive = {
                    "metadata": metadata,
                    "state_dict": {
                        key: value.detach().cpu().clone()
                        for key, value in column.state_dict().items()
                    },
                }
                with NamedTemporaryFile(dir=os.path.dirname(filename), delete=False) as stream:
                    try:
                        torch.save(archive, stream)
                        stream.close()
                        os.replace(stream.name, filename)
                    finally:
                        if os.path.exists(stream.name):
                            os.unlink(stream.name)

    def callback_func_cl(self, **kwargs):
        """Request continual-learning evaluation for the requested iteration range."""
        if "iteration" in kwargs:
            iteration = kwargs["iteration"]
        else:
            iteration = None
        if iteration is None:
            iterations = (0, self.iterations)
        else:
            iterations = (iteration, iteration + 1)
        self.eval_cl.evaluate(iterations)

    @staticmethod
    def callback_func_federated(**kwargs):
        """Save federated cPNN task IDs and column performance to a pickle file."""
        if "suffix" in kwargs:
            iteration = kwargs["suffix"]
        else:
            iteration = None
        if iteration is None:
            iteration = 1
        selection = {}
        models = kwargs["models"]
        for model in models:
            if "F-cPNN" in model:
                selection[model] = {
                    "columns_task_ids": [
                        models[model].ensemble[i].task_ids
                        for i in range(len(models[model].ensemble))
                    ],
                    "federated_task_dict": models[model].task_dict,
                    "columns_perf": [
                        {
                            task: perf.get()
                            for task, perf in zip(m.task_ids, m.columns_perf)
                        }
                        for m in models[model].ensemble
                    ],
                }
        with open(os.path.join(kwargs["path"], f"task_ids{iteration}.pkl"), "wb") as f:
            pickle.dump(selection, f)

    def create_iter_csv(self):
        """Return a CSV stream of feature dictionaries and target labels."""
        return stream.iter_csv(
            str(self.path) + ".csv", converters=self.converters, target="target"
        )

    def create_drift_detector(self):
        """Build the dataset-specific Sentinel and its internal evaluator."""
        path = self.path.lower()
        if "future" in path:
            if "air_quality" in path:
                return Sentinel(
                    ADWIN(delta=self.delta, clock=1),
                    training_data_points=-1,
                    evaluator=self.create_arf_no_adwin(),
                )
            if "weather" in path:
                return Sentinel(
                    ADWIN(delta=self.delta, clock=1),
                    training_data_points=50 * 128,
                    evaluator=self.create_arf_no_adwin(),
                )
            if "energy" in path:
                return Sentinel(
                    ADWIN(delta=self.delta, clock=1),
                    training_data_points=50 * 128,
                    evaluator=self.create_arf_no_adwin(),
                )
        # not future
        if "air_quality" in path:
            return Sentinel(
                ADWIN(delta=self.delta, clock=1),
                training_data_points=-1,
                evaluator=self.create_arf_no_adwin(),
            )
        if "weather" in path:
            return Sentinel(
                ADWIN(delta=self.delta, clock=1),
                training_data_points=50 * 128,
                evaluator=self.create_arf_ta_features_no_adwin(),
            )
        if "energy" in path:
            return Sentinel(
                ADWIN(delta=self.delta, clock=1),
                training_data_points=50 * 128,
                evaluator=self.create_arf_ta_features_no_adwin(),
            )
        if "sine" in path:
            return Sentinel(
                ADWIN(delta=self.delta, clock=1),
                training_data_points=50 * 128,
                evaluator=self.create_arf_no_adwin(),
            )
        # else
        return Sentinel(
            ADWIN(delta=self.delta, clock=1),
            training_data_points=50 * 128,
            evaluator=self.create_arf_no_adwin(),
        )

    @staticmethod
    def create_hat():
        """Create a Hoeffding adaptive tree classifier."""
        return tree.HoeffdingAdaptiveTreeClassifier(
            grace_period=100,
            delta=1e-5,
            leaf_prediction="nb",
            nb_threshold=10,
        )

    def create_hat_ta(self):
        """Create a Hoeffding adaptive tree augmented with past labels."""
        return TemporallyAugmentedClassifier(
            base_learner=self.create_hat(),
            num_old_labels=self.ta_order,
        )

    @staticmethod
    def create_arf():
        """Create an adaptive random forest classifier."""
        return forest.ARFClassifier(leaf_prediction="nb")

    @staticmethod
    def create_arf_no_adwin():
        """Create an adaptive random forest with drift and warning detectors disabled."""
        return forest.ARFClassifier(
            leaf_prediction="nb", drift_detector=None, warning_detector=None
        )

    def create_arf_ta(self):
        """Create an adaptive random forest augmented with past labels."""
        return TemporallyAugmentedClassifier(
            base_learner=self.create_arf(),
            num_old_labels=self.ta_order,
        )

    def create_arf_ta_no_adwin(self):
        """Create a label-augmented random forest with drift and warning detectors disabled."""
        return TemporallyAugmentedClassifier(
            base_learner=self.create_arf_no_adwin(),
            num_old_labels=self.ta_order,
        )

    def create_arf_ta_features(self):
        """Create an adaptive random forest augmented with past feature vectors."""
        return TemporallyAugmentedFeaturesClassifier(
            base_learner=self.create_arf(), ta_order=self.ta_order
        )

    def create_arf_ta_features_no_adwin(self):
        """Create a feature-augmented random forest with drift and warning detectors disabled."""
        return TemporallyAugmentedFeaturesClassifier(
            base_learner=self.create_arf_no_adwin(), ta_order=self.ta_order
        )


class BaseLearner:
    """Cache a shared base learner and supply independent copies to experiments."""
    def __init__(self, learner_func):
        """Register the factory used to initialize or rebuild the cached learner."""
        self.learner_func = learner_func
        self.base_learner = None

    def get_base_learner(self):
        """Return a fresh learner with the prototype's weights and clean training state."""
        if self.base_learner is None:
            self.reset_base_learner()
        return self._new_learner(self.base_learner.columns.columns[0].state_dict())

    def _new_learner(self, state_dict):
        # Rebuilding discarded random weights must not consume the experiment RNG.
        with torch.random.fork_rng(devices=[]):
            model = self.learner_func()
        model.columns.columns[0].load_state_dict(state_dict, strict=True)
        return model

    def get_cpnn(self):
        """Return an independent copy of the cached cPNN."""
        return self.get_base_learner()

    def reset_base_learner(self):
        """Replace the cached prototype with a fresh learner from the factory."""
        self.base_learner = self.learner_func()

    def invalidate(self):
        """Discard the cached prototype so the next request rebuilds it."""
        self.base_learner = None

    def set_base_learner(self, state_dict):
        """Cache a fresh prototype initialized from recurrent and linear weights."""
        self.base_learner = self._new_learner(state_dict)
