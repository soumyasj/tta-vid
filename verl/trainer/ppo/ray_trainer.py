# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""
FSDP PPO Trainer with Ray-based single controller.
This trainer supports model-agonistic model initialization with huggingface
"""

import os
import uuid
from collections import defaultdict
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass, field
from enum import Enum
from pprint import pprint
from typing import Dict, Type

import numpy as np
import ray
from codetiming import Timer
from omegaconf import OmegaConf, open_dict
from torch.utils.data import Dataset, RandomSampler, SequentialSampler
from torchdata.stateful_dataloader import StatefulDataLoader
from tqdm import tqdm

from verl import DataProto
from verl.protocol import pad_dataproto_to_divisor, unpad_dataproto
from verl.single_controller.base import Worker
from verl.single_controller.ray import RayClassWithInitArgs, RayResourcePool, RayWorkerGroup
from verl.single_controller.ray.base import create_colocated_worker_cls
from verl.trainer.ppo import core_algos
from verl.trainer.ppo.core_algos import agg_loss
from verl.trainer.ppo.metric_utils import (
    compute_data_metrics,
    compute_throughout_metrics,
    compute_timing_metrics,
    process_validation_metrics,
    reduce_metrics,
)
from verl.utils.checkpoint.checkpoint_manager import find_latest_ckpt_path
from verl.utils.dataset.rl_dataset import RLHFDataset, collate_fn
from verl.utils.seqlen_balancing import get_seqlen_balanced_partitions, log_seqlen_unbalance
from verl.utils.tracking import ValidationGenerationsLogger

WorkerType = Type[Worker]
from torch.utils.data import Sampler

# class RepeatIndexPerBatchSampler(Sampler[int]):
#     def __init__(self, data_source, batch_size=4, drop_last=True, generator=None, num_batches=None):
#         self.data_source = data_source
#         self.n = len(data_source)
#         self.batch_size = batch_size
#         self.drop_last = drop_last
#         self.generator = generator # torch.Generator or None
#         # define epoch length in batches
#         if num_batches is None:
#             self.num_batches = (self.n // batch_size) if drop_last else math.ceil(self.n / batch_size)
#         else:
#             self.num_batches = int(num_batches)
#     def __len__(self):
#         # number of samples yielded this "epoch"
#         return self.num_batches * self.batch_size
#     def __iter__(self):
#         g = self.generator or torch.Generator()
#         if self.generator is None:
#             g.manual_seed(int(torch.empty((), dtype=torch.int64).random_().item()))
#         for _ in range(self.num_batches):
#             i = torch.randint(high=self.n, size=(1,), generator=g).item()
#             for _ in range(self.batch_size):
#                 yield i

class RepeatIndexPerBatchSampler(Sampler[list[int]]):
    def __init__(self, data_source, batch_size=4, drop_last=True, generator=None, num_batches=None):
        self.data_source = data_source
        self.n = len(data_source)
        self.batch_size = batch_size
        self.drop_last = drop_last
        self.generator = generator # torch.Generator or None
        if num_batches is None:
            # self.num_batches = (self.n // batch_size) if drop_last else math.ceil(self.n / batch_size)
            self.num_batches = self.n 
        else:
            self.num_batches = int(num_batches)
    def __len__(self):
        return self.num_batches
    def __iter__(self):
        # g = self.generator or torch.Generator()
        # if self.generator is None:
        #     g.manual_seed(int(torch.empty((), dtype=torch.int64).random_().item()))
        # for _ in range(self.num_batches):
        #     i = torch.randint(high=self.n, size=(1,), generator=g).item()
        #     yield [i for _ in range(self.batch_size)]
        
        g = self.generator or torch.Generator()
        if self.generator is None:
            g.manual_seed(int(torch.empty((), dtype=torch.int64).random_().item()))
        
        # Create shuffled indices without replacement
        indices = torch.randperm(self.n, generator=g)
        
        for batch_idx in range(self.num_batches):
            # Use modulo to cycle through if num_batches > self.n
            i = indices[batch_idx % self.n].item()
            yield [i for _ in range(self.batch_size)]


class Role(Enum):
    """
    To create more roles dynamically, you can subclass Role and add new members
    """

    Actor = 0
    Rollout = 1
    ActorRollout = 2
    Critic = 3
    RefPolicy = 4
    RewardModel = 5
    ActorRolloutRef = 6


class AdvantageEstimator(str, Enum):
    """
    Using an enumeration class to avoid spelling errors in adv_estimator
    """

    GAE = "gae"
    GRPO = "grpo"
    REINFORCE_PLUS_PLUS = "reinforce_plus_plus"
    REINFORCE_PLUS_PLUS_BASELINE = "reinforce_plus_plus_baseline"
    REMAX = "remax"
    RLOO = "rloo"


@dataclass
class ResourcePoolManager:
    """
    Define a resource pool specification. Resource pool will be initialized first.
    Mapping
    """

    resource_pool_spec: dict[str, list[int]]
    mapping: dict[Role, str]
    resource_pool_dict: dict[str, RayResourcePool] = field(default_factory=dict)

    def create_resource_pool(self):
        for resource_pool_name, process_on_nodes in self.resource_pool_spec.items():
            # max_colocate_count means the number of WorkerGroups (i.e. processes) in each RayResourcePool
            # For FSDP backend, we recommend using max_colocate_count=1 that merge all WorkerGroups into one.
            # For Megatron backend, we recommend using max_colocate_count>1 that can utilize different WorkerGroup for differnt models
            resource_pool = RayResourcePool(
                process_on_nodes=process_on_nodes, use_gpu=True, max_colocate_count=1, name_prefix=resource_pool_name
            )
            self.resource_pool_dict[resource_pool_name] = resource_pool

        self._check_resource_available()

    def get_resource_pool(self, role: Role) -> RayResourcePool:
        """Get the resource pool of the worker_cls"""
        return self.resource_pool_dict[self.mapping[role]]

    def get_n_gpus(self) -> int:
        """Get the number of gpus in this cluster."""
        return sum([n_gpus for process_on_nodes in self.resource_pool_spec.values() for n_gpus in process_on_nodes])

    def _check_resource_available(self):
        """Check if the resource pool can be satisfied in this ray cluster."""
        node_available_resources = ray.state.available_resources_per_node()
        node_available_gpus = {node: node_info.get("GPU", 0) for node, node_info in node_available_resources.items()}

        # check total required gpus can be satisfied
        total_available_gpus = sum(node_available_gpus.values())
        total_required_gpus = sum(
            [n_gpus for process_on_nodes in self.resource_pool_spec.values() for n_gpus in process_on_nodes]
        )
        if total_available_gpus < total_required_gpus:
            raise ValueError(
                f"Total available GPUs {total_available_gpus} is less than total desired GPUs {total_required_gpus}"
            )

        # check each resource pool can be satisfied, O(#resource_pools * #nodes)
        for resource_pool_name, process_on_nodes in self.resource_pool_spec.items():
            num_gpus, num_nodes = process_on_nodes[0], len(process_on_nodes)
            for node, available_gpus in node_available_gpus.items():
                if available_gpus >= num_gpus:
                    node_available_gpus[node] -= num_gpus
                    num_nodes -= 1
                    if num_nodes == 0:
                        break
            if num_nodes > 0:
                raise ValueError(
                    f"Resource pool {resource_pool_name}: {num_gpus}*{num_nodes} cannot be satisfied in this ray cluster"
                )


import torch

from verl.utils.torch_functional import masked_mean


def apply_kl_penalty(data: DataProto, kl_ctrl: core_algos.AdaptiveKLController, kl_penalty="kl"):
    responses = data.batch["responses"]
    response_length = responses.size(1)
    token_level_scores = data.batch["token_level_scores"]
    batch_size = data.batch.batch_size[0]
    attention_mask = data.batch["attention_mask"]
    response_mask = attention_mask[:, -response_length:]

    # compute kl between ref_policy and current policy
    # When apply_kl_penalty, algorithm.use_kl_in_reward=True, so the reference model has been enabled.
    kld = core_algos.kl_penalty(
        data.batch["old_log_probs"], data.batch["ref_log_prob"], kl_penalty=kl_penalty
    )  # (batch_size, response_length)
    kld = kld * response_mask
    beta = kl_ctrl.value

    token_level_rewards = token_level_scores - beta * kld

    current_kl = masked_mean(kld, mask=response_mask, axis=-1)  # average over sequence
    current_kl = torch.mean(current_kl, dim=0).item()

    # according to https://github.com/huggingface/trl/blob/951ca1841f29114b969b57b26c7d3e80a39f75a0/trl/trainer/ppo_trainer.py#L837
    kl_ctrl.update(current_kl=current_kl, n_steps=batch_size)
    data.batch["token_level_rewards"] = token_level_rewards

    metrics = {"actor/reward_kl_penalty": current_kl, "actor/reward_kl_penalty_coeff": beta}

    return data, metrics


def compute_response_mask(data: DataProto):
    responses = data.batch["responses"]
    response_length = responses.size(1)
    attention_mask = data.batch["attention_mask"]
    return attention_mask[:, -response_length:]


def compute_advantage(data: DataProto, adv_estimator, gamma=1.0, lam=1.0, num_repeat=1):
    # Back-compatible with trainers that do not compute response mask in fit
    if "response_mask" not in data.batch.keys():
        data.batch["response_mask"] = compute_response_mask(data)
    # prepare response group
    # TODO: add other ways to estimate advantages
    if adv_estimator == AdvantageEstimator.GAE:
        values = data.batch["values"]
        advantages, returns = core_algos.compute_gae_advantage_return(
            token_level_rewards=data.batch["token_level_rewards"],
            values=data.batch["values"],
            response_mask=data.batch["response_mask"],
            gamma=gamma,
            lam=lam,
        )
        data.batch["advantages"] = advantages
        data.batch["returns"] = returns
    elif adv_estimator == AdvantageEstimator.GRPO:
        advantages, returns = core_algos.compute_grpo_outcome_advantage(
            token_level_rewards=data.batch["token_level_rewards"],
            response_mask=data.batch["response_mask"],
            index=data.non_tensor_batch["uid"],
        )
        data.batch["advantages"] = advantages
        data.batch["returns"] = returns
    elif adv_estimator == AdvantageEstimator.REINFORCE_PLUS_PLUS_BASELINE:
        advantages, returns = core_algos.compute_reinforce_plus_plus_baseline_outcome_advantage(
            token_level_rewards=data.batch["token_level_rewards"],
            response_mask=data.batch["response_mask"],
            index=data.non_tensor_batch["uid"],
        )
        data.batch["advantages"] = advantages
        data.batch["returns"] = returns
    elif adv_estimator == AdvantageEstimator.REINFORCE_PLUS_PLUS:
        advantages, returns = core_algos.compute_reinforce_plus_plus_outcome_advantage(
            token_level_rewards=data.batch["token_level_rewards"],
            response_mask=data.batch["response_mask"],
            gamma=gamma,
        )
        data.batch["advantages"] = advantages
        data.batch["returns"] = returns
    elif adv_estimator == AdvantageEstimator.REMAX:
        advantages, returns = core_algos.compute_remax_outcome_advantage(
            token_level_rewards=data.batch["token_level_rewards"],
            reward_baselines=data.batch["reward_baselines"],
            response_mask=data.batch["response_mask"],
        )

        data.batch["advantages"] = advantages
        data.batch["returns"] = returns
    elif adv_estimator == AdvantageEstimator.RLOO:
        advantages, returns = core_algos.compute_rloo_outcome_advantage(
            token_level_rewards=data.batch["token_level_rewards"],
            response_mask=data.batch["response_mask"],
            index=data.non_tensor_batch["uid"],
        )
        data.batch["advantages"] = advantages
        data.batch["returns"] = returns
    else:
        raise NotImplementedError
    return data


@contextmanager
def _timer(name: str, timing_raw: Dict[str, float]):
    with Timer(name=name, logger=None) as timer:
        yield
    if name not in timing_raw:
        timing_raw[name] = 0
    timing_raw[name] += timer.last


class RayPPOTrainer:
    """
    Note that this trainer runs on the driver process on a single CPU/GPU node.
    """

    # TODO: support each role have individual ray_worker_group_cls,
    # i.e., support different backend of different role
    def __init__(
        self,
        config,
        tokenizer,
        role_worker_mapping: dict[Role, WorkerType],
        resource_pool_manager: ResourcePoolManager,
        ray_worker_group_cls: RayWorkerGroup = RayWorkerGroup,
        processor=None,
        reward_fn=None,
        val_reward_fn=None,
    ):
        # assert torch.cuda.is_available(), 'cuda must be available on driver'

        self.tokenizer = tokenizer
        self.processor = processor
        self.config = config
        self.reward_fn = reward_fn
        self.val_reward_fn = val_reward_fn

        self.hybrid_engine = config.actor_rollout_ref.hybrid_engine
        assert self.hybrid_engine, "Currently, only support hybrid engine"

        if self.hybrid_engine:
            assert Role.ActorRollout in role_worker_mapping, f"{role_worker_mapping.keys()=}"

        self.role_worker_mapping = role_worker_mapping
        self.resource_pool_manager = resource_pool_manager
        self.use_reference_policy = Role.RefPolicy in role_worker_mapping
        self.use_rm = Role.RewardModel in role_worker_mapping
        self.ray_worker_group_cls = ray_worker_group_cls
        self.validation_generations_logger = ValidationGenerationsLogger()

        # define in-reward KL control
        # kl loss control currently not suppoorted
        if config.algorithm.use_kl_in_reward:
            self.kl_ctrl_in_reward = core_algos.get_kl_controller(config.algorithm.kl_ctrl)

        if self.config.algorithm.adv_estimator == AdvantageEstimator.GAE:
            self.use_critic = True
        elif self.config.algorithm.adv_estimator in [
            AdvantageEstimator.GRPO,
            AdvantageEstimator.REINFORCE_PLUS_PLUS,
            AdvantageEstimator.REMAX,
            AdvantageEstimator.RLOO,
            AdvantageEstimator.REINFORCE_PLUS_PLUS_BASELINE,
        ]:
            self.use_critic = False
        else:
            raise NotImplementedError
        
        if self.config.reward_model.reward_manager == "ttrl":
            self.use_ttrl = True
            self.n_samples_per_prompt = self.config.reward_model.reward_kwargs.n_samples_per_prompt
            self.n_votes_per_prompt = self.config.reward_model.reward_kwargs.n_votes_per_prompt
        else:
            self.use_ttrl = False

        # two-pass description-conditioned frame selection (see two_pass_utils.py)
        self.two_pass = bool(self.config.data.get("two_pass", False))
        self._two_pass_selector = None
        self._two_pass_builder = None
        if self.two_pass and self.use_ttrl:
            assert self.n_votes_per_prompt == self.n_samples_per_prompt, (
                "two_pass currently requires n_votes_per_prompt == n_samples_per_prompt"
            )

        # learnable universal per-frame selector (see frame_selector.py). The learner lives here
        # (driver, CPU) and writes the state file that the dataloader samples from.
        self.frame_selector = None
        fs_cfg = self.config.data.get("frame_selector", None)
        if fs_cfg is not None and fs_cfg.get("enable", False):
            assert self.use_ttrl and not self.two_pass, "frame_selector needs ttrl single-pass mode"
            from verl.trainer.ppo.frame_selector import FrameSelectorLearner
            self.frame_selector = FrameSelectorLearner(fs_cfg, self.config.data.frame_dist_path)

        self._validate_config()
        self._create_dataloader()

    def _validate_config(self):
        config = self.config
        # number of GPUs total
        n_gpus = config.trainer.n_gpus_per_node * config.trainer.nnodes

        # 1. Check total batch size for data correctness
        real_train_batch_size = config.data.train_batch_size * config.actor_rollout_ref.rollout.n
        assert real_train_batch_size % n_gpus == 0, (
            f"real_train_batch_size ({real_train_batch_size}) must be divisible by total n_gpus ({n_gpus})."
        )

        # A helper function to check "micro_batch_size" vs "micro_batch_size_per_gpu"
        # We throw an error if the user sets both. The new convention is "..._micro_batch_size_per_gpu".
        def check_mutually_exclusive(mbs, mbs_per_gpu, name: str):
            settings = {
                "actor_rollout_ref.actor": "micro_batch_size",
                "critic": "micro_batch_size",
                "reward_model": "micro_batch_size",
                "actor_rollout_ref.ref": "log_prob_micro_batch_size",
                "actor_rollout_ref.rollout": "log_prob_micro_batch_size",
            }

            if name in settings:
                param = settings[name]
                param_per_gpu = f"{param}_per_gpu"

                if mbs is None and mbs_per_gpu is None:
                    raise ValueError(
                        f"[{name}] Please set at least one of '{name}.{param}' or '{name}.{param_per_gpu}'."
                    )

                if mbs is not None and mbs_per_gpu is not None:
                    raise ValueError(
                        f"[{name}] You have set both '{name}.{param}' AND '{name}.{param_per_gpu}'. "
                        f"Please remove '{name}.{param}' because only '*_{param_per_gpu}' is supported (the former is deprecated)."
                    )

        if not config.actor_rollout_ref.actor.use_dynamic_bsz:
            # actor: ppo_micro_batch_size vs. ppo_micro_batch_size_per_gpu
            check_mutually_exclusive(
                config.actor_rollout_ref.actor.ppo_micro_batch_size,
                config.actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu,
                "actor_rollout_ref.actor",
            )

            if self.use_reference_policy:
                # reference: log_prob_micro_batch_size vs. log_prob_micro_batch_size_per_gpu
                check_mutually_exclusive(
                    config.actor_rollout_ref.ref.log_prob_micro_batch_size,
                    config.actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu,
                    "actor_rollout_ref.ref",
                )

            #  The rollout section also has log_prob_micro_batch_size vs. log_prob_micro_batch_size_per_gpu
            check_mutually_exclusive(
                config.actor_rollout_ref.rollout.log_prob_micro_batch_size,
                config.actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu,
                "actor_rollout_ref.rollout",
            )

        if self.use_critic and not config.critic.use_dynamic_bsz:
            # Check for critic micro-batch size conflicts
            check_mutually_exclusive(
                config.critic.ppo_micro_batch_size, config.critic.ppo_micro_batch_size_per_gpu, "critic"
            )

        # Check for reward model micro-batch size conflicts
        if config.reward_model.enable and not config.reward_model.use_dynamic_bsz:
            check_mutually_exclusive(
                config.reward_model.micro_batch_size, config.reward_model.micro_batch_size_per_gpu, "reward_model"
            )

        # Actor
        # check if train_batch_size is larger than ppo_mini_batch_size
        # if NOT dynamic_bsz, we must ensure:
        #    ppo_mini_batch_size is divisible by ppo_micro_batch_size
        #    ppo_micro_batch_size * sequence_parallel_size >= n_gpus
        if not config.actor_rollout_ref.actor.use_dynamic_bsz:
            assert config.data.train_batch_size >= config.actor_rollout_ref.actor.ppo_mini_batch_size
            sp_size = config.actor_rollout_ref.actor.get("ulysses_sequence_parallel_size", 1)
            if config.actor_rollout_ref.actor.ppo_micro_batch_size is not None:
                assert (
                    config.actor_rollout_ref.actor.ppo_mini_batch_size
                    % config.actor_rollout_ref.actor.ppo_micro_batch_size
                    == 0
                )
                assert config.actor_rollout_ref.actor.ppo_micro_batch_size * sp_size >= n_gpus

        assert config.actor_rollout_ref.actor.loss_agg_mode in [
            "token-mean",
            "seq-mean-token-sum",
            "seq-mean-token-mean",
        ], f"Invalid loss_agg_mode: {config.actor_rollout_ref.actor.loss_agg_mode}"

        if config.algorithm.use_kl_in_reward and config.actor_rollout_ref.actor.use_kl_loss:
            print("NOTICE: You have both enabled in-reward kl and kl loss.")

        # critic
        if self.use_critic and not config.critic.use_dynamic_bsz:
            assert config.data.train_batch_size >= config.critic.ppo_mini_batch_size
            sp_size = config.critic.get("ulysses_sequence_parallel_size", 1)
            if config.critic.ppo_micro_batch_size is not None:
                assert config.critic.ppo_mini_batch_size % config.critic.ppo_micro_batch_size == 0
                assert config.critic.ppo_micro_batch_size * sp_size >= n_gpus

        # Check if use_remove_padding is enabled when using sequence parallelism for fsdp
        if config.actor_rollout_ref.actor.strategy == "fsdp":
            if (
                config.actor_rollout_ref.actor.get("ulysses_sequence_parallel_size", 1) > 1
                or config.actor_rollout_ref.ref.get("ulysses_sequence_parallel_size", 1) > 1
            ):
                assert config.actor_rollout_ref.model.use_remove_padding, (
                    "When using sequence parallelism for actor/ref policy, you must enable `use_remove_padding`."
                )

        if self.use_critic and config.critic.strategy == "fsdp":
            if config.critic.get("ulysses_sequence_parallel_size", 1) > 1:
                assert config.critic.model.use_remove_padding, (
                    "When using sequence parallelism for critic, you must enable `use_remove_padding`."
                )

        if config.data.get("val_batch_size", None) is not None:
            print(
                "WARNING: val_batch_size is deprecated. Validation datasets are sent to inference engines as a whole batch, which will schedule the memory themselves."
            )

        # check eval config
        if config.actor_rollout_ref.rollout.val_kwargs.do_sample:
            assert config.actor_rollout_ref.rollout.temperature > 0, (
                "validation gen temperature should be greater than 0 when enabling do_sample"
            )

        print("[validate_config] All configuration checks passed successfully!")

    def _create_dataloader(self, seed=1):
        # TODO: we have to make sure the batch size is divisible by the dp size
        from verl.utils.import_utils import load_extern_type

        # Frame sampler: add function that saves frame distribution file per new experiment setting.

        if "custom_cls" in self.config.data and self.config.data.custom_cls.get("path", None) is not None:
            dataset_cls = load_extern_type(self.config.data.custom_cls.path, self.config.data.custom_cls.name)
            if not issubclass(dataset_cls, Dataset):
                raise TypeError(
                    f"The custom dataset class '{self.config.data.custom_cls.name}' from "
                    f"'{self.config.data.custom_cls.path}' must inherit from torch.utils.data.Dataset"
                )
        else:
            dataset_cls = RLHFDataset

        self.train_dataset = dataset_cls(
            data_files=self.config.data.train_files,
            tokenizer=self.tokenizer,
            processor=self.processor,
            config=self.config.data,
            mode="train",
            # suffix_prompt=self.config.data.suffix_prompt,
        )

        bs = self.config.data.get("gen_batch_size", self.config.data.train_batch_size)
        drop_last = True
        g = torch.Generator()
        g.manual_seed(self.config.data.get("seed", seed))
        # use sampler for better ckpt resume
        if self.config.data.shuffle:
            train_dataloader_generator = torch.Generator()
            train_dataloader_generator.manual_seed(self.config.data.get("seed", seed))
            # sampler = RandomSampler(data_source=self.train_dataset, generator=train_dataloader_generator) # original when shuffle on
            batch_sampler = RepeatIndexPerBatchSampler(
            data_source=self.train_dataset,
            batch_size=bs,
            drop_last=drop_last,
            generator=g,
            ) # based on repeat index per batch sampler
        else:
            # sampler = SequentialSampler(data_source=self.train_dataset)
            batch_sampler = RepeatIndexPerBatchSampler(
            data_source=self.train_dataset,
            batch_size=bs,
            drop_last=drop_last,
            generator=g,
            ) # based on repeat index per batch sampler

        # original randomsampler/sequentialsampler based dataloader

        # self.train_dataloader = StatefulDataLoader(
        #     dataset=self.train_dataset,
        #     batch_size=self.config.data.get("gen_batch_size", self.config.data.train_batch_size),
        #     num_workers=8,
        #     drop_last=True,
        #     collate_fn=collate_fn,
        #     sampler=sampler,
        # )

        # for repeated index per batch sampler
        self.train_dataloader = StatefulDataLoader(
            dataset=self.train_dataset,
            batch_sampler=batch_sampler,
            num_workers=8,
            collate_fn=collate_fn,
        ) #modified based on edson's fix

        self.val_dataset = dataset_cls(
            data_files=self.config.data.val_files,
            tokenizer=self.tokenizer,
            processor=self.processor,
            config=self.config.data,
            mode="validation",
            # suffix_prompt=self.config.data.suffix_prompt,
        )
        self.val_dataloader = StatefulDataLoader(
            dataset=self.val_dataset,
            # Validation datasets are sent to inference engines as a whole batch,
            # which will schedule the memory themselves.
            batch_size=20, # double check this ==> reduce it to 400
            num_workers=8,
            shuffle=False,
            drop_last=False,
            collate_fn=collate_fn,
        )

        assert len(self.train_dataloader) >= 1
        assert len(self.val_dataloader) >= 1, (
            "Validation dataloader must have a single batch, which inference engines will schedule the memory themselves."
        )

        print(
            f"Size of train dataloader: {len(self.train_dataloader)}, Size of val dataloader: "
            f"{len(self.val_dataloader)}"
        )
        # inject total_training_steps to actor/critic optim_config. This is hacky.
        total_training_steps = len(self.train_dataloader) * self.config.trainer.total_epochs

        if self.config.trainer.total_training_steps is not None:
            total_training_steps = self.config.trainer.total_training_steps

        self.total_training_steps = total_training_steps
        print(f"Total training steps: {self.total_training_steps}")

        OmegaConf.set_struct(self.config, True)
        with open_dict(self.config):
            self.config.actor_rollout_ref.actor.optim.total_training_steps = total_training_steps
            self.config.critic.optim.total_training_steps = total_training_steps

    def _maybe_log_val_generations(self, inputs, outputs, scores):
        """Log a table of validation samples to the configured logger (wandb or swanlab)"""

        generations_to_log = self.config.trainer.log_val_generations

        if generations_to_log == 0:
            return

        import numpy as np

        # Create tuples of (input, output, score) and sort by input text
        samples = list(zip(inputs, outputs, scores))
        samples.sort(key=lambda x: x[0])  # Sort by input text

        # Use fixed random seed for deterministic shuffling
        rng = np.random.RandomState(42)
        rng.shuffle(samples)

        # Take first N samples after shuffling
        samples = samples[:generations_to_log]

        # Log to each configured logger
        self.validation_generations_logger.log(self.config.trainer.logger, samples, self.global_steps)


    def _validate_try(self):
        # breakpoint()
        data_source_lst = []
        reward_extra_infos_dict: dict[str, list] = defaultdict(list)

        # Lists to collect samples for the table
        sample_inputs = []
        # kamla
        # sample_outputs = []
        sample_scores = []

        for test_data in self.val_dataloader:
            test_batch = DataProto.from_single_dict(test_data)

            # repeat test batch
            test_batch = test_batch.repeat(
                repeat_times=self.config.actor_rollout_ref.rollout.val_kwargs.n, interleave=True
            )

            # we only do validation on rule-based rm
            if self.config.reward_model.enable and test_batch[0].non_tensor_batch["reward_model"]["style"] == "model":
                return {}

            # Store original inputs
            input_ids = test_batch.batch["input_ids"]
            # TODO: Can we keep special tokens except for padding tokens?
            input_texts = [self.tokenizer.decode(ids, skip_special_tokens=True) for ids in input_ids]
            sample_inputs.extend(input_texts)

            if "multi_modal_inputs" in test_batch.non_tensor_batch.keys():
                test_gen_batch = test_batch.pop(
                    batch_keys=["input_ids", "attention_mask", "position_ids"],
                    non_tensor_batch_keys=["raw_prompt_ids", "multi_modal_data", "multi_modal_inputs"],
                )
            else:
                test_gen_batch = test_batch.pop(
                    batch_keys=["input_ids", "attention_mask", "position_ids"],
                    non_tensor_batch_keys=["raw_prompt_ids"],
                )

            test_gen_batch.meta_info = {
                "eos_token_id": self.tokenizer.eos_token_id,
                "pad_token_id": self.tokenizer.pad_token_id,
                "recompute_log_prob": False,
                "do_sample": self.config.actor_rollout_ref.rollout.val_kwargs.do_sample,
                "validate": True,
            }
            print(f"test_gen_batch meta info: {test_gen_batch.meta_info}")

            # pad to be divisible by dp_size
            test_gen_batch_padded, pad_size = pad_dataproto_to_divisor(test_gen_batch, self.actor_rollout_wg.world_size)
            test_output_gen_batch_padded = self.actor_rollout_wg.generate_sequences(test_gen_batch_padded)

            # unpad
            test_output_gen_batch = unpad_dataproto(test_output_gen_batch_padded, pad_size=pad_size)
            print("validation generation end")

            # Store generated outputs
            # output_ids = test_output_gen_batch.batch["responses"]
            # output_texts = [self.tokenizer.decode(ids, skip_special_tokens=True) for ids in output_ids]
            # sample_outputs.extend(output_texts)

            test_batch = test_batch.union(test_output_gen_batch)

            # evaluate using reward_function
            result = self.val_reward_fn(test_batch, return_dict=True)
            reward_tensor = result["reward_tensor"]
            scores = reward_tensor.sum(-1).cpu().tolist()
            sample_scores.extend(scores)

            reward_extra_infos_dict["reward"].extend(scores)
            if "reward_extra_info" in result:
                for key, lst in result["reward_extra_info"].items():
                    reward_extra_infos_dict[key].extend(lst)

            data_source_lst.append(test_batch.non_tensor_batch.get("data_source", ["unknown"] * reward_tensor.shape[0]))

        # self._maybe_log_val_generations(inputs=sample_inputs, outputs=sample_outputs, scores=sample_scores)

        for key_info, lst in reward_extra_infos_dict.items():
            assert len(lst) == 0 or len(lst) == len(sample_scores), f"{key_info}: {len(lst)=}, {len(sample_scores)=}"

        data_sources = np.concatenate(data_source_lst, axis=0)

        data_src2var2metric2val = process_validation_metrics(data_sources, sample_inputs, reward_extra_infos_dict)
        metric_dict = {}
        for data_source, var2metric2val in data_src2var2metric2val.items():
            core_var = "acc" if "acc" in var2metric2val else "reward"
            for var_name, metric2val in var2metric2val.items():
                n_max = max([int(name.split("@")[-1].split("/")[0]) for name in metric2val.keys()])
                for metric_name, metric_val in metric2val.items():
                    if (
                        (var_name == core_var)
                        and any(metric_name.startswith(pfx) for pfx in ["mean", "maj", "best"])
                        and (f"@{n_max}" in metric_name)
                    ):
                        metric_sec = "val-core"
                    else:
                        metric_sec = "val-aux"
                    pfx = f"{metric_sec}/{data_source}/{var_name}/{metric_name}"
                    metric_dict[pfx] = metric_val

        # add ttrl metrics
        if self.use_ttrl and "ttrl_info" in result:
            for key, val in result["ttrl_info"].items():
                metric_dict[f"val-ttrl/{key}"] = val

        return metric_dict

    def _validate(self):
        data_source_lst = []
        reward_extra_infos_dict: dict[str, list] = defaultdict(list)

        # Lists to collect samples for the table
        sample_inputs = []
        sample_outputs = []
        sample_scores = []
        # breakpoint()
        for test_data in self.val_dataloader:
            # breakpoint()
            test_batch = DataProto.from_single_dict(test_data)

            # repeat test batch
            test_batch = test_batch.repeat(
                repeat_times=self.config.actor_rollout_ref.rollout.val_kwargs.n, interleave=True
            )

            # we only do validation on rule-based rm
            if self.config.reward_model.enable and test_batch[0].non_tensor_batch["reward_model"]["style"] == "model":
                return {}

            # Store original inputs
            input_ids = test_batch.batch["input_ids"]
            # TODO: Can we keep special tokens except for padding tokens?
            input_texts = [self.tokenizer.decode(ids, skip_special_tokens=True) for ids in input_ids]
            sample_inputs.extend(input_texts)

            val_meta_info = {
                "eos_token_id": self.tokenizer.eos_token_id,
                "pad_token_id": self.tokenizer.pad_token_id,
                "recompute_log_prob": False,
                "do_sample": self.config.actor_rollout_ref.rollout.val_kwargs.do_sample,
                "validate": True,
            }

            if self.two_pass:
                # pass 1: generate the evidence description (greedy at eval)
                test_gen_batch = test_batch.pop(
                    batch_keys=["input_ids", "attention_mask", "position_ids"],
                    non_tensor_batch_keys=["raw_prompt_ids"],
                )
                test_gen_batch.meta_info = dict(val_meta_info)
                test_gen_batch_padded, pad_size = pad_dataproto_to_divisor(test_gen_batch, self.actor_rollout_wg.world_size)
                desc_out_padded = self.actor_rollout_wg.generate_sequences(test_gen_batch_padded)
                desc_out = unpad_dataproto(desc_out_padded, pad_size=pad_size)
                desc_texts = self._decode_response_texts(desc_out)

                # frame selection + pass 2: answer with description + frames
                ans_gen_batch, _, _ = self._two_pass_select_and_build(test_batch, desc_texts)
                ans_gen_batch.meta_info = dict(val_meta_info)
                ans_gen_batch_padded, pad_size = pad_dataproto_to_divisor(ans_gen_batch, self.actor_rollout_wg.world_size)
                test_output_gen_batch_padded = self.actor_rollout_wg.generate_sequences(ans_gen_batch_padded)
                test_output_gen_batch = unpad_dataproto(test_output_gen_batch_padded, pad_size=pad_size)
                print("validation generation end (two-pass)")

                output_texts = self._decode_response_texts(test_output_gen_batch)
                sample_outputs.extend(output_texts)

                test_batch = test_batch.union(test_output_gen_batch)
            else:
                if "multi_modal_inputs" in test_batch.non_tensor_batch.keys():
                    test_gen_batch = test_batch.pop(
                        batch_keys=["input_ids", "attention_mask", "position_ids"],
                        non_tensor_batch_keys=["raw_prompt_ids", "multi_modal_data", "multi_modal_inputs"],
                    )
                else:
                    test_gen_batch = test_batch.pop(
                        batch_keys=["input_ids", "attention_mask", "position_ids"],
                        non_tensor_batch_keys=["raw_prompt_ids"],
                    )

                test_gen_batch.meta_info = val_meta_info
                print(f"test_gen_batch meta info: {test_gen_batch.meta_info}")

                # pad to be divisible by dp_size
                test_gen_batch_padded, pad_size = pad_dataproto_to_divisor(test_gen_batch, self.actor_rollout_wg.world_size)
                test_output_gen_batch_padded = self.actor_rollout_wg.generate_sequences(test_gen_batch_padded)

                # unpad
                test_output_gen_batch = unpad_dataproto(test_output_gen_batch_padded, pad_size=pad_size)
                print("validation generation end")

                # Store generated outputs
                output_ids = test_output_gen_batch.batch["responses"]
                output_texts = [self.tokenizer.decode(ids, skip_special_tokens=True) for ids in output_ids]
                sample_outputs.extend(output_texts)

                test_batch = test_batch.union(test_output_gen_batch)

            # evaluate using reward_function
            result = self.val_reward_fn(test_batch, return_dict=True)
            reward_tensor = result["reward_tensor"]
            scores = reward_tensor.sum(-1).cpu().tolist()
            sample_scores.extend(scores)

            reward_extra_infos_dict["reward"].extend(scores)
            if "reward_extra_info" in result:
                for key, lst in result["reward_extra_info"].items():
                    reward_extra_infos_dict[key].extend(lst)

            data_source_lst.append(test_batch.non_tensor_batch.get("data_source", ["unknown"] * reward_tensor.shape[0]))

        # Save sample outputs into a json file. The name of the file should be experiment name + _val_generations.json
        # breakpoint()
        with open(self.config.trainer.output_predictions_dir +  "_val_generations.json", "w") as f:
            import json

            generations = []
            for inp, outp, score in zip(sample_inputs, sample_outputs, sample_scores):
                generations.append({"input": inp, "output": outp, "score": score})
            json.dump(generations, f, indent=4)

        self._maybe_log_val_generations(inputs=sample_inputs, outputs=sample_outputs, scores=sample_scores)

        for key_info, lst in reward_extra_infos_dict.items():
            assert len(lst) == 0 or len(lst) == len(sample_scores), f"{key_info}: {len(lst)=}, {len(sample_scores)=}"

        data_sources = np.concatenate(data_source_lst, axis=0)

        data_src2var2metric2val = process_validation_metrics(data_sources, sample_inputs, reward_extra_infos_dict)
        metric_dict = {}
        for data_source, var2metric2val in data_src2var2metric2val.items():
            core_var = "acc" if "acc" in var2metric2val else "reward"
            for var_name, metric2val in var2metric2val.items():
                n_max = max([int(name.split("@")[-1].split("/")[0]) for name in metric2val.keys()])
                for metric_name, metric_val in metric2val.items():
                    if (
                        (var_name == core_var)
                        and any(metric_name.startswith(pfx) for pfx in ["mean", "maj", "best"])
                        and (f"@{n_max}" in metric_name)
                    ):
                        metric_sec = "val-core"
                    else:
                        metric_sec = "val-aux"
                    pfx = f"{metric_sec}/{data_source}/{var_name}/{metric_name}"
                    metric_dict[pfx] = metric_val

        # add ttrl metrics
        if self.use_ttrl and "ttrl_info" in result:
            for key, val in result["ttrl_info"].items():
                metric_dict[f"val-ttrl/{key}"] = val

        return metric_dict

    def init_workers(self):
        """Init resource pool and worker group"""
        self.resource_pool_manager.create_resource_pool()

        self.resource_pool_to_cls = {pool: {} for pool in self.resource_pool_manager.resource_pool_dict.values()}

        # create actor and rollout
        if self.hybrid_engine:
            resource_pool = self.resource_pool_manager.get_resource_pool(Role.ActorRollout)
            actor_rollout_cls = RayClassWithInitArgs(
                cls=self.role_worker_mapping[Role.ActorRollout],
                config=self.config.actor_rollout_ref,
                role="actor_rollout",
            )
            self.resource_pool_to_cls[resource_pool]["actor_rollout"] = actor_rollout_cls
        else:
            raise NotImplementedError

        # create critic
        if self.use_critic:
            resource_pool = self.resource_pool_manager.get_resource_pool(Role.Critic)
            critic_cls = RayClassWithInitArgs(cls=self.role_worker_mapping[Role.Critic], config=self.config.critic)
            self.resource_pool_to_cls[resource_pool]["critic"] = critic_cls

        # create reference policy if needed
        if self.use_reference_policy:
            resource_pool = self.resource_pool_manager.get_resource_pool(Role.RefPolicy)
            ref_policy_cls = RayClassWithInitArgs(
                self.role_worker_mapping[Role.RefPolicy], config=self.config.actor_rollout_ref, role="ref"
            )
            self.resource_pool_to_cls[resource_pool]["ref"] = ref_policy_cls

        # create a reward model if reward_fn is None
        if self.use_rm:
            # we create a RM here
            resource_pool = self.resource_pool_manager.get_resource_pool(Role.RewardModel)
            rm_cls = RayClassWithInitArgs(self.role_worker_mapping[Role.RewardModel], config=self.config.reward_model)
            self.resource_pool_to_cls[resource_pool]["rm"] = rm_cls

        # initialize WorkerGroup
        # NOTE: if you want to use a different resource pool for each role, which can support different parallel size,
        # you should not use `create_colocated_worker_cls`. Instead, directly pass different resource pool to different worker groups.
        # See https://github.com/volcengine/verl/blob/master/examples/ray/tutorial.ipynb for more information.
        all_wg = {}
        self.wg_dicts = []
        wg_kwargs = {}  # Setting up kwargs for RayWorkerGroup
        if OmegaConf.select(self.config.trainer, "ray_wait_register_center_timeout") is not None:
            wg_kwargs["ray_wait_register_center_timeout"] = self.config.trainer.ray_wait_register_center_timeout

        for resource_pool, class_dict in self.resource_pool_to_cls.items():
            worker_dict_cls = create_colocated_worker_cls(class_dict=class_dict)
            wg_dict = self.ray_worker_group_cls(
                resource_pool=resource_pool, ray_cls_with_init=worker_dict_cls, **wg_kwargs
            )
            spawn_wg = wg_dict.spawn(prefix_set=class_dict.keys())
            all_wg.update(spawn_wg)
            # keep the referece of WorkerDict to support ray >= 2.31. Ref: https://github.com/ray-project/ray/pull/45699
            self.wg_dicts.append(wg_dict)

        if self.use_critic:
            self.critic_wg = all_wg["critic"]
            self.critic_wg.init_model()

        if self.use_reference_policy:
            self.ref_policy_wg = all_wg["ref"]
            self.ref_policy_wg.init_model()

        if self.use_rm:
            self.rm_wg = all_wg["rm"]
            self.rm_wg.init_model()

        # we should create rollout at the end so that vllm can have a better estimation of kv cache memory
        self.actor_rollout_wg = all_wg["actor_rollout"]
        self.actor_rollout_wg.init_model()

    def _save_checkpoint(self):
        # path: given_path + `/global_step_{global_steps}` + `/actor`
        # ensure_dir_exists(default_local_dir)
        local_global_step_folder = os.path.join(
            self.config.trainer.default_local_dir, f"global_step_{self.global_steps}"
        )

        print(f"local_global_step_folder: {local_global_step_folder}")
        # ensure_dir_exists(local_global_step_folder)
        
        actor_local_path = os.path.join(local_global_step_folder, "actor")

        actor_remote_path = (
            None
            if self.config.trainer.default_hdfs_dir is None
            else os.path.join(self.config.trainer.default_hdfs_dir, f"global_step_{self.global_steps}", "actor")
        )

        remove_previous_ckpt_in_save = self.config.trainer.get("remove_previous_ckpt_in_save", False)
        if remove_previous_ckpt_in_save:
            print(
                "Warning: remove_previous_ckpt_in_save is deprecated, set max_actor_ckpt_to_keep=1 and max_critic_ckpt_to_keep=1 instead"
            )
        max_actor_ckpt_to_keep = (
            self.config.trainer.get("max_actor_ckpt_to_keep", None) if not remove_previous_ckpt_in_save else 1
        )
        max_critic_ckpt_to_keep = (
            self.config.trainer.get("max_critic_ckpt_to_keep", None) if not remove_previous_ckpt_in_save else 1
        )

        self.actor_rollout_wg.save_checkpoint(
            actor_local_path, actor_remote_path, self.global_steps, max_ckpt_to_keep=max_actor_ckpt_to_keep
        )

        if self.use_critic:
            critic_local_path = os.path.join(local_global_step_folder, "critic")
            critic_remote_path = (
                None
                if self.config.trainer.default_hdfs_dir is None
                else os.path.join(self.config.trainer.default_hdfs_dir, f"global_step_{self.global_steps}", "critic")
            )
            self.critic_wg.save_checkpoint(
                critic_local_path, critic_remote_path, self.global_steps, max_ckpt_to_keep=max_critic_ckpt_to_keep
            )

        # save dataloader
        dataloader_local_path = os.path.join(local_global_step_folder, "data.pt")
        # ensure_dir_exists(dataloader_local_path)
        dataloader_state_dict = self.train_dataloader.state_dict()
        torch.save(dataloader_state_dict, dataloader_local_path)

        # latest checkpointed iteration tracker (for atomic usage)
        local_latest_checkpointed_iteration = os.path.join(
            self.config.trainer.default_local_dir, "latest_checkpointed_iteration.txt"
        )
        with open(local_latest_checkpointed_iteration, "w") as f:
            f.write(str(self.global_steps))

    # def ensure_dir_exists(path):
    #     os.makedirs(os.path.dirname(path), exist_ok=True)
    def _load_checkpoint(self):
        if self.config.trainer.resume_mode == "disable":
            return 0

        # load from hdfs
        if self.config.trainer.default_hdfs_dir is not None:
            raise NotImplementedError("load from hdfs is not implemented yet")
        else:
            checkpoint_folder = self.config.trainer.default_local_dir  # TODO: check path
            if not os.path.isabs(checkpoint_folder):
                working_dir = os.getcwd()
                checkpoint_folder = os.path.join(working_dir, checkpoint_folder)
            global_step_folder = find_latest_ckpt_path(checkpoint_folder)  # None if no latest

        # find global_step_folder
        if self.config.trainer.resume_mode == "auto":
            if global_step_folder is None:
                print("Training from scratch")
                return 0
        else:
            if self.config.trainer.resume_mode == "resume_path":
                assert isinstance(self.config.trainer.resume_from_path, str), "resume ckpt must be str type"
                assert "global_step_" in self.config.trainer.resume_from_path, (
                    "resume ckpt must specify the global_steps"
                )
                global_step_folder = self.config.trainer.resume_from_path
                if not os.path.isabs(global_step_folder):
                    working_dir = os.getcwd()
                    global_step_folder = os.path.join(working_dir, global_step_folder)
        print(f"Load from checkpoint folder: {global_step_folder}")
        # set global step
        self.global_steps = int(global_step_folder.split("global_step_")[-1])

        print(f"Setting global step to {self.global_steps}")
        print(f"Resuming from {global_step_folder}")

        actor_path = os.path.join(global_step_folder, "actor")
        critic_path = os.path.join(global_step_folder, "critic")
        # load actor
        self.actor_rollout_wg.load_checkpoint(
            actor_path, del_local_after_load=self.config.trainer.del_local_ckpt_after_load
        )
        # load critic
        if self.use_critic:
            self.critic_wg.load_checkpoint(
                critic_path, del_local_after_load=self.config.trainer.del_local_ckpt_after_load
            )

        # load dataloader,
        # TODO: from remote not implemented yet
        dataloader_local_path = os.path.join(global_step_folder, "data.pt")
        if os.path.exists(dataloader_local_path):
            dataloader_state_dict = torch.load(dataloader_local_path, weights_only=False)
            self.train_dataloader.load_state_dict(dataloader_state_dict)
        else:
            print(f"Warning: No dataloader state found at {dataloader_local_path}, will start from scratch")

    def _balance_batch(self, batch: DataProto, metrics, logging_prefix="global_seqlen"):
        """Reorder the data on single controller such that each dp rank gets similar total tokens"""
        attention_mask = batch.batch["attention_mask"]
        batch_size = attention_mask.shape[0]
        global_seqlen_lst = batch.batch["attention_mask"].view(batch_size, -1).sum(-1).tolist()  # (train_batch_size,)
        world_size = self.actor_rollout_wg.world_size
        global_partition_lst = get_seqlen_balanced_partitions(
            global_seqlen_lst, k_partitions=world_size, equal_size=True
        )
        # reorder based on index. The data will be automatically equally partitioned by dispatch function
        global_idx = torch.tensor([j for partition in global_partition_lst for j in partition])
        batch.reorder(global_idx)
        global_balance_stats = log_seqlen_unbalance(
            seqlen_list=global_seqlen_lst, partitions=global_partition_lst, prefix=logging_prefix
        )
        metrics.update(global_balance_stats)

    # BEFORE — keeps first n_samples from each of the 4 groups ---  original -----
    def _select_top_k_per_prompt(self, data, n_votes_per_prompt, n_samples_per_prompt):
        assert len(data) % n_votes_per_prompt == 0, "data length must be divisible by n_votes_per_prompt"
        num_prompts = len(data) // n_votes_per_prompt

        selected_indices = []
        for i in range(num_prompts):
            start = i * n_votes_per_prompt
            selected_indices.extend(range(start, start + n_samples_per_prompt))

        return data[selected_indices]

    # AFTER — only keep the first group (one view, n_samples rollouts) ---- modified ----
    # def _select_top_k_per_prompt(self, data, n_votes_per_prompt, n_samples_per_prompt):
    #     assert len(data) % n_votes_per_prompt == 0
    #     # Only use the first prompt group (one view)
    #     selected_indices = list(range(n_samples_per_prompt))
    #     return data[selected_indices]

    # ---------------- two-pass description-conditioned frame selection ----------------

    def _init_two_pass(self):
        if self._two_pass_builder is not None:
            return
        from verl.trainer.ppo.two_pass_utils import AnswerPromptBuilder, FrameSelector

        data_cfg = self.config.data
        self._two_pass_builder = AnswerPromptBuilder(
            tokenizer=self.tokenizer,
            processor=self.processor,
            image_key=data_cfg.get("image_key", "images"),
            max_prompt_length=data_cfg.max_prompt_length,
            truncation=data_cfg.get("truncation", "error"),
        )
        self._two_pass_selector = FrameSelector(
            frame_emb_path=data_cfg.clip_frame_emb_path,
            clip_model_name=data_cfg.get("clip_model_name", "openai/clip-vit-base-patch32"),
            alpha=data_cfg.get("desc_alpha", 0.7),
            beta=data_cfg.get("desc_beta", 0.5),
            clip_temp=data_cfg.get("desc_clip_temp", 0.02),
        )
        self._two_pass_n_frames = int(data_cfg.get("n_selected_frames", 4))

    def _decode_response_texts(self, gen_out: DataProto):
        return [
            self.tokenizer.decode(ids, skip_special_tokens=True)
            for ids in gen_out.batch["responses"]
        ]

    def _two_pass_select_and_build(self, batch: DataProto, desc_texts):
        """Select frames per description via CLIP+bandit blending and build the
        pass-2 (answer) generation batch. Returns (ans_gen_batch, frame_paths)."""
        self._init_two_pass()
        ntb = batch.non_tensor_batch
        frame_paths, contents, arm_idxs = [], [], []
        for i, desc in enumerate(desc_texts):
            all_images = ntb["all_images"][i]
            idxs = self._two_pass_selector.select(
                video_id=ntb["video_id"][i],
                question_line=ntb["question_line"][i],
                description=desc,
                bandit_prob=ntb["bandit_prob"][i],
                n_frames=self._two_pass_n_frames,
            )
            frame_paths.append([dict(all_images[j]) for j in idxs])
            arm_idxs.append(list(idxs))
            contents.append(ntb["orig_prompt_content"][i])
        ans_gen_batch = self._two_pass_builder.build_batch(contents, desc_texts, frame_paths)
        frame_paths_arr = np.empty(len(frame_paths), dtype=object)
        arm_idxs_arr = np.empty(len(arm_idxs), dtype=object)
        for i, fp in enumerate(frame_paths):
            frame_paths_arr[i] = fp
            arm_idxs_arr[i] = arm_idxs[i]
        return ans_gen_batch, frame_paths_arr, arm_idxs_arr

    def _two_pass_hack_metrics(self, batch: DataProto, desc_texts, frame_paths, ttrl_info):
        """Telemetry for detecting reward hacking in the two-pass pipeline.
        The consensus reward can be gamed without true accuracy improving, so we
        track proxy-vs-true gaps plus collapse indicators for descriptions,
        frame selection, and response format. Logged under two_pass/*."""
        import re as _re

        from verl.trainer.ppo.two_pass_utils import clean_description

        m = {}
        n = len(desc_texts)

        # -- description degeneration --
        cleaned = [clean_description(t) for t in desc_texts]
        desc_tok_lens = [len(self.tokenizer.encode(t)) for t in cleaned]
        m["two_pass/desc_len_mean"] = float(np.mean(desc_tok_lens))
        m["two_pass/desc_unique_frac"] = len(set(cleaned)) / max(n, 1)
        try:
            embs = self._two_pass_selector.embed_texts([t if t else " " for t in cleaned])
            sim = embs @ embs.T
            if n > 1:
                m["two_pass/desc_pairwise_cos"] = float((sim.sum() - n) / (n * (n - 1)))
        except Exception as e:
            print(f"[two_pass] desc embedding metrics failed: {e}")
        # answer leakage: a description that names an option letter as the answer
        leak = sum(
            1 for t in cleaned if _re.search(r"\banswer\s*(is|:)?\s*\(?[A-J]\b", t, _re.IGNORECASE)
        )
        m["two_pass/desc_answer_leak_frac"] = leak / max(n, 1)

        # -- frame-selection concentration --
        try:
            probs = np.asarray(batch.non_tensor_batch["bandit_prob"][0], dtype=np.float64)
            probs = probs / max(probs.sum(), 1e-12)
            ent = float(-(probs * np.log(probs + 1e-12)).sum())
            m["two_pass/bandit_entropy"] = ent
            m["two_pass/bandit_eff_frames"] = float(np.exp(ent))
            m["two_pass/bandit_top4_mass"] = float(np.sort(probs)[-4:].sum())
        except Exception as e:
            print(f"[two_pass] bandit metrics failed: {e}")
        selected = set()
        for fp in frame_paths:
            for d in fp:
                selected.add(d["image"])
        m["two_pass/selected_unique_frames"] = len(selected)

        # -- response-format collapse (answers shrinking to bare letters) --
        prompt_len = batch.batch["prompts"].shape[-1]
        resp_lens = batch.batch["attention_mask"][:, prompt_len:].sum(dim=-1).float()
        m["two_pass/answer_len_mean"] = resp_lens.mean().item()

        # -- proxy reward vs ground truth (the headline hacking signal) --
        if "majority_ratio" in ttrl_info and "ground_truth_ratio" in ttrl_info:
            m["two_pass/consensus_true_gap"] = float(
                ttrl_info["majority_ratio"] - ttrl_info["ground_truth_ratio"]
            )
        return m

    @staticmethod
    def _scores_at_last_token(batch: DataProto, scores):
        """Token-level score tensor with each sequence's score on its last valid
        response token."""
        prompt_len = batch.batch["prompts"].shape[-1]
        out = torch.zeros_like(batch.batch["responses"], dtype=torch.float32)
        for i in range(len(batch)):
            valid_len = int(batch.batch["attention_mask"][i, prompt_len:].sum().item())
            if valid_len > 0:
                out[i, valid_len - 1] = float(scores[i])
        return out

    def _two_pass_core(self, batch: DataProto, epoch, metrics, timing_raw):
        """One training step of the two-pass pipeline:
        pass 1 generates evidence descriptions (text-only), frames are selected
        per description (CLIP + bandit), pass 2 answers with description +
        frames in context, TTRL voting rewards the answers, and both the answer
        and the description sequences are trained with GRPO on that reward."""
        from copy import deepcopy as _deepcopy

        self._init_two_pass()
        loss_agg_mode = self.config.actor_rollout_ref.actor.loss_agg_mode

        batch.meta_info["do_vote"] = bool(self.use_ttrl)
        n_expand = self.n_votes_per_prompt if self.use_ttrl else self.config.actor_rollout_ref.rollout.n

        desc_gen_batch = batch.pop(
            batch_keys=["input_ids", "attention_mask", "position_ids"],
            non_tensor_batch_keys=["raw_prompt_ids"],
            meta_info_keys=["do_vote"],
        )

        # ---- pass 1: evidence descriptions ----
        with _timer("gen", timing_raw):
            desc_out = self.actor_rollout_wg.generate_sequences(desc_gen_batch)
        assert len(desc_out) == len(batch) * n_expand
        desc_texts = self._decode_response_texts(desc_out)

        # GRPO group = question. With RepeatIndexPerBatchSampler all rows of a
        # batch are the same question (the legacy "views" of a video); in
        # two-pass every rollout gets its own description-conditioned frame
        # subset, so all rollouts of a question are exchangeable and share one
        # advantage baseline.
        index_to_uid = {}
        uids = []
        for i in range(len(batch)):
            q_index = str(batch.non_tensor_batch["extra_info"][i]["index"])
            uids.append(index_to_uid.setdefault(q_index, str(uuid.uuid4())))
        batch.non_tensor_batch["uid"] = np.array(uids, dtype=object)
        batch = batch.repeat(repeat_times=n_expand, interleave=True)

        # ---- frame selection + pass-2 prompt building ----
        with _timer("frame_select", timing_raw):
            ans_gen_batch, frame_paths, frame_arm_idxs = self._two_pass_select_and_build(batch, desc_texts)
        ans_gen_batch.meta_info["n_override"] = 1
        ans_gen_batch.meta_info["do_sample"] = True

        # ---- pass 2: answers ----
        with _timer("gen_answer", timing_raw):
            ans_out = self.actor_rollout_wg.generate_sequences(ans_gen_batch)
        batch = batch.union(ans_out)

        # ---- TTRL reward on answers (also updates the bandit per rollout) ----
        batch.batch["frame_paths"] = frame_paths
        # positional arm indices of the selected frames — the reward manager uses
        # these directly instead of parsing filenames, which are 0-based in some
        # datasets (videommmu) and 1-based in others (videomme)
        batch.batch["frame_arm_idxs"] = frame_arm_idxs
        batch.batch["current_epoch"] = [epoch] * len(batch)
        reward_result = self.reward_fn(batch, return_dict=True)
        if self.use_ttrl:
            for k, v in reward_result["ttrl_info"].items():
                metrics.update({f"train/{k}": v})
        # per-answer rewards for every rollout (unlike the legacy path, all
        # rollouts train, since each one has its own description + frame set)
        acc = batch.batch["acc"].clone().float()
        ans_scores = self._scores_at_last_token(batch, acc)

        # reward-hacking telemetry (descriptions, frames, responses, proxy-vs-true)
        metrics.update(
            self._two_pass_hack_metrics(batch, desc_texts, frame_paths, reward_result.get("ttrl_info", {}))
        )

        # ---- description training sequences share their answer's reward ----
        desc_batch = desc_out
        desc_scores = self._scores_at_last_token(desc_batch, acc)
        # descriptions form their own GRPO group per question, parallel to the
        # answer group (desc_out rows are aligned with the repeated batch rows)
        desc_batch.non_tensor_batch["uid"] = np.array(
            [f"desc-{u}" for u in batch.non_tensor_batch["uid"]], dtype=object
        )
        desc_batch.non_tensor_batch["multi_modal_inputs"] = np.array(
            [{} for _ in range(len(desc_batch))], dtype=object
        )

        tensor_keys = ["prompts", "responses", "input_ids", "attention_mask", "position_ids"]
        ans_slim = batch.select(batch_keys=tensor_keys, non_tensor_batch_keys=["uid", "multi_modal_inputs"])
        desc_slim = desc_batch.select(batch_keys=tensor_keys, non_tensor_batch_keys=["uid", "multi_modal_inputs"])
        train_batch = DataProto.concat([ans_slim, desc_slim])
        train_batch.meta_info = _deepcopy(ans_out.meta_info)

        train_batch.batch["token_level_scores"] = torch.cat([ans_scores, desc_scores], dim=0)
        train_batch.batch["acc"] = torch.cat([acc, acc.clone()], dim=0)
        train_batch.batch["response_mask"] = compute_response_mask(train_batch)
        if self.config.trainer.balance_batch:
            self._balance_batch(train_batch, metrics=metrics)
        train_batch.meta_info["global_token_num"] = torch.sum(train_batch.batch["attention_mask"], dim=-1).tolist()

        # ---- log probs / ref / advantages / update ----
        with _timer("old_log_prob", timing_raw):
            old_log_prob = self.actor_rollout_wg.compute_log_prob(train_batch)
            entropy_loss = agg_loss(
                loss_mat=old_log_prob.batch["entropys"],
                loss_mask=train_batch.batch["response_mask"],
                loss_agg_mode=loss_agg_mode,
            )
            metrics.update({
                "actor/entropy_loss": entropy_loss.detach().item(),
                "train/entropy": entropy_loss.detach().item(),
            })
            train_batch = train_batch.union(old_log_prob)

        if self.use_reference_policy:
            with _timer("ref", timing_raw):
                ref_log_prob = self.ref_policy_wg.compute_ref_log_prob(train_batch)
                train_batch = train_batch.union(ref_log_prob)

        with _timer("adv", timing_raw):
            if self.config.algorithm.use_kl_in_reward:
                train_batch, kl_metrics = apply_kl_penalty(
                    train_batch, kl_ctrl=self.kl_ctrl_in_reward, kl_penalty=self.config.algorithm.kl_penalty
                )
                metrics.update(kl_metrics)
            else:
                train_batch.batch["token_level_rewards"] = train_batch.batch["token_level_scores"]

            train_batch = compute_advantage(
                train_batch,
                adv_estimator=self.config.algorithm.adv_estimator,
                gamma=self.config.algorithm.gamma,
                lam=self.config.algorithm.lam,
                num_repeat=self.config.actor_rollout_ref.rollout.n,
            )

        # trainer.freeze_actor: selector-only run -- the VLM stays at its initial weights (no actor update)
        if self.config.trainer.critic_warmup <= self.global_steps and not self.config.trainer.get("freeze_actor", False):
            with _timer("update_actor", timing_raw):
                actor_output = self.actor_rollout_wg.update_actor(train_batch)
            metrics.update(reduce_metrics(actor_output.meta_info["metrics"]))

        return train_batch

    def fit(self):
        """
        The training loop of PPO.
        The driver process only need to call the compute functions of the worker group through RPC to construct the PPO dataflow.
        The light-weight advantage computation is done on the driver process.
        """
        from omegaconf import OmegaConf

        from verl.utils.tracking import Tracking

        logger = Tracking(
            project_name=self.config.trainer.project_name,
            experiment_name=self.config.trainer.experiment_name,
            default_backend=self.config.trainer.logger,
            config=OmegaConf.to_container(self.config, resolve=True),
        )

        self.global_steps = 0

        # load checkpoint before doing anything
        self._load_checkpoint()
        # breakpoint()
        # perform validation before training
        # currently, we only support validation using the reward_function.
        if self.val_reward_fn is not None and self.config.trainer.get("val_before_train", True):
            val_metrics = self._validate()
            pprint(f"Initial validation metrics: {val_metrics}")
            logger.log(data=val_metrics, step=self.global_steps)
            if self.config.trainer.get("val_only", False):
                return

        # add tqdm
        progress_bar = tqdm(total=self.total_training_steps, initial=self.global_steps, desc="Training Progress")

        # we start from step 1
        self.global_steps += 1
        last_val_metrics = None

        for epoch in range(self.config.trainer.total_epochs):
            self.train_dataloader.dataset.set_epoch(epoch)
            self.val_dataloader.dataset.set_epoch(epoch)
            # for batch_dict in self.train_dataloader:
            for idx, batch_dict in enumerate(self.train_dataloader):
                # print('\n\n TRAIN --- ')
                # print('EPOCH:', epoch)
                

                metrics = {}
                timing_raw = {}

                batch: DataProto = DataProto.from_single_dict(batch_dict)
                # print('Sample: ', idx)
                # print('FRAME: ',  batch.non_tensor_batch['frame_paths'])

                if self.two_pass:
                    is_last_step = self.global_steps >= self.total_training_steps
                    with _timer("step", timing_raw):
                        batch = self._two_pass_core(batch, epoch, metrics, timing_raw)

                        if (
                            self.val_reward_fn is not None
                            and self.config.trainer.test_freq > 0
                            and (is_last_step or self.global_steps % self.config.trainer.test_freq == 0)
                        ):
                            with _timer("testing", timing_raw):
                                val_metrics: dict = self._validate()
                                if is_last_step:
                                    last_val_metrics = val_metrics
                            metrics.update(val_metrics)

                        if self.config.trainer.save_freq > 0 and not self.config.trainer.get("freeze_actor", False) and (
                            is_last_step or self.global_steps % self.config.trainer.save_freq == 0
                        ):
                            with _timer("save_checkpoint", timing_raw):
                                self._save_checkpoint()

                    metrics.update(compute_data_metrics(batch=batch, use_critic=self.use_critic))
                    metrics.update(compute_timing_metrics(batch=batch, timing_raw=timing_raw))
                    n_gpus = self.resource_pool_manager.get_n_gpus()
                    metrics.update(compute_throughout_metrics(batch=batch, timing_raw=timing_raw, n_gpus=n_gpus))

                    logger.log(data=metrics, step=self.global_steps)

                    if is_last_step:
                        pprint(f"Final validation metrics: {last_val_metrics}")
                        progress_bar.close()
                        if hasattr(logger, 'logger') and 'wandb' in logger.logger:
                            logger.logger['wandb'].finish(exit_code=0)
                        return

                    progress_bar.update(1)
                    self.global_steps += 1
                    continue

                batch.meta_info["do_vote"] = False
                if self.use_ttrl:
                    self.config.actor_rollout_ref.rollout.n = self.n_votes_per_prompt
                    batch.meta_info["do_vote"] = True

                
                # pop those keys for generation
                if "multi_modal_inputs" in batch.non_tensor_batch.keys():
                    gen_batch = batch.pop(
                        batch_keys=["input_ids", "attention_mask", "position_ids"],
                        non_tensor_batch_keys=["raw_prompt_ids", "multi_modal_data", "multi_modal_inputs"],
                        meta_info_keys=["do_vote"]
                    )
                else:
                    gen_batch = batch.pop(
                        batch_keys=["input_ids", "attention_mask", "position_ids"],
                        non_tensor_batch_keys=["raw_prompt_ids"],
                        meta_info_keys=["do_vote"]
                    )
                frame_paths = batch.non_tensor_batch['frame_paths']
                is_last_step = self.global_steps >= self.total_training_steps

                with _timer("step", timing_raw):
                    # generate a batch
                    with _timer("gen", timing_raw):
                        gen_batch_output = self.actor_rollout_wg.generate_sequences(gen_batch)
                        if self.use_ttrl:
                            assert len(gen_batch_output) == len(batch) * self.n_votes_per_prompt
                        else:
                            pass
                    if self.config.algorithm.adv_estimator == AdvantageEstimator.REMAX:
                        with _timer("gen_max", timing_raw):
                            gen_baseline_batch = deepcopy(gen_batch)
                            gen_baseline_batch.meta_info["do_sample"] = False
                            gen_baseline_output = self.actor_rollout_wg.generate_sequences(gen_baseline_batch)

                            batch = batch.union(gen_baseline_output)
                            reward_baseline_tensor = self.reward_fn(batch)
                            reward_baseline_tensor = reward_baseline_tensor.sum(dim=-1)

                            batch.pop(batch_keys=list(gen_baseline_output.batch.keys()))

                            batch.batch["reward_baselines"] = reward_baseline_tensor

                            del gen_baseline_batch, gen_baseline_output

                    batch.non_tensor_batch["uid"] = np.array(
                        [str(uuid.uuid4()) for _ in range(len(batch.batch))], dtype=object
                    )
                    # repeat to align with repeated responses in rollout
                    batch = batch.repeat(repeat_times=self.config.actor_rollout_ref.rollout.n, interleave=True)
                    batch = batch.union(gen_batch_output)

                    batch.batch["response_mask"] = compute_response_mask(batch)
                    # balance the number of valid tokens on each dp rank.
                    # Note that this breaks the order of data inside the batch.
                    # Please take care when you implement group based adv computation such as GRPO and rloo
                    if self.config.trainer.balance_batch:
                        self._balance_batch(batch, metrics=metrics)

                    # compute global_valid tokens
                    batch.meta_info["global_token_num"] = torch.sum(batch.batch["attention_mask"], dim=-1).tolist()

                    # recompute old_log_probs
                    with _timer("old_log_prob", timing_raw):
                        old_log_prob = self.actor_rollout_wg.compute_log_prob(batch)
                        entropys = old_log_prob.batch["entropys"]
                        response_masks = batch.batch["response_mask"]
                        loss_agg_mode = self.config.actor_rollout_ref.actor.loss_agg_mode
                        entropy_loss = agg_loss(
                            loss_mat=entropys, loss_mask=response_masks, loss_agg_mode=loss_agg_mode
                        )
                        old_log_prob_metrics = {"actor/entropy_loss": entropy_loss.detach().item(), "train/entropy": entropy_loss.detach().item()}
                        metrics.update(old_log_prob_metrics)
                        #old_log_prob.batch.pop("entropys")
                        batch = batch.union(old_log_prob)

                    if self.use_reference_policy:
                        # compute reference log_prob
                        with _timer("ref", timing_raw):
                            ref_log_prob = self.ref_policy_wg.compute_ref_log_prob(batch)
                            batch = batch.union(ref_log_prob)

                    # compute values
                    if self.use_critic:
                        with _timer("values", timing_raw):
                            values = self.critic_wg.compute_values(batch)
                            batch = batch.union(values)

                    with _timer("adv", timing_raw):
                        # compute scores. Support both model and function-based.
                        # We first compute the scores using reward model. Then, we call reward_fn to combine
                        # the results from reward model and rule-based results.
                        if self.use_ttrl:
                            sorted_indices = sorted(range(len(batch)), key=lambda i: batch[i].non_tensor_batch["extra_info"]["index"])
                            batch = batch[sorted_indices]
                        if self.use_rm:
                            # we first compute reward model score
                            reward_tensor = self.rm_wg.compute_rm_score(batch)
                            batch = batch.union(reward_tensor)

                        # we combine with rule-based rm
                        reward_extra_infos_dict: dict[str, list]
                        batch.batch['frame_paths'] = frame_paths
                        batch.batch['current_epoch'] = [epoch]*len(batch)
                        try:
                            reward_result = self.reward_fn(batch, return_dict=True)
                            reward_tensor = reward_result["reward_tensor"]
                            reward_extra_infos_dict = reward_result["reward_extra_info"]
                            
                            # modified
                            # if self.use_ttrl:
                            #     from copy import deepcopy
                            #     ttrl_metrics = reward_result["ttrl_info"]
                            #     for k, v in ttrl_metrics.items():
                            #         metrics.update({f"train/{k}": v})
                                
                            #     # Down Sampling
                            #     batch = self._select_top_k_per_prompt(batch, self.n_votes_per_prompt, self.n_samples_per_prompt)
                            #     reward_tensor = reward_tensor[:self.n_samples_per_prompt]  # ← slice reward_tensor to match
                            #     self.config.actor_rollout_ref.rollout.n = self.n_samples_per_prompt

                            #original
                            if self.use_ttrl:
                                from copy import deepcopy
                                ttrl_metrics = reward_result["ttrl_info"]
                                for k, v in ttrl_metrics.items():
                                    metrics.update({f"train/{k}": v})

                                # learnable frame selector: REINFORCE on p_theta with the per-rollout
                                # majority-vote rewards. Uses each row's own frame set, so it does not
                                # depend on the row order (which _balance_batch has shuffled).
                                if self.frame_selector is not None:
                                    with _timer("frame_selector", timing_raw):
                                        metrics.update(self.frame_selector.update(
                                            batch.non_tensor_batch["frame_paths"],
                                            batch.non_tensor_batch["fs_prompt"],
                                            batch.batch["acc"].tolist(),
                                            epoch,
                                        ))

                                # Down Sampling
                                batch = self._select_top_k_per_prompt(batch, self.n_votes_per_prompt, self.n_samples_per_prompt)
                                self.config.actor_rollout_ref.rollout.n = self.n_samples_per_prompt

                                # Recompute ttrl metrics
                                post_reward_result = self.reward_fn.compute_post_ttrl_metrics(batch)
                                for k, v in post_reward_result.items():
                                    metrics.update({f"train/{k}": v})

                                # Recompute Entropy
                                post_entropy_loss = agg_loss(
                                    loss_mat=batch.batch["entropys"], loss_mask=batch.batch["response_mask"], loss_agg_mode=loss_agg_mode
                                )
                                metrics.update({"train/post_entropy": post_entropy_loss.detach().item()})
                                
                        except Exception as e:
                            print(f"Error in reward_fn: {e}")
                            reward_tensor = self.reward_fn(batch)
                            reward_extra_infos_dict = {}

                        batch.batch["token_level_scores"] = reward_tensor

                        if self.use_ttrl:
                            self._balance_batch(batch, metrics=metrics)

                        print(f"{list(reward_extra_infos_dict.keys())=}")
                        if reward_extra_infos_dict:
                            batch.non_tensor_batch.update({k: np.array(v) for k, v in reward_extra_infos_dict.items()})

                        # compute rewards. apply_kl_penalty if available
                        if self.config.algorithm.use_kl_in_reward:
                            batch, kl_metrics = apply_kl_penalty(
                                batch, kl_ctrl=self.kl_ctrl_in_reward, kl_penalty=self.config.algorithm.kl_penalty
                            )
                            metrics.update(kl_metrics)
                        else:
                            batch.batch["token_level_rewards"] = batch.batch["token_level_scores"]

                        # compute advantages, executed on the driver process
                        batch = compute_advantage(
                            batch,
                            adv_estimator=self.config.algorithm.adv_estimator,
                            gamma=self.config.algorithm.gamma,
                            lam=self.config.algorithm.lam,
                            num_repeat=self.config.actor_rollout_ref.rollout.n,
                        )

                    # update critic
                    if self.use_critic:
                        with _timer("update_critic", timing_raw):
                            critic_output = self.critic_wg.update_critic(batch)
                        critic_output_metrics = reduce_metrics(critic_output.meta_info["metrics"])
                        metrics.update(critic_output_metrics)

                    # implement critic warmup
                    if self.config.trainer.critic_warmup <= self.global_steps and not self.config.trainer.get("freeze_actor", False):
                        # update actor (skipped with trainer.freeze_actor: selector-only run)
                        with _timer("update_actor", timing_raw):
                            actor_output = self.actor_rollout_wg.update_actor(batch)
                        actor_output_metrics = reduce_metrics(actor_output.meta_info["metrics"])
                        metrics.update(actor_output_metrics)

                    # validate
                    if (
                        self.val_reward_fn is not None
                        and self.config.trainer.test_freq > 0
                        and (is_last_step or self.global_steps % self.config.trainer.test_freq == 0)
                    ):
                        with _timer("testing", timing_raw):
                            val_metrics: dict = self._validate()
                            if is_last_step:
                                last_val_metrics = val_metrics
                        metrics.update(val_metrics)

                    if self.config.trainer.save_freq > 0 and not self.config.trainer.get("freeze_actor", False) and (
                        is_last_step or self.global_steps % self.config.trainer.save_freq == 0
                    ):
                        with _timer("save_checkpoint", timing_raw):
                            self._save_checkpoint()

                # collect metrics
                metrics.update(compute_data_metrics(batch=batch, use_critic=self.use_critic))
                metrics.update(compute_timing_metrics(batch=batch, timing_raw=timing_raw))
                # TODO: implement actual tflpo and theoretical tflpo
                n_gpus = self.resource_pool_manager.get_n_gpus()
                metrics.update(compute_throughout_metrics(batch=batch, timing_raw=timing_raw, n_gpus=n_gpus))

                # TODO: make a canonical logger that supports various backend
                logger.log(data=metrics, step=self.global_steps)

                # keep a copy of the learned frame selector at the end of every epoch
                if self.frame_selector is not None and idx == len(self.train_dataloader) - 1:
                    self.frame_selector.snapshot(epoch)

                if is_last_step:
                    pprint(f"Final validation metrics: {last_val_metrics}")
                    progress_bar.close()

                    # Explicitly finish logging
                    if hasattr(logger, 'logger') and 'wandb' in logger.logger:
                        logger.logger['wandb'].finish(exit_code=0)
                    return

                progress_bar.update(1)
                self.global_steps += 1
