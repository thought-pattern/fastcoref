"""Utilities for collate."""

from logging import getLogger as logging_getLogger
from math import ceil as math_ceil

from torch import tensor as torch_tensor

from .util import pad_clusters

logger = logging_getLogger(__name__)


class LeftOversCollator:
    """Split padded documents into fixed-length segments and carry a shorter final segment as leftovers."""

    def __init__(self, tokenizer, device, max_segment_len):
        if type(max_segment_len) is not int or max_segment_len <= 0:
            raise ValueError("max_segment_len must be a positive integer")
        self.tokenizer = tokenizer
        self.device = device
        self.max_segment_len = max_segment_len

    def __call__(self, batch):
        # pad to the longest doc in the batch
        batch = self.tokenizer.pad(batch)
        batch["leftovers"] = {"input_ids": [], "attention_mask": []}

        # break down to segment of segment len
        input_ids = [
            [ids[i : i + self.max_segment_len] for i in range(0, len(ids), self.max_segment_len)]
            for ids in batch.get("input_ids", [])
        ]
        attention_mask = [
            [mask[i : i + self.max_segment_len] for i in range(0, len(mask), self.max_segment_len)]
            for mask in batch.get("attention_mask", False)
        ]

        # if we have more than 1 segment and the last segment is less than segment_len we have leftovers.
        if len(input_ids[0]) > 1 and len(input_ids[0][-1]) < self.max_segment_len:
            batch.get("leftovers", {})["input_ids"] = torch_tensor([ids[-1] for ids in input_ids], device=self.device)
            batch.get("leftovers", {})["attention_mask"] = torch_tensor([mask[-1] for mask in attention_mask], device=self.device)

            # remove leftovers from main batch
            input_ids = [ids[:-1] for ids in input_ids]
            attention_mask = [mask[:-1] for mask in attention_mask]

        batch["input_ids"] = torch_tensor(input_ids, device=self.device)
        batch["attention_mask"] = torch_tensor(attention_mask, device=self.device)

        if "gold_clusters" in batch:
            max_num_clusters, max_max_cluster_size = (
                max(batch.get("num_clusters", [])),
                max(batch.get("max_cluster_size", [])),
            )
            if max_num_clusters and max_max_cluster_size:
                padded_clusters = [
                    pad_clusters(cluster, max_num_clusters, max_max_cluster_size) for cluster in batch.get("gold_clusters", [])
                ]
                batch["gold_clusters"] = torch_tensor(padded_clusters, device=self.device)
            else:
                batch["gold_clusters"] = False

        return batch


class PadCollator:
    """Pad documents to the longest one in the batch."""

    def __init__(self, tokenizer, device, max_segment_len=512):
        self.tokenizer = tokenizer
        self.device = device
        self.max_segment_len = max_segment_len

    def __call__(self, batch):
        # pad to the longest doc in the batch
        batch = self.tokenizer.pad(batch)

        batch["input_ids"] = torch_tensor(batch.get("input_ids", []), device=self.device)
        batch["attention_mask"] = torch_tensor(batch.get("attention_mask", []), device=self.device)

        if "gold_clusters" in batch:
            max_num_clusters, max_max_cluster_size = (
                max(batch.get("num_clusters", [])),
                max(batch.get("max_cluster_size", [])),
            )
            if max_num_clusters and max_max_cluster_size:
                padded_clusters = [
                    pad_clusters(cluster, max_num_clusters, max_max_cluster_size) for cluster in batch.get("gold_clusters", [])
                ]
                batch["gold_clusters"] = torch_tensor(padded_clusters, device=self.device)
            else:
                batch["gold_clusters"] = False

        return batch


class DynamicBatchSampler:
    """Group length-sorted documents so each padded batch stays within max_tokens.

    The collators pad every document to the batch's longest one, so a batch costs its size
    times the longest effective (segment-rounded) length. A single document whose effective
    length alone exceeds max_tokens cannot be split here; it runs in a batch of its own and
    the excess is logged.
    """

    def __init__(self, dataset, collator, max_tokens, max_segment_len, max_doc_len=False):
        if type(max_segment_len) is not int or max_segment_len <= 0:
            raise ValueError("max_segment_len must be a positive integer")
        self.max_tokens = max_tokens
        self.dataset = (
            sorted(dataset, key=lambda example: example.get("length", 0), reverse=False)
            if isinstance(dataset, list)
            else dataset.sort("length", reverse=False)
        )
        self.collator = collator
        self.max_segment_len = max_segment_len
        self.max_doc_len = max_doc_len
        self.skipped = []

    def __iter__(self):
        self.skipped = []
        batch = []
        per_example_batch_len = 0
        has_max_doc_len = isinstance(self.max_doc_len, int) and not isinstance(self.max_doc_len, bool)
        for example in self.dataset:
            if has_max_doc_len and example.get("length", 0) > self.max_doc_len:
                logger.info(f"Skipping doc with len {example.get('length', 0)}. max_doc_len is {self.max_doc_len}")
                self.skipped.append(
                    {
                        "idx": example.get("idx", 0),
                        "text": example.get("text", ""),
                        "length": example.get("length", 0),
                    }
                )
                continue
            example_len = self.calc_effective_per_example_batch_len(example.get("length", 0))
            if example_len > self.max_tokens:
                logger.warning(
                    f"Doc with effective len {example_len} exceeds max_tokens {self.max_tokens}; running it in its own batch"
                )
            candidate_len = max(per_example_batch_len, example_len)
            if batch and (len(batch) + 1) * candidate_len > self.max_tokens:
                yield self.collator(batch)
                batch = []
                candidate_len = example_len
            batch.append(example)
            per_example_batch_len = candidate_len
        if len(batch) > 0:
            yield self.collator(batch)

    def calc_effective_per_example_batch_len(self, example_len):
        computed_return_value = math_ceil(example_len / self.max_segment_len) * self.max_segment_len
        return computed_return_value
