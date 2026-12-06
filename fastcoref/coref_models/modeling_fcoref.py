"""Utilities for modeling fcoref."""

from torch import (
    arange as torch_arange,
    cat as torch_cat,
    cumsum as torch_cumsum,
    div as torch_div,
    gather as torch_gather,
    logsumexp as torch_logsumexp,
    matmul as torch_matmul,
    max as torch_max,
    minimum as torch_minimum,
    ones_like as torch_ones_like,
    sort as torch_sort,
    sum as torch_sum,
    topk as torch_topk,
    zeros as torch_zeros,
)
from torch.nn import Dropout, LayerNorm, Linear, Module
from transformers import AutoModel, BertPreTrainedModel
from transformers.activations import ACT2FN

from ..utilities.util import (
    extract_clusters,
    extract_mentions_to_clusters,
    mask_tensor,
)

# took from: https://github.com/yuvalkirstain/s2e-coref


class FullyConnectedLayer(Module):
    """Dense layer followed by the configured activation, layer norm and dropout."""

    def __init__(self, config, input_dim, output_dim, dropout_prob):
        super(FullyConnectedLayer, self).__init__()

        self.input_dim = input_dim
        self.output_dim = output_dim
        self.dropout_prob = dropout_prob

        self.dense = Linear(self.input_dim, self.output_dim)
        self.layer_norm = LayerNorm(self.output_dim, eps=config.layer_norm_eps)
        self.activation_func = ACT2FN[config.hidden_act]
        self.dropout = Dropout(self.dropout_prob)

    def forward(self, inputs):
        temp = inputs
        temp = self.dense(temp)
        temp = self.activation_func(temp)
        temp = self.layer_norm(temp)
        temp = self.dropout(temp)
        return temp


class FCorefModel(BertPreTrainedModel):
    """F-coref: a transformer encoder with a mention-pruning, antecedent-scoring coreference head."""

    def __init__(self, config):
        super().__init__(config)
        self.max_span_length = config.coref_head.get("max_span_length", 0)
        self.top_lambda = config.coref_head.get("top_lambda", False)
        self.ffnn_size = config.coref_head.get("ffnn_size", 0)
        self.dropout_prob = config.coref_head.get("dropout_prob", False)

        base_model = AutoModel.from_config(config)
        self.base_model_prefix = base_model.base_model_prefix
        self.config_class = base_model.config_class
        setattr(self, self.base_model_prefix, base_model)

        self.start_mention_mlp = FullyConnectedLayer(config, config.hidden_size, self.ffnn_size, self.dropout_prob)
        self.end_mention_mlp = FullyConnectedLayer(config, config.hidden_size, self.ffnn_size, self.dropout_prob)

        self.start_coref_mlp = FullyConnectedLayer(config, config.hidden_size, self.ffnn_size, self.dropout_prob)
        self.end_coref_mlp = FullyConnectedLayer(config, config.hidden_size, self.ffnn_size, self.dropout_prob)

        self.mention_start_classifier = Linear(self.ffnn_size, 1)
        self.mention_end_classifier = Linear(self.ffnn_size, 1)
        self.mention_s2e_classifier = Linear(self.ffnn_size, self.ffnn_size)

        self.antecedent_s2s_classifier = Linear(self.ffnn_size, self.ffnn_size)
        self.antecedent_e2e_classifier = Linear(self.ffnn_size, self.ffnn_size)
        self.antecedent_s2e_classifier = Linear(self.ffnn_size, self.ffnn_size)
        self.antecedent_e2s_classifier = Linear(self.ffnn_size, self.ffnn_size)

        self.all_tied_weights_keys = {}
        self.init_weights()

    def num_parameters(self) -> tuple:
        def head_filter(x):
            computed_return_value = x[1].requires_grad and any(hp in x[0] for hp in ["coref", "mention", "antecedent"])
            return computed_return_value

        head_params = filter(head_filter, self.named_parameters())
        head_params = sum(p.numel() for n, p in head_params)
        computed_return_value = super().num_parameters() - head_params, head_params
        return computed_return_value

    def get_span_mask(self, batch_size, k, max_k):
        """
        :param batch_size: int
        :param k: tensor of size [batch_size], with the required k for each example
        :param max_k: int
        :return: [batch_size, max_k] of zero-ones, where 1 stands for a valid span and 0 for a padded span
        """
        size = (batch_size, max_k)
        idx = torch_arange(max_k, device=self.device).unsqueeze(0).expand(size)
        len_expanded = k.unsqueeze(1).expand(size)
        computed_return_value = (idx < len_expanded).int()
        return computed_return_value

    def prune_topk_mentions(self, mention_logits, attention_mask, topk_1d_indices):
        """
        :param mention_logits: Shape [batch_size, seq_length, seq_length]
        :param attention_mask: [batch_size, seq_length]
        :param top_lambda:
        :return:
        """
        batch_size, seq_length, unused_seq_length = mention_logits.size()
        del unused_seq_length
        actual_seq_lengths = torch_sum(attention_mask, dim=-1)  # [batch_size]
        valid_mention_mask = self.get_mention_mask(mention_logits, attention_mask)
        mention_logits = mask_tensor(mention_logits, valid_mention_mask)
        valid_span_counts = torch_sum(valid_mention_mask.view(batch_size, -1) > 0, dim=-1).int()

        k = torch_minimum((actual_seq_lengths * self.top_lambda).int(), valid_span_counts)  # [batch_size]
        max_k = int(torch_max(k))  # This is the k for the largest input in the batch, we will need to pad

        if topk_1d_indices is False:
            unused_values, topk_1d_indices = torch_topk(mention_logits.view(batch_size, -1), dim=-1, k=max_k)  # [batch_size, max_k]
            del unused_values

        span_mask = self.get_span_mask(batch_size, k, max_k)  # [batch_size, max_k]
        # drop the invalid indices and set them to the last index
        topk_1d_indices = (topk_1d_indices * span_mask) + (1 - span_mask) * (
            (seq_length**2) - 1
        )  # We take different k for each example
        # sorting for coref mention order
        sorted_topk_1d_indices, _ = torch_sort(topk_1d_indices, dim=-1)  # [batch_size, max_k]

        # gives the row index in 2D matrix
        topk_mention_start_ids = torch_div(sorted_topk_1d_indices, seq_length, rounding_mode="floor")  # [batch_size, max_k]
        topk_mention_end_ids = sorted_topk_1d_indices % seq_length  # [batch_size, max_k]

        topk_mention_logits = mention_logits[
            torch_arange(batch_size).unsqueeze(-1).expand(batch_size, max_k),
            topk_mention_start_ids,
            topk_mention_end_ids,
        ]  # [batch_size, max_k]

        # this is antecedents scores - rows mentions, cols coref mentions
        topk_mention_logits = topk_mention_logits.unsqueeze(-1) + topk_mention_logits.unsqueeze(-2)  # [batch_size, max_k, max_k]

        return (
            topk_mention_start_ids,
            topk_mention_end_ids,
            span_mask,
            topk_mention_logits,
        )

    def mask_antecedent_logits(self, antecedent_logits, span_mask):
        # We now build the matrix for each pair of spans (i,j) - whether j is a candidate for being antecedent of i?
        antecedents_mask = torch_ones_like(antecedent_logits, dtype=self.dtype).tril(diagonal=-1)  # [batch_size, k, k]
        antecedents_mask = antecedents_mask * span_mask.unsqueeze(-1)  # [batch_size, k, k]
        antecedent_logits = mask_tensor(antecedent_logits, antecedents_mask)
        return antecedent_logits

    def get_cluster_labels_after_pruning(self, span_starts, span_ends, all_clusters):
        """
        :param span_starts: [batch_size, max_k]
        :param span_ends: [batch_size, max_k]
        :param all_clusters: [batch_size, max_cluster_size, max_clusters_num, 2]
        :return: [batch_size, max_k, max_k + 1] - [b, i, j] == 1 if i is antecedent of j
        """
        batch_size, max_k = span_starts.size()
        new_cluster_labels = torch_zeros((batch_size, max_k, max_k + 1), device="cpu")
        all_clusters_cpu = all_clusters.cpu().numpy()
        for b, (starts, ends, gold_clusters) in enumerate(
            zip(
                span_starts.cpu().tolist(),
                span_ends.cpu().tolist(),
                all_clusters_cpu,
                strict=False,
            )
        ):
            gold_clusters = extract_clusters(gold_clusters)
            mention_to_gold_clusters = extract_mentions_to_clusters(gold_clusters)
            gold_mentions = set(mention_to_gold_clusters.keys())
            for i, (start, end) in enumerate(zip(starts, ends, strict=False)):
                if (start, end) not in gold_mentions:
                    continue
                for j, (a_start, a_end) in enumerate(list(zip(starts, ends, strict=False))[:i]):
                    if (a_start, a_end) in mention_to_gold_clusters[(start, end)]:
                        new_cluster_labels[b, i, j] = 1
        new_cluster_labels = new_cluster_labels.to(self.device)
        no_antecedents = 1 - torch_sum(new_cluster_labels, dim=-1).bool().float()
        new_cluster_labels[:, :, -1] = no_antecedents
        return new_cluster_labels

    def get_marginal_log_likelihood_loss(self, coref_logits, cluster_labels_after_pruning, span_mask):
        """
        :param coref_logits: [batch_size, max_k, max_k]
        :param cluster_labels_after_pruning: [batch_size, max_k, max_k]
        :param span_mask: [batch_size, max_k]
        :return:
        """
        gold_coref_logits = mask_tensor(coref_logits, cluster_labels_after_pruning)

        gold_log_sum_exp = torch_logsumexp(gold_coref_logits, dim=-1)  # [batch_size, max_k]
        all_log_sum_exp = torch_logsumexp(coref_logits, dim=-1)  # [batch_size, max_k]

        gold_log_probs = gold_log_sum_exp - all_log_sum_exp
        losses = -gold_log_probs

        losses = losses * span_mask
        per_example_loss = torch_sum(losses, dim=-1)  # [batch_size]
        valid_spans = torch_sum(span_mask, dim=-1)  # [batch_size]
        has_valid = valid_spans > 0
        if not has_valid.any():
            return losses.sum() * 0.0
        per_example_loss = per_example_loss[has_valid] / valid_spans[has_valid]
        loss = per_example_loss.mean()
        return loss

    def get_mention_mask(self, mention_logits_or_weights, attention_mask):
        """
        Returns a tensor of size [batch_size, seq_length, seq_length] where valid spans
        (start <= end < start + max_span_length) on non-padding tokens are 1 and the rest are 0.
        :param mention_logits_or_weights: Either the span mention logits or weights, size [batch_size, seq_length, seq_length]
        """
        mention_mask = torch_ones_like(mention_logits_or_weights, dtype=self.dtype)
        mention_mask = mention_mask.triu(diagonal=0)
        mention_mask = mention_mask.tril(diagonal=self.max_span_length - 1)
        if attention_mask is not False:
            token_valid = (attention_mask > 0).to(dtype=mention_mask.dtype)
            invalid_cumsum = torch_cumsum((attention_mask <= 0).int(), dim=-1)
            contiguous_valid = (invalid_cumsum.unsqueeze(-1) == invalid_cumsum.unsqueeze(-2)).to(dtype=mention_mask.dtype)
            mention_mask = mention_mask * token_valid.unsqueeze(-1) * token_valid.unsqueeze(-2) * contiguous_valid
        return mention_mask

    def calc_mention_logits(self, start_mention_reps, end_mention_reps, attention_mask):
        start_mention_logits = self.mention_start_classifier(start_mention_reps).squeeze(-1)  # [batch_size, seq_length]
        end_mention_logits = self.mention_end_classifier(end_mention_reps).squeeze(-1)  # [batch_size, seq_length]

        temp = self.mention_s2e_classifier(start_mention_reps)  # [batch_size, seq_length]
        joint_mention_logits = torch_matmul(temp, end_mention_reps.permute([0, 2, 1]))  # [batch_size, seq_length, seq_length]

        mention_logits = joint_mention_logits + start_mention_logits.unsqueeze(-1) + end_mention_logits.unsqueeze(-2)
        mention_mask = self.get_mention_mask(mention_logits, attention_mask)  # [batch_size, seq_length, seq_length]
        mention_logits = mask_tensor(mention_logits, mention_mask)  # [batch_size, seq_length, seq_length]
        return mention_logits

    def calc_coref_logits(self, top_k_start_coref_reps, top_k_end_coref_reps):
        # s2s
        temp = self.antecedent_s2s_classifier(top_k_start_coref_reps)  # [batch_size, max_k, dim]
        top_k_s2s_coref_logits = torch_matmul(temp, top_k_start_coref_reps.permute([0, 2, 1]))  # [batch_size, max_k, max_k]

        # e2e
        temp = self.antecedent_e2e_classifier(top_k_end_coref_reps)  # [batch_size, max_k, dim]
        top_k_e2e_coref_logits = torch_matmul(temp, top_k_end_coref_reps.permute([0, 2, 1]))  # [batch_size, max_k, max_k]

        # s2e
        temp = self.antecedent_s2e_classifier(top_k_start_coref_reps)  # [batch_size, max_k, dim]
        top_k_s2e_coref_logits = torch_matmul(temp, top_k_end_coref_reps.permute([0, 2, 1]))  # [batch_size, max_k, max_k]

        # e2s
        temp = self.antecedent_e2s_classifier(top_k_end_coref_reps)  # [batch_size, max_k, dim]
        top_k_e2s_coref_logits = torch_matmul(temp, top_k_start_coref_reps.permute([0, 2, 1]))  # [batch_size, max_k, max_k]

        # sum all terms
        coref_logits = (
            top_k_s2e_coref_logits + top_k_e2s_coref_logits + top_k_s2s_coref_logits + top_k_e2e_coref_logits
        )  # [batch_size, max_k, max_k]
        return coref_logits

    def forward_transformer(self, batch):
        input_ids = batch.get("input_ids", [])
        attention_mask = batch.get("attention_mask", False)

        docs, segments, segment_len = input_ids.size()
        input_ids, attention_mask = (
            input_ids.view(-1, segment_len),
            attention_mask.view(-1, segment_len),
        )

        encoder = getattr(self, self.base_model_prefix)
        outputs = encoder(input_ids, attention_mask=attention_mask)
        sequence_output = outputs.last_hidden_state

        attention_mask = attention_mask.view((docs, segments * segment_len))  # [docs, seq_len]
        sequence_output = sequence_output.view((docs, segments * segment_len, -1))  # [docs, seq_len, dim]

        leftovers_ids, leftovers_mask = (
            batch.get("leftovers", {}).get("input_ids", []),
            batch.get("leftovers", {}).get("attention_mask", False),
        )
        if len(leftovers_ids) > 0:
            res_outputs = encoder(leftovers_ids, attention_mask=leftovers_mask)
            res_sequence_output = res_outputs.last_hidden_state

            attention_mask = torch_cat([attention_mask, leftovers_mask], dim=1)
            sequence_output = torch_cat([sequence_output, res_sequence_output], dim=1)

        return sequence_output, attention_mask

    def forward(
        self,
        batch,
        gold_clusters=False,
        topk_1d_indices=False,
        return_all_outputs=False,
    ):
        if gold_clusters is None:
            gold_clusters = False
        if topk_1d_indices is None:
            topk_1d_indices = False
        sequence_output, attention_mask = self.forward_transformer(batch)

        # Compute representations
        start_mention_reps = self.start_mention_mlp(sequence_output)
        end_mention_reps = self.end_mention_mlp(sequence_output)

        start_coref_reps = self.start_coref_mlp(sequence_output)
        end_coref_reps = self.end_coref_mlp(sequence_output)

        # mention scores
        mention_logits = self.calc_mention_logits(start_mention_reps, end_mention_reps, attention_mask)

        # prune mentions
        mention_start_ids, mention_end_ids, span_mask, topk_mention_logits = self.prune_topk_mentions(
            mention_logits, attention_mask, topk_1d_indices
        )

        batch_size, _, dim = start_coref_reps.size()
        max_k = mention_start_ids.size(-1)
        size = (batch_size, max_k, dim)

        # Antecedent scores
        # gather reps
        topk_start_coref_reps = torch_gather(start_coref_reps, dim=1, index=mention_start_ids.unsqueeze(-1).expand(size))
        topk_end_coref_reps = torch_gather(end_coref_reps, dim=1, index=mention_end_ids.unsqueeze(-1).expand(size))
        coref_logits = self.calc_coref_logits(topk_start_coref_reps, topk_end_coref_reps)

        final_logits = topk_mention_logits + coref_logits
        final_logits = self.mask_antecedent_logits(final_logits, span_mask)
        # adding zero logits for null span
        final_logits = torch_cat(
            (final_logits, torch_zeros((batch_size, max_k, 1), device=self.device)),
            dim=-1,
        )  # [batch_size, max_k, max_k + 1]

        if return_all_outputs:
            outputs = (mention_start_ids, mention_end_ids, mention_logits, final_logits)
        else:
            outputs = tuple()

        if topk_1d_indices is not False:
            outputs = (span_mask,) + outputs

        if gold_clusters is not False:
            labels_after_pruning = self.get_cluster_labels_after_pruning(mention_start_ids, mention_end_ids, gold_clusters)
            loss = self.get_marginal_log_likelihood_loss(final_logits, labels_after_pruning, span_mask)
            outputs = (loss,) + outputs

        return outputs
