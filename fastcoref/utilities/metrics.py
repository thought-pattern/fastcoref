"""Utilities for metrics."""

from collections import Counter

from numpy import zeros as np_zeros
from scipy.optimize import linear_sum_assignment


def f1(p_num, p_den, r_num, r_den, beta=1):
    if isinstance(beta, bool) or beta < 0:
        raise ValueError("beta must be a non-negative number")
    p = 0 if p_den == 0 else p_num / float(p_den)
    r = 0 if r_den == 0 else r_num / float(r_den)
    denominator = beta * beta * p + r
    computed_return_value = 0 if denominator == 0 else (1 + beta * beta) * p * r / denominator
    return computed_return_value


class MentionEvaluator:
    """Precision, recall and F1 of predicted mentions against gold mentions."""

    def __init__(self):
        self.tp, self.fp, self.fn = 0, 0, 0

    def update(self, predicted_mentions, gold_mentions):
        predicted_mentions = set(predicted_mentions)
        gold_mentions = set(gold_mentions)

        self.tp += len(predicted_mentions & gold_mentions)
        self.fp += len(predicted_mentions - gold_mentions)
        self.fn += len(gold_mentions - predicted_mentions)
        return False

    def get_f1(self):
        pr = self.get_precision()
        rec = self.get_recall()
        computed_return_value = 2 * pr * rec / (pr + rec) if pr + rec > 0 else 0.0
        return computed_return_value

    def get_recall(self):
        computed_return_value = self.tp / (self.tp + self.fn) if (self.tp + self.fn) > 0 else 0.0
        return computed_return_value

    def get_precision(self):
        computed_return_value = self.tp / (self.tp + self.fp) if (self.tp + self.fp) > 0 else 0.0
        return computed_return_value

    def get_prf(self):
        computed_return_value = self.get_precision(), self.get_recall(), self.get_f1()
        return computed_return_value


class CorefEvaluator(object):
    """Average of the MUC, B-cubed and CEAFe coreference metrics."""

    def __init__(self):
        self.evaluators = [Evaluator(m) for m in (muc, b_cubed, ceafe)]

    def update(self, predicted, gold, mention_to_predicted, mention_to_gold):
        for e in self.evaluators:
            e.update(predicted, gold, mention_to_predicted, mention_to_gold)
        return False

    def get_f1(self):
        computed_return_value = sum(e.get_f1() for e in self.evaluators) / len(self.evaluators)
        return computed_return_value

    def get_recall(self):
        computed_return_value = sum(e.get_recall() for e in self.evaluators) / len(self.evaluators)
        return computed_return_value

    def get_precision(self):
        computed_return_value = sum(e.get_precision() for e in self.evaluators) / len(self.evaluators)
        return computed_return_value

    def get_prf(self):
        computed_return_value = self.get_precision(), self.get_recall(), self.get_f1()
        return computed_return_value


class Evaluator(object):
    """Accumulated precision and recall counts for one coreference metric."""

    def __init__(self, metric, beta=1):
        self.p_num = 0
        self.p_den = 0
        self.r_num = 0
        self.r_den = 0
        self.metric = metric
        self.beta = beta

    def update(self, predicted, gold, mention_to_predicted, mention_to_gold):
        if self.metric is ceafe:
            pn, pd, rn, rd = self.metric(predicted, gold)
        else:
            pn, pd = self.metric(predicted, mention_to_gold)
            rn, rd = self.metric(gold, mention_to_predicted)
        self.p_num += pn
        self.p_den += pd
        self.r_num += rn
        self.r_den += rd
        return False

    def get_f1(self):
        computed_return_value = f1(self.p_num, self.p_den, self.r_num, self.r_den, beta=self.beta)
        return computed_return_value

    def get_recall(self):
        computed_return_value = 0 if self.r_num == 0 else self.r_num / float(self.r_den)
        return computed_return_value

    def get_precision(self):
        computed_return_value = 0 if self.p_num == 0 else self.p_num / float(self.p_den)
        return computed_return_value

    def get_prf(self):
        computed_return_value = self.get_precision(), self.get_recall(), self.get_f1()
        return computed_return_value

    def get_counts(self):
        return self.p_num, self.p_den, self.r_num, self.r_den


def b_cubed(clusters, mention_to_gold):
    num, dem = 0, 0

    for c in clusters:
        if len(c) == 1:
            continue

        gold_counts = Counter()
        correct = 0
        for m in c:
            if m in mention_to_gold:
                gold_counts[tuple(mention_to_gold[m])] += 1
        for c2, count in gold_counts.items():
            if len(c2) != 1:
                correct += count * count

        num += correct / float(len(c))
        dem += len(c)

    return num, dem


def muc(clusters, mention_to_gold):
    tp, p = 0, 0
    for c in clusters:
        p += len(c) - 1
        tp += len(c)
        linked = set()
        for m in c:
            if m in mention_to_gold:
                linked.add(mention_to_gold[m])
            else:
                tp -= 1
        tp -= len(linked)
    return tp, p


def phi4(c1, c2):
    computed_return_value = 2 * len([m for m in c1 if m in c2]) / float(len(c1) + len(c2))
    return computed_return_value


def ceafe(clusters, gold_clusters):
    clusters = [c for c in clusters if len(c) != 1]
    scores = np_zeros((len(gold_clusters), len(clusters)))
    for i in range(len(gold_clusters)):
        for j in range(len(clusters)):
            scores[i, j] = phi4(gold_clusters[i], clusters[j])
    row_ind, col_ind = linear_sum_assignment(-scores)
    similarity = sum(scores[row_ind, col_ind])
    computed_return_value = similarity, len(clusters), similarity, len(gold_clusters)
    return computed_return_value


def lea(clusters, mention_to_gold):
    num, dem = 0, 0

    for c in clusters:
        if len(c) == 1:
            continue

        common_links = 0
        all_links = len(c) * (len(c) - 1) / 2.0
        for i, m in enumerate(c):
            if m in mention_to_gold:
                for m2 in c[i + 1 :]:
                    if m2 in mention_to_gold and mention_to_gold[m] == mention_to_gold[m2]:
                        common_links += 1

        num += len(c) * common_links / float(all_links)
        dem += len(c)

    return num, dem
