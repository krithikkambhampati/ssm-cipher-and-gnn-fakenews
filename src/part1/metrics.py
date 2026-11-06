from collections import Counter

import torch
from rapidfuzz.distance import Levenshtein
from torch.utils.flop_counter import FlopCounterMode

POSITION_BUCKETS = ((0, 64), (64, 256), (256, None))


def bucket_of(i):
    return next(b for b in POSITION_BUCKETS if i >= b[0] and (b[1] is None or i < b[1]))


def decryption_metrics(predictions, references):
    char_match = char_total = word_match = word_total = exact = edit_total = ref_chars = 0
    tp, fp, fn = Counter(), Counter(), Counter()
    bucket_match, bucket_total = Counter(), Counter()
    for pred, ref in zip(predictions, references):
        length = max(len(pred), len(ref))
        for i in range(length):
            p = pred[i] if i < len(pred) else None
            r = ref[i] if i < len(ref) else None
            bucket = bucket_of(i)
            bucket_total[bucket] += 1
            if p == r:
                bucket_match[bucket] += 1
                tp[r] += 1
                char_match += 1
                continue
            if p is not None:
                fp[p] += 1
            if r is not None:
                fn[r] += 1
        char_total += length
        pred_words, ref_words = pred.split(" "), ref.split(" ")
        word_match += sum(a == b for a, b in zip(pred_words, ref_words))
        word_total += max(len(pred_words), len(ref_words))
        exact += pred == ref
        edit_total += Levenshtein.distance(pred, ref)
        ref_chars += len(ref)
    classes = sorted(set(tp) | set(fp) | set(fn))
    precision = recall = f1 = 0.0
    for c in classes:
        p = tp[c] / (tp[c] + fp[c]) if tp[c] + fp[c] else 0.0
        r = tp[c] / (tp[c] + fn[c]) if tp[c] + fn[c] else 0.0
        precision += p
        recall += r
        f1 += 2 * p * r / (p + r) if p + r else 0.0
    n_classes, n = max(len(classes), 1), max(len(references), 1)
    return {
        "char_accuracy": char_match / max(char_total, 1),
        "word_accuracy": word_match / max(word_total, 1),
        "precision": precision / n_classes,
        "recall": recall / n_classes,
        "f1": f1 / n_classes,
        "levenshtein": edit_total / n,
        "cer": edit_total / max(ref_chars, 1),
        "exact_match": exact / n,
        "char_accuracy_by_position": {f"{lo}-{hi if hi is not None else 'end'}": bucket_match[(lo, hi)] / bucket_total[(lo, hi)] for lo, hi in POSITION_BUCKETS if bucket_total[(lo, hi)]},
        "num_sequences": len(references),
    }


def count_flops(model, seq_len, device):
    tokens = torch.zeros(1, seq_len, dtype=torch.long, device=device)
    was_training = model.training
    model.eval()
    counter = FlopCounterMode(display=False)
    with torch.no_grad(), counter:
        model(tokens, tokens)
    model.train(was_training)
    measured = counter.get_total_flops()
    recurrence = model.recurrence_flops_per_token(seq_len) * seq_len
    total = measured + recurrence
    return {
        "flops_seq_len": seq_len,
        "forward_flops": total,
        "forward_flops_per_token": total / seq_len,
        "measured_matmul_flops": measured,
        "analytic_recurrence_flops": recurrence,
    }
