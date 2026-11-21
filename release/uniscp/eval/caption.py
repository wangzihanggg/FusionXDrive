import collections
import math

from ..schema import iter_field_values
from ..vocab import FIELD_ACCURACY_FIELDS
from .normalize import canonicalize_caption, caption_to_text, tokenize

FLOOR = 0.1


def ngram_counts(tokens, n):
    return collections.Counter(tuple(tokens[i:i + n]) for i in range(max(len(tokens) - n + 1, 0)))


def _corpus_precision(references, hypotheses, n):
    clipped = total = 0
    for hyp, ref in zip(hypotheses, references):
        hyp_ngrams = ngram_counts(tokenize(hyp), n)
        ref_ngrams = ngram_counts(tokenize(ref), n)
        total += sum(hyp_ngrams.values())
        for gram, count in hyp_ngrams.items():
            clipped += min(count, ref_ngrams.get(gram, 0))
    if total == 0:
        return None
    return clipped / total


def corpus_bleu(references, hypotheses, max_order=4):
    if len(references) != len(hypotheses):
        raise ValueError("references and hypotheses must align")
    hyp_length = sum(len(tokenize(hyp)) for hyp in hypotheses)
    ref_length = sum(len(tokenize(ref)) for ref in references)
    if hyp_length == 0:
        brevity = 0.0
    elif hyp_length > ref_length:
        brevity = 1.0
    else:
        brevity = math.exp(1.0 - ref_length / hyp_length)
    log_sum = 0.0
    result = {}
    for n in range(1, max_order + 1):
        precision = _corpus_precision(references, hypotheses, n)
        if precision is None:
            precision = 0.0
        if precision <= 0.0:
            precision = FLOOR
        log_sum += math.log(precision)
        result["BLEU-%d" % n] = brevity * math.exp(log_sum / n)
    return result


def _meteor_alignment(hyp_tokens, ref_tokens):
    used = [False] * len(ref_tokens)
    pairs = []
    for i, token in enumerate(hyp_tokens):
        best = None
        for j, ref_token in enumerate(ref_tokens):
            if used[j] or ref_token != token:
                continue
            distance = abs(i - j)
            if best is None or distance < best[0]:
                best = (distance, j)
        if best is not None:
            used[best[1]] = True
            pairs.append((i, best[1]))
    return pairs


def meteor(reference, hypothesis):
    ref_tokens, hyp_tokens = tokenize(reference), tokenize(hypothesis)
    if not ref_tokens or not hyp_tokens:
        return 0.0
    pairs = _meteor_alignment(hyp_tokens, ref_tokens)
    matches = len(pairs)
    if matches == 0:
        return 0.0
    precision = matches / len(hyp_tokens)
    recall = matches / len(ref_tokens)
    f_mean = (precision * recall) / (0.9 * precision + 0.1 * recall)
    ordered = sorted(pairs)
    chunks = 1
    for (i_prev, j_prev), (i_cur, j_cur) in zip(ordered, ordered[1:]):
        if not (i_cur == i_prev + 1 and j_cur == j_prev + 1):
            chunks += 1
    penalty = 0.5 * (chunks / matches) ** 3.0
    return f_mean * (1.0 - penalty)


def lcs_length(a, b):
    if not a or not b:
        return 0
    previous = [0] * (len(b) + 1)
    for token_a in a:
        current = [0]
        for j, token_b in enumerate(b, start=1):
            if token_a == token_b:
                current.append(previous[j - 1] + 1)
            else:
                current.append(max(previous[j], current[j - 1]))
        previous = current
    return previous[-1]


def rouge_l(reference, hypothesis, beta=1.2):
    ref_tokens, hyp_tokens = tokenize(reference), tokenize(hypothesis)
    if not ref_tokens or not hyp_tokens:
        return 0.0
    lcs = lcs_length(ref_tokens, hyp_tokens)
    if lcs == 0:
        return 0.0
    precision = lcs / len(hyp_tokens)
    recall = lcs / len(ref_tokens)
    denom = recall + beta * beta * precision
    return (1 + beta * beta) * precision * recall / denom if denom else 0.0


def _cosine(vec_a, vec_b):
    if not vec_a or not vec_b:
        return 0.0
    common = set(vec_a) & set(vec_b)
    numerator = sum(vec_a[key] * vec_b[key] for key in common)
    norm_a = math.sqrt(sum(value * value for value in vec_a.values()))
    norm_b = math.sqrt(sum(value * value for value in vec_b.values()))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return numerator / (norm_a * norm_b)


def cider(references, hypotheses, n_max=4, sigma=6.0, scale=10.0):
    if len(references) != len(hypotheses):
        raise ValueError("references and hypotheses must align")
    ref_groups = [[tokenize(ref) for ref in group] for group in references]
    hyp_tokens = [tokenize(hyp) for hyp in hypotheses]
    flat_refs = [tokens for group in ref_groups for tokens in group]
    num_docs = max(len(flat_refs), 1)
    frequencies = {}
    for n in range(1, n_max + 1):
        df = collections.Counter()
        for tokens in flat_refs:
            for gram in set(ngram_counts(tokens, n)):
                df[gram] += 1
        frequencies[n] = df
    scores = []
    for index, hyp in enumerate(hyp_tokens):
        total = 0.0
        for n in range(1, n_max + 1):
            df = frequencies[n]
            hyp_counts = ngram_counts(hyp, n)
            hyp_vec = {gram: count * math.log((num_docs + 1.0) / (df[gram] + 1.0)) + count
                       for gram, count in hyp_counts.items() if gram in df}
            order_scores = []
            for ref in ref_groups[index]:
                ref_counts = ngram_counts(ref, n)
                ref_vec = {gram: count * math.log((num_docs + 1.0) / (df[gram] + 1.0)) + count
                           for gram, count in ref_counts.items() if gram in df}
                similarity = _cosine(hyp_vec, ref_vec)
                if n > 1:
                    similarity *= math.exp(-sigma * ((len(hyp) - len(ref)) ** 2) / 2.0)
                order_scores.append(similarity)
            total += sum(order_scores) / len(order_scores) if order_scores else 0.0
        scores.append(total * scale / n_max)
    return sum(scores) / len(scores) if scores else 0.0


def field_accuracy(gt_captions, pred_captions):
    per_field = {}
    for field in FIELD_ACCURACY_FIELDS:
        correct = total = 0
        for gt, pred in zip(gt_captions, pred_captions):
            gt_value = iter_field_values(gt).get(field)
            if gt_value is None:
                continue
            total += 1
            if gt_value == iter_field_values(pred).get(field):
                correct += 1
        per_field[field] = {
            "accuracy": (correct / total) if total else None,
            "correct": correct,
            "total": total,
        }
    values = [entry["accuracy"] for entry in per_field.values() if entry["accuracy"] is not None]
    return {"per_field": per_field, "macro": (sum(values) / len(values)) if values else None}


def _bert_score(references, hypotheses, embed_fn):
    if embed_fn is None:
        return None
    ref_vectors = [embed_fn(text) for text in references]
    hyp_vectors = [embed_fn(text) for text in hypotheses]
    values = []
    for ref, hyp in zip(ref_vectors, hyp_vectors):
        dot = sum(a * b for a, b in zip(ref, hyp))
        norm_ref = math.sqrt(sum(a * a for a in ref))
        norm_hyp = math.sqrt(sum(b * b for b in hyp))
        values.append(dot / (norm_ref * norm_hyp) if norm_ref and norm_hyp else 0.0)
    return {"precision": sum(values) / len(values), "recall": sum(values) / len(values), "f1": sum(values) / len(values)}


def caption_report(gt_records, pred_records, embed_fn=None, use_bertscore=False):
    references = [caption_to_text(record["caption"]) for record in gt_records]
    hypotheses = [caption_to_text(canonicalize_caption(record["caption"])) for record in pred_records]
    report = {}
    report.update(corpus_bleu(references, hypotheses))
    report["METEOR"] = sum(meteor(r, h) for r, h in zip(references, hypotheses)) / max(len(references), 1)
    report["ROUGE-L"] = sum(rouge_l(r, h) for r, h in zip(references, hypotheses)) / max(len(references), 1)
    report["CIDEr"] = cider([[ref] for ref in references], hypotheses)
    field = field_accuracy([record["caption"] for record in gt_records],
                           [canonicalize_caption(record["caption"]) for record in pred_records])
    report["Field Accuracy"] = field["macro"]
    report["field_accuracy_per_field"] = field["per_field"]
    if use_bertscore:
        report["BERTScore"] = _bert_score(references, hypotheses, embed_fn)
    return report
