"""Matched four-group objectives; no model loading or task-data selection.

PCGrad follows Yu et al. Algorithm1: each modified vector is projected against
the other ORIGINAL vectors in a separate seeded permutation, then summed.
GroupDRO uses the exponentiated full-group minibatch update in Sagawa et al.'s
author code, with loss normalization and group adjustment disabled.
"""
import math
import random

GROUPS = ('old', 'affected', 'residual', 'stable')
METHODS = ('balanced_erm', 'static_weighted', 'gdro', 'pcgrad')
NORM_SQUARED_THRESHOLD = 1e-20


def group_of(row):
    if row['condition'] in ('B0','N0'):
        return 'old'
    if row['condition'] != 'N1':
        raise ValueError('FNEW/evaluation-only input cannot enter method training')
    if row['role'] in ('stable_true','stable_false'):
        return 'stable'
    if row['role'] in ('affected','residual'):
        return row['role']
    raise ValueError('unrecognized training role')


def dro_weights(logq, losses, eta=.01):
    if len(logq) != 4 or len(losses) != 4 or not math.isfinite(eta) or eta <= 0:
        raise ValueError('four groups and positive eta required')
    if any(not math.isfinite(x) for x in list(logq)+list(losses)) or any(x < 0 for x in losses):
        raise ValueError('finite logweights and nonnegative full-vocabulary losses required')
    updated = [x+eta*loss for x,loss in zip(logq,losses)]
    maximum = max(updated)
    normalizer = maximum+math.log(sum(math.exp(x-maximum) for x in updated))
    normalized = [x-normalizer for x in updated]
    return [math.exp(x) for x in normalized], normalized


def combine_gradients(raw, losses, *, method, projection_seed, logq=None, eta=.01):
    import torch
    if method not in METHODS or len(raw) != 4 or len(losses) != 4:
        raise ValueError('registered method and four complete groups required')
    if type(projection_seed) is not int or projection_seed < 0:
        raise ValueError('explicit nonnegative projection seed required')
    if any(not math.isfinite(x) or x < 0 for x in losses):
        raise ValueError('finite group losses required')
    if any(not isinstance(g,torch.Tensor) or g.ndim != 1 or g.shape != raw[0].shape
           or g.device != raw[0].device or not torch.isfinite(g).all() for g in raw):
        raise ValueError('identical finite parameter coordinates required in all groups')
    gradients = [g.detach().float() for g in raw]
    norm2 = [float(torch.dot(g,g)) for g in gradients]
    if any(not math.isfinite(n) for n in norm2):
        raise FloatingPointError('nonfinite gradient norm')
    cosines = {}
    for i in range(4):
        for j in range(i+1,4):
            value = None if min(norm2[i],norm2[j]) <= NORM_SQUARED_THRESHOLD else float(
                torch.dot(gradients[i],gradients[j]))/math.sqrt(norm2[i]*norm2[j])
            cosines[GROUPS[i]+'__'+GROUPS[j]] = value
    weights = [.25]*4
    new_logq = list(logq) if logq is not None else [-math.log(4)]*4
    if method == 'static_weighted':
        weights = [.75,1/12,1/12,1/12]
    elif method == 'gdro':
        weights,new_logq = dro_weights(new_logq,losses,eta)
    orders, projections = [], 0
    if method == 'pcgrad':
        original = [g*.25 for g in gradients]
        original_norm2 = [n/16 for n in norm2]
        modified = []
        rng = random.Random(projection_seed)
        for i in range(4):
            h = original[i].clone()
            order = [j for j in range(4) if j != i]
            rng.shuffle(order)
            orders.append(order)
            for j in order:
                if norm2[j] <= NORM_SQUARED_THRESHOLD:
                    continue
                dot = float(torch.dot(h, original[j]))
                if not math.isfinite(dot):
                    raise FloatingPointError('nonfinite projection dot')
                if dot < 0:
                    h.add_(original[j], alpha=-dot/original_norm2[j])
                    projections += 1
            modified.append(h)
        result = sum(modified, torch.zeros_like(modified[0]))
    else:
        result = sum((g*w for g,w in zip(gradients,weights)), torch.zeros_like(gradients[0]))
    if not torch.isfinite(result).all():
        raise FloatingPointError('nonfinite combined gradient')
    diagnostics = {'group_order':list(GROUPS),'losses':losses,'group_weights':weights,
        'group_gradient_norms':[math.sqrt(n) for n in norm2], 'pairwise_cosines':cosines,
        'projection_seed':projection_seed,'projection_orders':orders,'projections':projections,
        'raw_zero_or_nearzero_groups':sum(n <= NORM_SQUARED_THRESHOLD for n in norm2),
        'skip_optimizer_all_raw_zero':all(n <= NORM_SQUARED_THRESHOLD for n in norm2),
        'combined_gradient_norm':float(torch.linalg.vector_norm(result)),
        'new_logq':new_logq, 'parameter_coordinates':'same ordered trainable LoRA parameters',
        'method':method, 'norm_squared_threshold':NORM_SQUARED_THRESHOLD}
    return result,diagnostics
