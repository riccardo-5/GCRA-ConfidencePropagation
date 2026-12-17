"""Paired fusion ablation on the same KISS-ICP matches as target_gates_v1."""
import numpy as np
import torch
from metrics08 import counts
from utils.confidence_transfer import compute_knn

protocol = dict(protocol='fusion_v1', pose='kiss_icp', target='confidence',
                inference_views=1, sigma_m=0.15, residual='nearest_valid_m')


def evaluate(i, j, poses, infer, labels, t, return_masks=False):
    x, predictions = infer(i)
    current = predictions[1]
    low = current.amax(1) < t['conf_thresh_low']
    far = x.norm(dim=1) > t['r_far']
    active = torch.zeros_like(low)
    variants = {'source': current, 'fixed': current, 'ratio': current, 'geometry': current}
    if j is not None:
        xp, previous = infer(j)
        past = previous[1]
        src = (xp.norm(dim=1) < t['r_near']) & (past.amax(1) > t['conf_thresh_high'])
        transform = torch.from_numpy(np.linalg.inv(poses[i]) @ poses[j]).to(x)
        projected = xp[src] @ transform[:3, :3].T + transform[:3, 3]
        # Preserve query ordering and chunk boundaries of the original OR run.
        query = low | far
        distances, indices = compute_knn(x[query], projected, k=t['knn_k'])
        valid = distances < t['max_nn_dist']
        use = valid.any(1) & low[query]
        active[query] = use
        if use.any():
            d = distances[use]
            weights = (1.0 / (d + 1e-6)) * valid[use].float()
            weights = weights / (weights.sum(1, keepdim=True) + 1e-12)
            q = (weights.unsqueeze(-1) * past[src][indices[use]]).sum(1)
            p = current[active]
            cs, ct = q.amax(1, keepdim=True), p.amax(1, keepdim=True)
            fixed = t['fusion_alpha']
            ratio = fixed * (cs / (cs + ct + 1e-12))
            nearest = d.amin(1, keepdim=True)
            geometry = ratio * torch.exp(-0.5 * (nearest / protocol['sigma_m']).square())
            for name, alpha in [('fixed', fixed), ('ratio', ratio), ('geometry', geometry)]:
                result = current.clone()
                result[active] = alpha * q + (1.0 - alpha) * p
                variants[name] = result

    regions = dict(all=np.ones(len(labels), bool), far=far.cpu().numpy(),
                   transferred=active.cpu().numpy())
    if return_masks:
        return variants, regions
    return summarize(variants, regions, labels, t)


def summarize(variants, regions, labels, t):
    output = {}
    for name, result in variants.items():
        confidence, predicted = result.max(1)
        y, c = predicted.cpu().numpy(), confidence.cpu().numpy()
        for region, mask in regions.items():
            output[f'{name}/{region}'] = counts(y, c, labels, mask, t['tau_pseudo'])
    return output


def compare_poses(i, j, poses, infer, labels, t):
    # Same input predictions, frame IDs and eligibility. Only alignment varies.
    runs = {key: evaluate(i,j,poses[key],infer,labels,t,return_masks=True)
            for key in ('kitti','kiss_icp')}
    common = runs['kitti'][1]['transferred'] & runs['kiss_icp'][1]['transferred']
    output = {}
    for key, (variants, regions) in runs.items():
        rows = summarize(variants, dict(regions, common=common), labels, t)
        output.update({f'{key}_{name}': value for name,value in rows.items()})
    return output
