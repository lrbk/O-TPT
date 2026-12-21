import argparse

import time

from copy import deepcopy

from PIL import Image
import numpy as np
import csv
import os
import torch
import torch.nn.parallel
import torch.backends.cudnn as cudnn
import torch.optim
import torch.utils.data
import torch.utils.data.distributed
import torchvision.transforms as transforms
from datetime import datetime
import matplotlib.pyplot as plt
import torch.nn.functional as F
import matplotlib.pyplot as plt
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import StandardScaler
from sklearn.manifold import TSNE
from sklearn.cluster import KMeans
from scipy.spatial.distance import pdist, squareform
from sklearn.metrics.pairwise import euclidean_distances
import seaborn as sns
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.manifold import TSNE
import matplotlib.cm as cm
from scipy.stats import wasserstein_distance
try:
    from torchvision.transforms import InterpolationMode
    BICUBIC = InterpolationMode.BICUBIC
except ImportError:
    BICUBIC = Image.BICUBIC
import torchvision.models as models

from clip.custom_clip_iptp_bas import get_coop
from clip.cocoop import get_cocoop
from data.imagnet_prompts import imagenet_classes
from data.datautils import AugMixAugmenter, build_dataset
from utils.tools import Summary, AverageMeter, ProgressMeter, accuracy, load_model_weight, set_random_seed
from data.cls_to_names import *
from data.fewshot_datasets import fewshot_datasets
from data.imagenet_variants import thousand_k_to_200, imagenet_a_mask, imagenet_r_mask, imagenet_v_mask

import ipdb
import math
import pickle

model_names = sorted(name for name in models.__dict__
    if name.islower() and not name.startswith("__")
    and callable(models.__dict__[name]))

def ECE_Loss(num_bins, predictions, confidences, correct):
    #ipdb.set_trace()
    bin_boundaries = torch.linspace(0, 1, num_bins + 1)
    bin_lowers = bin_boundaries[:-1]
    bin_uppers = bin_boundaries[1:]
    bin_accuracy = [0]*num_bins
    bin_confidence = [0]*num_bins
    bin_num_sample = [0]*num_bins

    for idx in range(len(predictions)):
        #prediction = predictions[idx]
        confidence = confidences[idx]
        bin_idx = -1
        for bin_lower, bin_upper in zip(bin_lowers, bin_uppers):
            bin_idx += 1 
            bin_lower = bin_lower.item()
            bin_upper = bin_upper.item()
            #if bin_lower <= confidence and confidence < bin_upper:
            if bin_lower < confidence and confidence <= bin_upper:
                bin_num_sample[bin_idx] += 1
                bin_accuracy[bin_idx] += correct[idx]
                bin_confidence[bin_idx] += confidences[idx]
    
    for idx in range(num_bins):
        if bin_num_sample[idx] != 0:
            bin_accuracy[idx] = bin_accuracy[idx]/bin_num_sample[idx]
            bin_confidence[idx] = bin_confidence[idx]/bin_num_sample[idx]

    ece_loss = 0.0
    for idx in range(num_bins):
        temp_abs = abs(bin_accuracy[idx]-bin_confidence[idx])
        ece_loss += (temp_abs*bin_num_sample[idx])/len(predictions)

    return ece_loss, bin_accuracy, bin_confidence, bin_num_sample


def Calculator(result_dict): 
    
    list_max_confidence = result_dict['max_confidence']
    list_prediction = result_dict['prediction']
    list_label = result_dict['label']

    torch_list_prediction = torch.tensor(list_prediction).int()
    torch_list_label = torch.tensor(list_label).int()

    torch_correct = (torch_list_prediction == torch_list_label)
    list_correct = torch_correct.tolist()

    # Identify incorrect predictions using tensor operations
    incorrect_indices = (torch_list_prediction != torch_list_label)
    torch_max_confidence = torch.tensor(list_max_confidence)

    # Extract confidences for incorrect predictions
    incorrect_confidences = torch_max_confidence[incorrect_indices].tolist()

    ece_data = ECE_Loss(20, list_prediction, list_max_confidence, list_correct)
    acc = sum(list_correct)/len(list_correct)

    print('acc: ', acc*100)
    print('ece: ', ece_data[0]*100)
          
    return acc*100, ece_data[0]*100, ece_data[1], incorrect_confidences



def conf_acc(logits):
      Nb =  logits.shape[0]
      prob,_ = torch.max(logits.softmax(1),dim=1)
      #print("prob value:", prob)
      q_val = torch.ones(Nb).to(device=args.gpu)
      #print("ones values", q_val)
      cosi = torch.nn.CosineSimilarity(dim=0) 
      dw=cosi(prob,q_val)
      #print("similarity:",dw)
      return dw
def select_confident_samples(logits, top):
    #computing the softmax and log-values +summing up
    batch_entropy = -(logits.softmax(1) * logits.log_softmax(1)).sum(1) #batch entropy shape [64]
    idx = torch.argsort(batch_entropy, descending=False)[:int(batch_entropy.size()[0] * top)]
    #this returns the maximum confidence for the each augmented image and it's index
    return logits[idx], idx


def avg_entropy(outputs):
   
    logits = outputs - outputs.logsumexp(dim=-1, keepdim=True) # logits = outputs.log_softmax(dim=1) [N, 1000]  tensor of shape [6, 1]
   
   
    #computing the average logit from the augmented views of the image.
    avg_logits = logits.logsumexp(dim=0) - np.log(logits.shape[0]) # avg_logits = logits.mean(0) [1, 1000]
    min_real = torch.finfo(avg_logits.dtype).min
    avg_logits = torch.clamp(avg_logits, min=min_real)
    #print("avg-logits:", -(avg_logits * torch.exp(avg_logits)).sum(dim=-1))
    #this returns the average entropy for the aumented images
    return -(avg_logits * torch.exp(avg_logits)).sum(dim=-1)


def get_text_features_with_ctx(model, ctx):
    prompts = model.prompt_learner(init=ctx)
    tokenized_prompts = model.prompt_learner.tokenized_prompts
    text_features = model.text_encoder(prompts, tokenized_prompts)
    return text_features / text_features.norm(dim=-1, keepdim=True)


def compute_trust_region_loss(model, args):
    losses = []
    mode = args.trust_region_mode
    if mode in ["ctx", "both"]:
        ctx = model.prompt_learner.ctx.float()
        ctx_init = model.prompt_learner.ctx_init_state.to(device=ctx.device, dtype=ctx.dtype)
        losses.append((ctx - ctx_init).pow(2).mean())

    if mode in ["text", "both"]:
        text_features = F.normalize(model.textfeatures_.float(), dim=-1)
        with torch.no_grad():
            anchor_text = get_text_features_with_ctx(model, model.prompt_learner.ctx_init_state)
        anchor_text = F.normalize(anchor_text.float().detach(), dim=-1)
        losses.append((text_features - anchor_text).pow(2).mean())

    if not losses:
        return model.textfeatures_.new_tensor(0.0)
    return torch.stack(losses).mean()


def compute_angular_diversity_loss(model, args):
    """A-TPT (ICLR 2026): maximize the minimum pairwise angular distance
    between normalized class text features on the unit hypersphere.

    The returned value is the *negative* angular diversity term so that
    minimizing ``lam * loss`` pushes the closest class pairs apart:
        L_A-TPT = -AD,  AD = softmin(theta_ij)  (or hard min)
    where theta_ij = arccos(cos_sim(f_i, f_j)) over off-diagonal pairs.
    """
    feats = F.normalize(model.textfeatures_.float(), dim=-1)
    eps = 1e-6
    cos_sim = torch.clamp(feats @ feats.t(), -1.0 + eps, 1.0 - eps)
    theta = torch.arccos(cos_sim)  # [N, N], diagonal == 0
    n = theta.shape[0]
    off_diag_mask = ~torch.eye(n, dtype=torch.bool, device=theta.device)
    pairwise_theta = theta[off_diag_mask]  # all i != j angles, radians

    temp = getattr(args, "atpt_softmin_temp", 0.0)
    if temp and temp > 0:
        # differentiable soft minimum: -t * logsumexp(-theta / t)
        min_theta = -temp * torch.logsumexp(-pairwise_theta / temp, dim=0)
    else:
        min_theta = pairwise_theta.min()
    return -min_theta


def compute_atpt_paper_angular_loss(model, args):
    """Faithful port of the OFFICIAL A-TPT angular term.

    Source: official A-TPT repo ``atpt_classification.py`` L259-269
    (github.com/MB-Shihab-Aaqil-Ahamed/A-TPT), run_type=tpt_atpt.

        W_  = row-normalized class text features
        G   = W_ @ W_.t();  G = G - 2*diag(G)      # self diagonal 1 -> -1
        c_i = max_j G_ij                            # per-class nearest-neighbor cosine
        AD  = mean_i acos(clamp(c_i, -tau, tau))    # mean nearest-neighbor angle

    The official objective adds ``lambda * (-min_ang_norm_mean) = lambda * AD``.
    This helper therefore returns **+AD** and ``lam_atpt`` keeps the SAME sign
    convention as the official ``lambda_term`` (Flower102 fine-grained = +80, see
    official ``scripts/test_tpt_atpt_fg.sh``). Do NOT hand-flip the sign to
    "maximize": we reproduce the authors' exact objective and rely on their tuned
    lambda. Unlike the legacy global-min variant below, every class receives a
    gradient (per-row max), matching paper Eq. for AD.
    """
    W = model.textfeatures_.float()
    W_ = F.normalize(W, p=2, dim=1)
    tau = getattr(args, "atpt_tau", 0.99999)

    Wwt = torch.matmul(W_, W_.t())
    Wwt = Wwt - 2.0 * torch.diag(torch.diag(Wwt))          # self diag 1 -> -1
    max_Wwt = Wwt.max(dim=1)[0]                            # [N] per-class nearest-neighbor cosine
    Wwt_constraint = max_Wwt.clamp(-tau, tau)
    min_ang_norm_mean = -torch.acos(Wwt_constraint).mean()
    return -min_ang_norm_mean                              # == AD (>0); caller: loss += lam_atpt * AD


def compute_soc_loss(model, args):
    """SoC (CVPR 2026): Huber-based semantic orthogonal calibration.

    Penalizes class text-feature pairs whose cosine similarity exceeds a
    margin, but down-weights pairs that are semantically related according
    to the frozen zero-shot text Gram, so semantic proximity is preserved
    instead of forcing full orthogonality.
    """
    feats = F.normalize(model.textfeatures_.float(), dim=-1)
    n = feats.shape[0]
    sim = feats @ feats.t()
    with torch.no_grad():
        anchor = get_text_features_with_ctx(model, model.prompt_learner.ctx_init_state)
        anchor = F.normalize(anchor.float().detach(), dim=-1)
        gram = anchor @ anchor.t()
        semantic = torch.clamp((gram + 1.0) / 2.0, 0.0, 1.0)  # [0,1] proximity
    margin = getattr(args, "soc_margin", 0.0)
    beta = getattr(args, "soc_huber_beta", 0.2)
    alpha = getattr(args, "soc_sem_alpha", 0.5)
    weight = (1.0 - alpha * semantic).clamp(min=0.0)
    x = (sim - margin).clamp(min=0.0)  # only over-similar pairs are penalized
    huber = torch.where(x <= beta, 0.5 * x.pow(2), beta * (x - 0.5 * beta))
    off_diag = ~torch.eye(n, dtype=torch.bool, device=sim.device)
    return (weight * huber)[off_diag].mean()


def compute_arc_loss(model, args):
    """ARC-TPT: Anchor-Relative anti-Collision loss.

    Motivation (empirical): TPT/O-TPT miscalibration is driven by a few
    *localized directional collisions* -- specific class pairs whose cosine
    similarity grows well beyond its zero-shot value -- whereas existing
    geometric regularizers (orthogonality, angular diversity, SoC, M-PFT
    anchoring) are sample-agnostic and isotropic, over-constraining pairs that
    are already well separated and thus hurting discriminability.

    ARC measures geometry *relative* to the frozen zero-shot anchor and
    intervenes *asymmetrically*, only on the dangerous collision direction:

        W   = current row-normalized class text features
        W0  = detached zero-shot class text features (anchor, from ctx_init)
        G   = W W^T,  G0 = W0 W0^T          # pairwise cosine Grams
        D   = G - G0                         # relative deformation
        #   D_ij > 0  -> pair (i,j) got closer than at zero-shot (collision)
        #   D_ij < 0  -> pair got more separated (harmless)
        L_arc = mean_{i!=j} ReLU(D)^2  +  beta * mean_{i!=j} ReLU(-D)^2

    At the zero-shot point W == W0 => D == 0 => L_arc == 0, so the term is
    silent until adaptation actually deforms the geometry. Unlike M-PFT's
    symmetric, per-vector anchor angle, this is a pairwise, relative, and
    asymmetric objective: heavy penalty on collision, only a light (beta)
    regularizer on excessive separation.
    """
    feats = F.normalize(model.textfeatures_.float(), dim=-1)
    n = feats.shape[0]
    with torch.no_grad():
        anchor = get_text_features_with_ctx(model, model.prompt_learner.ctx_init_state)
        anchor = F.normalize(anchor.float().detach(), dim=-1)
    g = feats @ feats.t()
    g0 = anchor @ anchor.t()
    delta = g - g0
    off_diag = ~torch.eye(n, dtype=torch.bool, device=delta.device)
    d = delta[off_diag]
    beta = getattr(args, "arc_beta", 0.1)
    collision = torch.relu(d).pow(2).mean()
    separation = torch.relu(-d).pow(2).mean()
    return collision + beta * separation


def compute_arc_v2_loss(model, args):
    """ARC-TPT v2: anchor-relative *asymmetric bounded barrier*.

    v1 (``compute_arc_loss``) used ``ReLU(D)^2`` and was empirically silent when
    stacked on the Householder term, and collapsed when it replaced it. The
    post-step geometry diagnostics explain why and motivate this redesign:

      * One-step adaptation deforms the Gram substantially (post-step |D| up to
        ~0.33), so an anchor-relative objective does have real headroom -- the
        v1 "silence" was only a pre-step measurement artifact.
      * Collisions are a *diffuse, global* side effect of the shared-context
        update (170 distinct colliding pairs over 200 samples; collision pairs
        are NOT enriched in the sample's own posterior decision set, ~0.4-0.7x).
        Hence posterior-gated / static pair selection cannot target them; the
        regularizer must act globally, exactly as Householder does.
      * Householder works but is isotropic and unbounded: it drives EVERY pair
        toward orthogonality (G -> I), over-separating the >98% of pairs that
        never collide and tearing the natural class manifold (under lambda=18,
        separation mass ~900x collision mass; inherent neighbours 0.95 -> 0.88).

    v2 keeps the three novelty pillars (anchor-relative / asymmetric / purely
    test-time) but replaces the silent symmetric square with a one-sided,
    bounded barrier with pair-specific anchor targets:

        D = G - G0                      # relative deformation
        L_barrier = mean ReLU(D + m)^2      # anti-collision guard band (m > 0)
        L_oversep = mean ReLU(-D - s)^2     # optional cap on over-separation
        L = L_barrier + beta * L_oversep

    At init D == 0: L_barrier has gradient 2m (!= 0), so -- unlike v1 -- it
    actively separates every pair toward its own target G0_ij - m and then
    STOPS (zero gradient once D <= -m), preserving relative semantic geometry
    instead of forcing all cosines to zero. ``s > m`` defines a dead-band
    [-s, -m]; beta=0 yields a pure one-sided barrier. Global, not pair-selected,
    matching the diffuse nature of adaptation-induced collisions.
    """
    feats = F.normalize(model.textfeatures_.float(), dim=-1)
    n = feats.shape[0]
    with torch.no_grad():
        anchor = get_text_features_with_ctx(model, model.prompt_learner.ctx_init_state)
        anchor = F.normalize(anchor.float().detach(), dim=-1)
    g = feats @ feats.t()
    g0 = anchor @ anchor.t()
    delta = g - g0
    off_diag = ~torch.eye(n, dtype=torch.bool, device=delta.device)
    d = delta[off_diag]

    m = getattr(args, "arc_m", 0.05)
    barrier = torch.relu(d + m).pow(2).mean()

    s = getattr(args, "arc_sep_margin", 0.0)
    beta = getattr(args, "arc_beta", 0.1)
    if s and s > 0:
        oversep = torch.relu(-d - s).pow(2).mean()
        return barrier + beta * oversep
    return barrier


def compute_arc_v3_zeroshot_anchor(model, args, cons):
    """ARC-TPT v3: cache the per-sample zero-shot posterior anchor.

    Must be called while the tunable context is still at its init state -- the
    eval loop runs ``model.reset()`` immediately before ``test_time_tuning``, so
    ``prompt_learner.ctx == ctx_init_state`` on entry. The forward runs on the
    *original* (unaugmented) image ``args.image`` under no_grad, hence it builds
    no graph and mutates no learnable state; ``model.textfeatures_`` is merely
    reassigned to the same zero-shot features it already holds.

    Returns:
        p_zs  : [1, K] detached float32 zero-shot class posterior, identical to
                the ``--tta_steps 0`` control path for the same sample.
        g_ent : [1] detached normalized-entropy gate H(p_zs)/log K in [0, 1].
        g_lin : [1] detached (1 - confidence) gate in [0, 1].
    """
    with torch.no_grad():
        with torch.cuda.amp.autocast():
            zs_logits = model(args.image, cons, args)
        p_zs = torch.softmax(zs_logits.float(), dim=-1).detach()
        n_cls = p_zs.shape[-1]
        log_p_zs = p_zs.clamp_min(1e-9).log()
        entropy = -(p_zs * log_p_zs).sum(dim=-1)
        g_ent = (entropy / math.log(n_cls)).detach()
        g_lin = (1.0 - p_zs.max(dim=-1).values).detach()
    return p_zs, g_ent, g_lin


def compute_arc_v3_posterior_anchor_loss(model, args, cons, anchor, view_consensus=None):
    """ARC-TPT v3: uncertainty-gated zero-shot posterior KL conservation.

    Empirical premise (full Flower102, 2463 samples, paired zero-shot vs adapted
    JSONL evidence):
      * Adaptation buys +1.95 Acc but costs +1.07 ECE, and 91.5% of the ECE is
        over-confidence: entropy minimization sharpens predictions while mostly
        preserving the argmax ("prediction-preserving sharpening").
      * The per-sample drift ``KL(p_ad || p_zs)`` is strongly anti-correlated
        with zero-shot confidence (Spearman -0.81) and is 1.7x larger on wrong
        predictions, so uncertain samples drift (and over-sharpen) the most.
      * Hard-gating adaptation on uncertain samples restores ECE but sacrifices
        Acc; a soft, sample-specific anchor can keep the Acc gains instead.

    Mechanism (two-phase per-sample update; the O-TPT phase is byte-identical
    to the baseline):

        phase 1 (O-TPT):      ctx'   = step(ctx, H(p_aug) + lambda * Householder)
        phase 2 (v3 anchor):  ctx''  = step(ctx', beta * g * KL(p_ad || p_zs))

    where p_zs is the sample's own zero-shot posterior on the original view
    (cached before adaptation), p_ad is its posterior under the drifted ctx',
    and g in [0, 1] is a parameter-free uncertainty gate. The anchor cannot be
    folded into phase 1: at the init point p_ad == p_zs so the KL and its
    gradient are exactly zero (verified empirically, KL ~ 1e-5). After the
    O-TPT drift it is nonzero (~0.07-0.13 on full Flower102), so the corrective
    second step pulls the posterior back -- strongly for uncertain samples
    (g ~= 1), almost freely for confident ones (g ~= 0), preserving the Acc
    gains while attacking over-confidence ECE inside the optimization rather
    than as a post-hoc temperature fix.
    """
    p_zs, g_ent, g_lin = anchor
    with torch.cuda.amp.autocast():
        ad_logits = model(args.image, cons, args)
    log_p_ad = F.log_softmax(ad_logits.float(), dim=-1)
    p_ad = log_p_ad.exp()
    log_p_zs = p_zs.clamp_min(1e-9).log()
    # explicit KL(p_ad || p_zs): avoids the swapped-argument ambiguity of
    # F.kl_div; logit derivative i is p_i * (log(p_i/q_i) - KL(p||q)).
    kl = (p_ad * (log_p_ad - log_p_zs)).sum(dim=-1)

    # Objective variant (default "kl" keeps the original v3 loss unchanged):
    #   floor    : relu(H(p_zs) - H(p_ad)) -- penalize only sharpening below the
    #              zero-shot entropy; there is no explicit class target.
    #   viewgate : kl, but the gate is scaled by (1 - w) with
    #              w = relu(consensus[argmax p_ad] - consensus[argmax p_zs]), the
    #              confident-view consensus (phase 1, pre-update) in favour of
    #              the adapted class over the zero-shot class. View-supported
    #              flips are anchored less strongly.
    #   em_clean : control -- entropy minimization on the original view, i.e. the
    #              same clean-view gradient path without any zero-shot target.
    v3_mode = getattr(args, "arc_v3_mode", "kl")
    term = kl
    if v3_mode == "floor":
        h_zs = -(p_zs * log_p_zs).sum(dim=-1)
        h_ad = -(p_ad * log_p_ad).sum(dim=-1)
        term = F.relu(h_zs - h_ad)
    elif v3_mode == "viewgate":
        term = kl
    elif v3_mode == "em_clean":
        # control: same clean-view gradient path, no zero-shot target --
        # plain entropy minimization on the original view in phase 2
        term = -(p_ad * log_p_ad).sum(dim=-1)

    mode = getattr(args, "arc_v3_gate", "entropy")
    if mode == "linear":
        gate = g_lin
    elif mode == "none":
        gate = torch.ones_like(g_ent)
    else:
        gate = g_ent
    if v3_mode == "viewgate" and view_consensus is not None:
        a = p_ad.argmax(dim=-1)
        z = p_zs.argmax(dim=-1)
        w = (view_consensus[a] - view_consensus[z]).clamp(0.0, 1.0)
        gate = gate * (1.0 - w)
    loss = (gate * term).mean()

    _dbg = os.environ.get("ARC_V3_DEBUG")
    if _dbg:
        import json
        with open(_dbg, "a") as _vfh:
            _vfh.write(json.dumps({
                "gate": mode,
                "g_ent": float(g_ent.mean().item()),
                "g_lin": float(g_lin.mean().item()),
                "kl": float(kl.mean().item()),
                "term": float(term.mean().item()),
                "zs_conf": float(p_zs.max(dim=-1).values.mean().item()),
                "ad_conf": float(p_ad.max(dim=-1).values.mean().item()),
            }) + "\n")
    return loss


def compute_arc_v3_gate_mean(args, anchor):
    """Per-sample mean of the configured v3 uncertainty gate as a python float."""
    p_zs, g_ent, g_lin = anchor
    mode = getattr(args, "arc_v3_gate", "entropy")
    if mode == "linear":
        gate = g_lin
    elif mode == "none":
        gate = torch.ones_like(g_ent)
    else:
        gate = g_ent
    return float(gate.mean().item())


def compute_arc_geometry_stats(model, topk=5, feats=None, post=None):
    """Diagnostic only: quantify zero-shot vs adapted class-text Gram geometry.

    Returns plain python scalars (+ a few top pairs) describing the relative
    deformation D = G - G0, used to decide whether anchor-relative anti-collision
    has any headroom on top of the O-TPT Householder penalty. No gradient.
    Pass ``feats`` to measure geometry from an explicitly supplied (e.g. the
    post-optimizer-step) text feature matrix; otherwise uses model.textfeatures_.
    Pass ``post`` (a length-N class-posterior vector for the current sample) to
    additionally measure how much of the collision mass falls inside the sample's
    own top-k competing classes -- the empirical premise for posterior-gated,
    sample-adaptive selective regularization.
    """
    with torch.no_grad():
        anchor = get_text_features_with_ctx(model, model.prompt_learner.ctx_init_state)
        anchor = F.normalize(anchor.float().detach(), dim=-1)
        if feats is None:
            feats = model.textfeatures_.float()
        feats = F.normalize(feats.float(), dim=-1)
    g = (feats @ feats.t()).detach()
    g0 = (anchor @ anchor.t()).detach()
    n = g.shape[0]
    off = ~torch.eye(n, dtype=torch.bool, device=g.device)
    d = (g - g0)[off]
    g_off, g0_off = g[off], g0[off]
    pos = torch.relu(d)
    neg = torch.relu(-d)

    # map flat off-diagonal index back to (i, j) pair
    ii, jj = torch.where(off)

    def top_pairs(score_flat):
        idx = torch.topk(score_flat, k=min(topk, score_flat.numel())).indices
        return [
            [int(ii[k]), int(jj[k]), float(g0_off[k]), float(g_off[k]), float(d[k])]
            for k in idx.tolist()
        ]

    stats = {
        "g_max": float(g_off.max()),
        "g0_max": float(g0_off.max()),
        "g_mean": float(g_off.mean()),
        "g0_mean": float(g0_off.mean()),
        "delta_max": float(d.max()),
        "delta_min": float(d.min()),
        "frac_pos": float((d > 0).float().mean()),
        "collision_mse": float(pos.pow(2).mean()),
        "separation_mse": float(neg.pow(2).mean()),
        "top_g0_pairs": top_pairs(g0_off),       # inherently close zero-shot pairs
        "top_delta_pairs": top_pairs(d),         # strongest new collisions
    }

    # posterior-collision alignment: does the sample's own decision set contain
    # the pairs that actually collide during adaptation?
    if post is not None:
        post = post.detach().float().view(-1)
        total_col_mass = float(pos.sum().item()) + 1e-12
        total_sep_mass = float(neg.sum().item()) + 1e-12
        for k in (4, 8):
            topk_idx = torch.topk(post, k=min(k, post.numel())).indices
            inset = torch.zeros(n, dtype=torch.bool, device=g.device)
            inset[topk_idx] = True
            pair_in = (inset[ii] & inset[jj])
            stats["post_top%d_idx" % k] = [int(x) for x in topk_idx.tolist()]
            stats["post_top%d_prob" % k] = [float(post[x]) for x in topk_idx.tolist()]
            stats["col_mass_frac_in_top%d" % k] = float(pos[pair_in].sum().item() / total_col_mass)
            stats["sep_mass_frac_in_top%d" % k] = float(neg[pair_in].sum().item() / total_sep_mass)
            stats["pair_frac_in_top%d" % k] = float(pair_in.float().mean().item())
            stats["mean_delta_in_top%d" % k] = float(d[pair_in].mean().item()) if pair_in.any() else 0.0
            stats["g_max_in_top%d" % k] = float(g_off[pair_in].max().item()) if pair_in.any() else 0.0
    return stats


def accuracy(output, target, topk=(1,)):
    
    with torch.no_grad():
        maxk = max(topk)
        batch_size = target.size(0)

        _, pred = output.topk(maxk, 1, True, True)
        pred = pred.t()
        correct = pred.eq(target.view(1, -1).expand_as(pred))

        res = []
        for k in topk:
            correct_k = correct[:k].reshape(-1).float().sum(0, keepdim=True)
            res.append(correct_k.mul_(100.0 / batch_size))
        return res

def test_time_tuning(model, inputs, optimizer, scaler, args, cons, optim_state=None):
    output = None
    output2 = None
    single_output = None
    if args.cocoop:
        image_feature, pgen_ctx = inputs
        pgen_ctx.requires_grad = True
        optimizer = torch.optim.AdamW([pgen_ctx], args.lr)
    
    selected_idx = None
    # ARC-TPT v3: cache the sample's zero-shot posterior BEFORE any adaptation
    # step. model.reset() runs immediately before this function in the eval
    # loop, so ctx is at ctx_init_state here. No grad, no state mutation.
    arc_v3_anchor = None
    v3_view_consensus = None
    if getattr(args, "use_arc_v3", False) and 'otpt' in args.run_type:
        arc_v3_anchor = compute_arc_v3_zeroshot_anchor(model, args, cons)
    for j in range(args.tta_steps):
        if 'tpt' in args.run_type:
            with torch.cuda.amp.autocast():
                if args.cocoop:
                    #it does require prompt to tune
                    output = model((image_feature, pgen_ctx),cons,args)
                else:
                    #it doresn't because it use pre-tuned prompts                   
                    output = model(inputs,cons,args) 
                    #print("Output shape:", output.shape)
                    #Output shape: torch.Size([64, 47]) >> 64 Augmented views

                if j == 0 and getattr(args, "rival_cache", None):
                    # First row is the original view; keep it out of the vote.
                    logits = output.detach().float()
                    views, _ = select_confident_samples(logits[1:], args.selection_p)
                    args.rival_pre = (logits[:1].softmax(-1), views.softmax(-1).mean(0))
                    text = F.normalize(model.textfeatures_.detach().float(), dim=-1)
                    args.rival_neighbors = (text @ text.T).fill_diagonal_(-float("inf")).argmax(1)
                if selected_idx is not None:
                    output = output[selected_idx]
                else:
                    output, selected_idx = select_confident_samples(output, args.selection_p)
                   
                    softmax_out = torch.softmax(output,dim=-1)
                    soft_mean = torch.mean(softmax_out,dim=0)
                    v3_view_consensus = soft_mean.detach()
                                        
                    
                    number_of_class = output.shape[1]
                    
                loss = avg_entropy(output)
                if args.use_trust_region and args.lam_trust_region > 0:
                    loss = loss + args.lam_trust_region * compute_trust_region_loss(model, args)
                #getting dw value
                dw = conf_acc(output)
        else:
            loss = 0
         


        if args.two_step and 'tpt' in args.run_type:
            optimizer.zero_grad()
            # compute gradient and do SGD step
            scaler.scale(loss).backward(retain_graph=True)
            # Unscales the gradients of optimizer's assigned params in-place
            scaler.step(optimizer)
            scaler.update()
            loss = 0

            with torch.cuda.amp.autocast():
                if args.cocoop:
                    output2 = model((image_feature, pgen_ctx),cons,args)
                else:
                    output2,text_varience = model(inputs,cons,args) 

        if 'otpt' in args.run_type:
            if output == None and output2 == None:
                single_output = model(args.image)

            lambda_ = args.lambda_term

            number_of_class = output.shape[1]
            #------------------------------------------------- Householder Transform--------
            text_feature = model.textfeatures_
            # env-gated geometry diagnostic (default off; ARC_GEOM_DEBUG=path.jsonl)
            _geom_path = os.environ.get("ARC_GEOM_DEBUG")
            if _geom_path:
                import json
                _stats = compute_arc_geometry_stats(model)
                _stats["phase"] = "pre_step"
                with open(_geom_path, "a") as _fh:
                    _fh.write(json.dumps(_stats) + "\n")
            #print("text feature shape model:",text_feature.shape)
            #computing orthogonal constrained  SVD
            Wwt  =  torch.matmul(text_feature,text_feature.T)
            wwt_norm_col_HT = torch.linalg.norm(Wwt,dim=-1)
            Wwt_val_HT = wwt_norm_col_HT.mean()
            #wtW  =  torch.matmul(text_feature.T,text_feature)
            e = torch.eye(Wwt.shape[1], device=args.gpu)
            M_norm = torch.linalg.norm(Wwt, dim=0,keepdim=True)
            scaled_e = e * M_norm
            # Subtract the scaled identity matrix from Wwt
            u = Wwt - scaled_e
            u_norm = torch.linalg.norm(u, dim=-1,keepdim=True)
            #u_norm = u_norm ** 2
            # We need to expand u_norm to shape (47, 47, 1) for broadcasting
            #u_norm_exp = u_norm.unsqueeze(2)  # Shape: (1, 47, 1)
            
            #Transposing the u for batch element column and coresponding column transpose matrix multiplication
          
            v = u/u_norm
            normalized_matrix_exp = v.unsqueeze(2)  # Shape: (47, 47, 1)
            normalized_matrix_T_exp = v.unsqueeze(1)  # Shape: (47, 1, 47)
            
            # This will create a batch of 3 matrices, each of shape (47, 47)
            outer_products = normalized_matrix_exp @ normalized_matrix_T_exp  # Shape: (47, 47, 47)
            
            # Perform element-wise division of each outer product by the corresponding u_norm value
            divided_matrix = outer_products #/ u_norm_exp  # Shape: (47, 47, 47)

            # Multiply the result by 2
            scaled_matrix = 2 * divided_matrix  # Shape: (47, 47, 47)
            # Subtract the scaled result from the corresponding identity matrix for each batch
            identity_matrix_dim = e.unsqueeze(0).expand(Wwt.shape[1], -1, -1)  # Shape: (47, 47, 47)
            # Subtract from identity matrix
            transformed_matrix = identity_matrix_dim - scaled_matrix  # Shape: (47, 47, 47)
            # Reshape M so that its columns are aligned for batch multiplication
            Wwt_exp = Wwt.unsqueeze(2)  # Shape: (47, 47, 1)

            # Perform batched matrix multiplication between transformed matrix and M_exp
            Hx = torch.bmm(transformed_matrix, Wwt_exp)  # Shape: (47, 47, 1)
            
            # Reshape back the result to (3, 3) by removing the last singleton dimension
            Hx = Hx.squeeze(2)  # Shape: (47, 47)
            #print("shape of Hx:",Hx.shape)
            #print("Hx:",Hx)
            #normalizing Column wise
            #Hx_norm =torch.linalg.norm(Hx, dim=0,keepdim=True)
            #Hx = Hx/Hx_norm
            Ht_ortho = Hx - e  
            Ht_ortho_norm = torch.linalg.norm(Ht_ortho, dim=-1)
            Ht_ortho_norm_val = Ht_ortho_norm.mean()
            
            
            #-------------------------------------House holder end-----------------------------------------------          
      
            #---------------- A-TPT / SoC geometry variants replace the Householder penalty ----------------
            if getattr(args, "use_atpt", False):
                if getattr(args, "atpt_impl", "paper") == "paper":
                    # official A-TPT per-class angular term (faithful port, repo L259-269)
                    loss += args.lam_atpt * compute_atpt_paper_angular_loss(model, args)
                else:
                    # legacy in-house global-min / soft-min variant (kept for reproducing earlier ablations)
                    loss += args.lam_atpt * compute_angular_diversity_loss(model, args)
            elif getattr(args, "use_soc", False):
                loss += args.lam_soc * compute_soc_loss(model, args)
            elif getattr(args, "use_arc_v2", False) and getattr(args, "arc_replace_householder", False):
                # ARC v2 bounded asymmetric barrier replaces the Householder penalty
                loss += args.lam_arc * compute_arc_v2_loss(model, args)
            elif getattr(args, "use_arc", False) and getattr(args, "arc_replace_householder", False):
                # pure-ARC v1 ablation: anchor-relative anti-collision replaces the Householder penalty
                loss += args.lam_arc * compute_arc_loss(model, args)
            else:
                loss += (+(lambda_ * Ht_ortho_norm_val))

            # additive ARC (main configuration): keep the O-TPT Householder floor
            # and add the anchor-relative anti-collision term on top
            if getattr(args, "use_arc_v2", False) and not getattr(args, "arc_replace_householder", False):
                loss += args.lam_arc * compute_arc_v2_loss(model, args)
            elif getattr(args, "use_arc", False) and not getattr(args, "arc_replace_householder", False):
                loss += args.lam_arc * compute_arc_loss(model, args)

        if args.run_type not in ['baseline', 'baseline_cocoop', 'baseline_coop', 'baseline_ts']:
            optimizer.zero_grad()
            # compute gradient and do SGD step
            scaler.scale(loss).backward()
            # Unscales the gradients of optimizer's assigned params in-place (using the calculated gradient from the loss function to update the model parameter.)
            scaler.step(optimizer)
            scaler.update()
            # env-gated POST-step geometry: recompute class text features from the
            # updated ctx to capture the true one-step adapted geometry vs anchor.
            if os.environ.get("ARC_GEOM_DEBUG"):
                import json
                with torch.no_grad():
                    _post_feats = get_text_features_with_ctx(model, model.prompt_learner.ctx)
                    # current sample's class posterior over the confident views
                    _post = output.softmax(-1).mean(0).detach() if output is not None else None
                _stats = compute_arc_geometry_stats(model, feats=_post_feats, post=_post)
                _stats["phase"] = "post_step"
                with open(os.environ["ARC_GEOM_DEBUG"], "a") as _fh:
                    _fh.write(json.dumps(_stats) + "\n")
            #number_of_class = output.shape[1]

    # ARC-TPT v3 corrective phase (two-phase per-sample update).
    # A KL anchor folded into the single O-TPT loss would be silent: at the init
    # point p_ad == p_zs, so KL(p_ad || p_zs) == 0 and its logit gradient
    # is also exactly zero. After the O-TPT step above the ctx has drifted -- full
    # Flower102 evidence puts the post-step KL at ~0.07 (correct) / ~0.13 (wrong)
    # -- where the uncertainty-gated KL has a real gradient. This second step
    # pulls the original-view posterior back toward the cached zero-shot anchor,
    # strongly for uncertain samples (g ~= 1) and almost freely for confident
    # ones (g ~= 0). The first phase is byte-identical to the O-TPT baseline, so
    # v3 differs only by this additive anchor correction.
    if getattr(args, "use_arc_v3", False) and 'otpt' in args.run_type and args.tta_steps > 0:
        phase2_lr = None
        if getattr(args, "arc_v3_reset_opt", False) and optim_state is not None:
            # start phase 2 from a clean AdamW state: no momentum / variance from
            # phase 1 is carried into the correction step. Adam's first step is
            # scale-invariant, so under a reset beta and the gate-as-loss-weight
            # no longer set the step size; the per-sample gate is applied to the
            # phase-2 lr instead to keep the "uncertain samples are corrected
            # more strongly" semantics.
            optimizer.load_state_dict(optim_state)
            phase2_lr = (args.lr if args.arc_v3_lr is None else args.arc_v3_lr) * \
                compute_arc_v3_gate_mean(args, arc_v3_anchor)
            for _pg in optimizer.param_groups:
                _pg["lr"] = phase2_lr
        optimizer.zero_grad()
        anchor_loss = args.lam_arc_v3 * compute_arc_v3_posterior_anchor_loss(
            model, args, cons, arc_v3_anchor, v3_view_consensus)
        scaler.scale(anchor_loss).backward()
        scaler.step(optimizer)
        scaler.update()
        if phase2_lr is not None:
            for _pg in optimizer.param_groups:
                _pg["lr"] = args.lr

    if args.cocoop:
        return pgen_ctx

    return               #output_logit_norm.item(),diagonal_norm.item()


def main(args):

    set_random_seed(args.seed)

    # This codebase has only been tested under the single GPU setting
    assert args.gpu is not None
    main_worker(args.gpu, args)


def main_worker(gpu, args):
    args.gpu = gpu
    set_random_seed(args.seed)
    print("Use GPU: {} for training".format(args.gpu))

    # create model (zero-shot clip model (ViT-L/14@px336) with promptruning)
    if args.test_sets in fewshot_datasets:
        classnames = eval("{}_classes".format(args.test_sets.lower()))
    else:
        classnames = imagenet_classes
    if args.cocoop:
        model = get_cocoop(args.arch, args.test_sets, 'cpu', args.n_ctx,args.disp_cons)
        assert args.load is not None
        load_model_weight(args.load, model, "cuda:{}".format(args.gpu), args) # to load to cuda: device="cuda:{}".format(args.gpu)
        model_state = deepcopy(model.state_dict())
    else:
        model = get_coop(args.arch, args.test_sets, args.gpu, args.n_ctx,args.ctx_init,args.disp_cons)
        if args.load is not None:
            print("Use pre-trained soft prompt (CoOp) as initialization")
            #pre-trained weights
            pretrained_ctx = torch.load(args.load)['state_dict']['ctx']
            assert pretrained_ctx.size()[0] == args.n_ctx
            with torch.no_grad():
                #model.prompt_learner[0].ctx.copy_(pretrained_ctx)
                #model.prompt_learner[0].ctx_init_state = pretrained_ctx
                #Copies the pre-trained context to the model's prompt learner without gradient tracking.
                model.prompt_learner.ctx.copy_(pretrained_ctx)
                model.prompt_learner.ctx_init_state = pretrained_ctx

        model_state = None

    for name, param in model.named_parameters():
        if not args.cocoop:
            if "prompt_learner" not in name:
                param.requires_grad_(False)
        else:
            if "text_encoder" not in name:
                param.requires_grad_(False)
    
    print("=> Model created: visual backbone {}".format(args.arch))
    
    if not torch.cuda.is_available():
        print('using CPU, this will be slow')
    else:
        assert args.gpu is not None
        torch.cuda.set_device(args.gpu)
        model = model.cuda(args.gpu)

    # define optimizer
    if args.cocoop:
        optimizer = None
        optim_state = None
    else:
        trainable_param = model.prompt_learner.parameters()
        optimizer = torch.optim.AdamW(trainable_param, args.lr)
        optim_state = deepcopy(optimizer.state_dict())

    # setup automatic mixed-precision (Amp) loss scaling
    scaler = torch.cuda.amp.GradScaler(init_scale=1000)

    print('=> Using native Torch AMP. Training in mixed precision.')

    cudnn.benchmark = True

    # norm stats from clip.load()
    normalize = transforms.Normalize(mean=[0.48145466, 0.4578275, 0.40821073],
                                     std=[0.26862954, 0.26130258, 0.27577711])

    
    #pre-pare dataset
    # iterating through eval datasets
    datasets = args.test_sets.split("/")
    print('length of datset', len(datasets))
    for set_id in datasets:
          print('name id of dataset:',set_id)
          
          
    #assert len(datasets) == 1
    results = {}
    matrics = {}
    accuracy_data = {}
    ece_data = {}
    confidence_data = {}
  
    for set_id in datasets:
        accuracy_data[set_id] = []  # Initialize list for each set_id
        ece_data[set_id] = []       # Initialize list for each set_id 
        confidence_data[set_id] =[]

        if args.tpt:
            base_transform = transforms.Compose([
                transforms.Resize(args.resolution, interpolation=BICUBIC),
                transforms.CenterCrop(args.resolution)])
            preprocess = transforms.Compose([
                transforms.ToTensor(),
                normalize])
            
            if args.I_augmix:
                data_transform = AugMixAugmenter(base_transform, preprocess, n_views=args.batch_size-1, 
                                            augmix=len(set_id)>=1)
            else:
                data_transform = AugMixAugmenter(base_transform, preprocess, n_views=args.batch_size-1, 
                                            augmix=len(set_id)>1)
            batchsize = 1
        else:
            data_transform = transforms.Compose([
                transforms.Resize(args.resolution, interpolation=BICUBIC),
                transforms.CenterCrop(args.resolution),
                transforms.ToTensor(),
                normalize,
            ])
            batchsize = args.batch_size

        print("evaluating: {}".format(set_id))
        # reset the model
        # Reset classnames of custom CLIP model
        if len(set_id) > 1: 
            # fine-grained classification datasets
            classnames = eval("{}_classes".format(set_id.lower()))
            #print("classnames:",classnames)
        else:
            assert set_id in ['A', 'R', 'K', 'V', 'I']
            classnames_all = imagenet_classes
            classnames = []
            if set_id in ['A', 'R', 'V',]:
                label_mask = eval("imagenet_{}_mask".format(set_id.lower()))
                if set_id == 'R':
                    for i, m in enumerate(label_mask):
                        if m:
                            classnames.append(classnames_all[i])
                else:
                    classnames = [classnames_all[i] for i in label_mask]
            
            else:
                classnames = classnames_all
        if args.cocoop:
            model.prompt_generator.reset_classnames(classnames, args.arch)
            model = model.cpu()
            model_state = model.state_dict()
            model = model.cuda(args.gpu)
        else:
            model.reset_classnames(classnames, args.arch)

        val_dataset = build_dataset(set_id, data_transform, args.data, mode=args.dataset_mode)
        if getattr(args, "max_test_samples", None) is not None and args.max_test_samples > 0 and len(val_dataset) > args.max_test_samples:
            subset_generator = torch.Generator().manual_seed(args.seed)
            subset_idx = torch.randperm(len(val_dataset), generator=subset_generator)[:args.max_test_samples].tolist()
            val_dataset = torch.utils.data.Subset(val_dataset, subset_idx)
            print("using deterministic subset: {} samples".format(len(val_dataset)))
        print("number of test samples: {}".format(len(val_dataset)))
        val_loader = torch.utils.data.DataLoader(
                    val_dataset,
                    batch_size=batchsize, shuffle=True,
                    num_workers=args.workers, pin_memory=True)
            
        results[set_id],result_dict = test_time_adapt_eval(val_loader, model, model_state, optimizer, optim_state, scaler, args,args.disp_cons,classnames,set_id)
        #find the mean value of confidences
           
        acc, ece,bin_acc,incorrect_confidences = Calculator(result_dict)
        accuracy_data[set_id].append(acc)
        ece_data[set_id].append(ece)
        
        try:
                    print("=> Acc. on testset [{}]: @1 {}/ @5 {}".format(set_id, results[set_id][0], results[set_id][1]))
        except:
                    print("=> Acc. on testset [{}]: {}".format(set_id, results[set_id]))        

        del val_dataset, val_loader        
      
    print("======== Result Summary ========")

    dataset_ids = list(results.keys())

    if args.csv_log:
        custom_path = args.csv_log
    else:
        custom_path = os.path.join(
            os.path.dirname(os.path.abspath(__file__)),
            "log",
            "result_summary_{}sets.csv".format(len(dataset_ids)),
        )
    directory = os.path.dirname(custom_path)
    # Ensure the directory exists
    os.makedirs(directory, exist_ok=True)
    
    # Check if the file exists
    file_exists = os.path.isfile(custom_path)
    # Get the current date and time
    current_datetime = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    # Open the file in append mode if it exists, otherwise in write mode
    
    print("params: nstep	lr	bs")
    print("params: {}	    {}	{}".format(args.tta_steps, args.lr, args.batch_size))
    print("\t\t [set_id] \t\t Top-1 acc. \t\t Top-5 acc.")
    for id in results.keys():
        print("{}".format(id), end="	")
    print("\n")
    for id in results.keys():
        print("{:.2f}".format(results[id][0]), end="	")
    print("\n")

    with open(custom_path, 'a' if file_exists else 'w', newline='') as csvfile:    
        csvwriter = csv.writer(csvfile)

        if not file_exists:
            #csvwriter.writerow(["======== Result Summary ========"])
            csvwriter.writerow(["params: nstep", "lr", "bs"])
            csvwriter.writerow([current_datetime,"params: {} {} {}".format(args.tta_steps, args.lr, args.batch_size)])
            csvwriter.writerow(["", "[set_id]", "Top-1 acc.", "Top-5 acc."])

               
        # Write the dataset ids in the first row
        dataset_ids = list(results.keys())
        csvwriter.writerow(current_datetime)

        # code without text disperssion test
        csvwriter.writerow([""] + dataset_ids)
        
        # Write the Top-1 accuracies
        top1_accs = ["Top-1 acc."] + ["{:.2f}".format(results[id][0]) for id in dataset_ids]
        csvwriter.writerow(top1_accs)

        # Write the Top-5 accuracies
        top5_accs = ["Top-5 acc."] + ["{:.2f}".format(results[id][1]) for id in dataset_ids]
        csvwriter.writerow(top5_accs)  

         # Write final accuracies
        final_acc = ["Accuracy"] + ["{:.2f}".format(accuracy_data[id][0]) for id in dataset_ids]
        csvwriter.writerow(final_acc)

        # Write the ECE
        ECE = ["ECE."] + ["{:.2f}".format(ece_data[id][0]) for id in dataset_ids]
        csvwriter.writerow(ECE)   

        
def test_time_adapt_eval(val_loader, model, model_state, optimizer, optim_state, scaler, args, cons,classnames,set_id):
    batch_time = AverageMeter('Time', ':6.3f', Summary.NONE)
    top1 = AverageMeter('Acc@1', ':6.2f', Summary.AVERAGE)
    top5 = AverageMeter('Acc@5', ':6.2f', Summary.AVERAGE)

    progress = ProgressMeter(
        len(val_loader),
        [batch_time, top1, top5],
        prefix='Test: ')

    # reset model and switch to evaluate mode
    model.eval()
    if not args.cocoop: # no need to reset cocoop because it's fixed
        with torch.no_grad():
            model.reset()
    end = time.time()

    #define a softmax layer
    softmax = torch.nn.Softmax(dim=1)

    if 'otpt' in args.run_type:
        model.l2_norm_cal = True
    else:
        model.l2_norm_cal = False

    #initializing result_dictionary    
    result_dict = {'max_confidence': [], 'prediction': [], 'label': []}  
    for i, (images, target) in enumerate(val_loader):
        
        assert args.gpu is not None
        
        if isinstance(images, list):
            for k in range(len(images)):
                images[k] = images[k].cuda(args.gpu, non_blocking=True)
            image = images[0]
        else:
            if len(images.size()) > 4:
                # when using ImageNet Sampler as the dataset
                assert images.size()[0] == 1
                images = images.squeeze(0)
            images = images.cuda(args.gpu, non_blocking=True)
            image = images
        target = target.cuda(args.gpu, non_blocking=True)
        if args.tpt:
            images = torch.cat(images, dim=0)

        if 'otpt' in args.run_type:
            args.image = image

        # reset the tunable prompt to its initial state
        if not args.cocoop: # no need to reset cocoop because it's fixed
            if args.tta_steps > 0:
                with torch.no_grad():
                    model.reset()
            optimizer.load_state_dict(optim_state)
            #for each image updating the prompt parameter
            #images shape for tunning: torch.Size([64, 3, 224, 224])
            test_time_tuning(model, images, optimizer, scaler, args,cons, optim_state=optim_state)
        else:
            with torch.no_grad():
                with torch.cuda.amp.autocast():
                    image_feature, pgen_ctx = model.gen_ctx(images, args.tpt)
            optimizer = None
            #fine-tuned prompt embeddings
            pgen_ctx = test_time_tuning(model, (image_feature, pgen_ctx), optimizer, scaler, args, cons)

        # The actual inference goes here
        if args.tpt:
            if args.cocoop:
                image_feature = image_feature[0].unsqueeze(0)
        
        with torch.no_grad():
            with torch.cuda.amp.autocast():
                if args.cocoop:
                    output = model((image_feature, pgen_ctx),cons,args)
                else:
                    output = model(image,cons,args)
        
        if 'ts' not in args.run_type:
            softmax_output = softmax(output) 
        elif 'ts' in args.run_type:
            if 'ViT' in args.arch:
                softmax_output =  softmax(output/temperature_value['ViT']) #softmax(output)
            elif 'RN' in args.arch:
                softmax_output =  softmax(output/temperature_value['RN'])  #softmax(output)
            else:
                ipdb.set_trace()      

        if getattr(args, "rival_cache", None):
            import json
            z, v = args.rival_pre
            a = softmax_output.detach().float().flatten()
            with open(args.rival_cache, "a") as stream:
                stream.write(json.dumps(dict(i=i, y=target.item(), z=z.flatten().tolist(),
                    v=v.tolist(), a=a.tolist(), neighbor=args.rival_neighbors[a.argmax()].item())) + "\n")
        #maximum confidence of the softmax_output and its index
        max_confidence, max_index = torch.max(softmax_output, 1)
 
        result_dict['max_confidence'].append(max_confidence.item())
        result_dict['prediction'].append(max_index.item())
        result_dict['label'].append(target.item())    
        acc1, acc5 = accuracy(output, target, topk=(1, 5))
        #print("accuracy acc1:",acc1)        
        top1.update(acc1[0], image.size(0))
        top5.update(acc5[0], image.size(0))

        # env-gated per-sample calibration diagnostic: join prediction uncertainty,
        # correctness and adapted class-text geometry in one ordered JSONL record.
        # Used to test the adaptive-strength premise (do uncertain/colliding samples
        # drive ECE?). Read-only; ARC_CAL_DEBUG=path.jsonl.
        if os.environ.get("ARC_CAL_DEBUG") and 'otpt' in args.run_type:
            import json
            with torch.no_grad():
                _p = softmax_output.detach().float().view(-1)
                _ent = float((-(_p.clamp_min(1e-9) * _p.clamp_min(1e-9).log())).sum().item())
                _top2 = torch.topk(_p, k=2).values
                _margin = float((_top2[0] - _top2[1]).item())
                _gs = compute_arc_geometry_stats(model)
            _rec = {
                "conf": float(max_confidence.item()),
                "correct": bool(int(max_index.item()) == int(target.item())),
                "entropy": _ent,
                "margin": _margin,
                "delta_max": _gs["delta_max"],
                "collision_mse": _gs["collision_mse"],
                "frac_pos": _gs["frac_pos"],
                "g_max": _gs["g_max"],
                "label": int(target.item()),
                "pred": int(max_index.item()),
            }
            # optional full-posterior dump for faithful posterior-anchor simulation
            # (ARC_POST_DEBUG=1); keeps default jsonl compact when unset.
            if os.environ.get("ARC_POST_DEBUG"):
                _rec["post"] = [float(x) for x in _p.cpu().tolist()]
            with open(os.environ["ARC_CAL_DEBUG"], "a") as _cfh:
                _cfh.write(json.dumps(_rec) + "\n")

        # measure elapsed time
        batch_time.update(time.time() - end)
        end = time.time()

        if (i+1) % args.print_freq == 0:
            progress.display(i)

    num_classes = output.shape[0]
    
    progress.display_summary()
    
    return [top1.avg, top5.avg], result_dict


temperature_value = {'ViT': 1.16, 'RN': 1.15} #for temperature scaling experiments 

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Test-time Prompt Tuning')
    parser.add_argument('data', metavar='DIR', help='path to dataset root')
    parser.add_argument('--test_sets', type=str, default='A/R/V/K/I', help='test dataset (multiple datasets split by slash)')
    parser.add_argument('--csv_log',type=str,help='path to save the CSV summary')
    parser.add_argument('--dataset_mode', type=str, default='test', help='which split to use: train/val/test')
    parser.add_argument('-a', '--arch', metavar='ARCH', default='RN50')
    parser.add_argument('--resolution', default=224, type=int, help='CLIP image resolution')
    parser.add_argument('-j', '--workers', default=4, type=int, metavar='N',
                        help='number of data loading workers (default: 4)')
    parser.add_argument('-b', '--batch-size', default=64, type=int, metavar='N')
    parser.add_argument('--lr', '--learning-rate', default=5e-3, type=float,
                        metavar='LR', help='initial learning rate', dest='lr')
    parser.add_argument('-p', '--print-freq', default=200, type=int,
                        metavar='N', help='print frequency (default: 10)')
    parser.add_argument('--gpu', default=1, type=int,
                        help='GPU id to use.')
    parser.add_argument('--tpt', action='store_true', default=False, help='run test-time prompt tuning')
    parser.add_argument('--selection_p', default=0.1, type=float, help='confidence selection percentile')
    parser.add_argument('--tta_steps', default=1, type=int, help='test-time-adapt steps')
    parser.add_argument('--n_ctx', default=4, type=int, help='number of tunable tokens')
    parser.add_argument('--ctx_init', default=None, type=str, help='init tunable prompts')
    parser.add_argument('--cocoop', action='store_true', default=False, help="use cocoop's output as prompt initialization")
    parser.add_argument('--load', default=None, type=str, help='path to a pre-trained coop/cocoop')
    parser.add_argument('--seed', type=int, default=0)

    # added args for c-tpt --------------------------------
    parser.add_argument('--lambda_term' , type=float, default=0.0, help='lambda for c-tpt')
    parser.add_argument('--disp_cons' , type=int, nargs='+',default=[18.0],help='List of display constants')
    parser.add_argument('--run_type' , type=str, default='baseline_tpt', choices=['baseline', 'tpt', 'tpt_otpt', 'tpt_ts'])
    parser.add_argument('--two_step', action='store_true', default=False, help='two step training')
    parser.add_argument('--I_augmix', action='store_true', default=False, help='augmix for I')
    parser.add_argument('--use_trust_region', action='store_true', default=False, help='add trust-region drift penalty on top of original O-TPT')
    parser.add_argument('--lam_trust_region', type=float, default=0.0, help='weight for trust-region drift penalty')
    parser.add_argument('--trust_region_mode', type=str, default='ctx', choices=['ctx', 'text', 'both'], help='trust-region penalty space')
    # A-TPT (ICLR 2026) angular diversity args --------------------------------
    parser.add_argument('--rival_cache', default=None, help='export pre-update clean/view probabilities and nearest text rival for paired evaluation')
    parser.add_argument('--max_test_samples', type=int, default=None, help='evaluate a deterministic subset for quick smoke experiments')
    parser.add_argument('--use_atpt', action='store_true', default=False, help='replace O-TPT Householder penalty with A-TPT angular diversity')
    parser.add_argument('--lam_atpt', type=float, default=0.0, help='weight for the angular diversity term (L = L_TPT + lam_atpt * (-min_angle))')
    parser.add_argument('--atpt_softmin_temp', type=float, default=0.0, help='soft-min temperature for the min pairwise angle; 0 uses hard min')
    parser.add_argument('--atpt_impl', type=str, default='paper', choices=['paper', 'legacy'], help='paper=official per-class angular term (A-TPT repo L259-269); legacy=earlier global/soft-min in-house variant')
    parser.add_argument('--atpt_tau', type=float, default=0.99999, help='tau clamp for the official A-TPT angular constraint (official tau_term)')
    # SoC (CVPR 2026) Huber semantic orthogonal args ------------------------
    parser.add_argument('--use_soc', action='store_true', default=False, help='replace O-TPT Householder penalty with SoC Huber semantic orthogonality')
    parser.add_argument('--lam_soc', type=float, default=0.0, help='weight for the SoC Huber term')
    parser.add_argument('--soc_margin', type=float, default=0.0, help='cosine-similarity margin; only pairs above it are penalized')
    parser.add_argument('--soc_huber_beta', type=float, default=0.2, help='Huber transition threshold')
    parser.add_argument('--soc_sem_alpha', type=float, default=0.5, help='semantic proximity down-weight strength in [0,1]')
    # ARC-TPT: anchor-relative asymmetric anti-collision args ---------------
    parser.add_argument('--use_arc', action='store_true', default=False, help='enable anchor-relative anti-collision (ARC) term')
    parser.add_argument('--lam_arc', type=float, default=0.0, help='weight for the ARC term (L = base + lam_arc * L_arc)')
    parser.add_argument('--arc_beta', type=float, default=0.1, help='asymmetry coeff: relative weight of separation vs collision penalty (0 = collision-only)')
    parser.add_argument('--arc_replace_householder', action='store_true', default=False, help='ablation: replace the O-TPT Householder penalty with ARC instead of adding on top')
    # ARC-TPT v2: anchor-relative asymmetric bounded barrier args ------------
    parser.add_argument('--use_arc_v2', action='store_true', default=False, help='enable ARC v2 one-sided bounded anchor barrier (global, non-silent)')
    parser.add_argument('--arc_m', type=float, default=0.05, help='v2 anti-collision guard band: push each pair to G0 - arc_m')
    parser.add_argument('--arc_sep_margin', type=float, default=0.0, help='v2 over-separation cap s (>arc_m enables the dead-band term); 0 disables')
    # ARC-TPT v3: uncertainty-gated zero-shot posterior KL conservation ------
    parser.add_argument('--use_arc_v3', action='store_true', default=False, help='enable v3 per-sample zero-shot posterior KL anchor (additive on O-TPT)')
    parser.add_argument('--lam_arc_v3', type=float, default=0.0, help='weight beta for the v3 corrective anchor step after the O-TPT update: beta * g * KL(p_ad || p_zs)')
    parser.add_argument('--arc_v3_gate', type=str, default='entropy', choices=['entropy', 'linear', 'none'], help='v3 uncertainty gate: normalized entropy H/logK (default), 1-confidence, or constant 1')
    parser.add_argument('--arc_v3_mode', type=str, default='kl', choices=['kl', 'floor', 'viewgate', 'em_clean'], help='v3 phase-2 objective: kl=posterior KL to zero-shot (original v3); floor=penalize only sharpening below zero-shot entropy; viewgate=kl with view-supported flips anchored less; em_clean=control, entropy minimization on the original view')
    parser.add_argument('--arc_v3_reset_opt', action='store_true', default=False, help='v3 phase-2 starts from a clean AdamW state (no momentum carry-over from phase 1)')
    parser.add_argument('--arc_v3_lr', type=float, default=None, help='v3 phase-2 base lr when --arc_v3_reset_opt is on (default: --lr); multiplied by the per-sample gate')
    # ------------------------------------------------

    args = parser.parse_args()
    
    if 'otpt' not in args.run_type:
        args.lambda_term = 0.0

    #result_dict = {'max_confidence': [], 'prediction': [], 'label': []}
    main(args)
    #acc, ece = Calculator(result_dict)
