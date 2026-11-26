"""Cascade RoI heads (model.cascade), after Cascade R-CNN (Cai & Vasconcelos, CVPR 2018), following
detectron2's CascadeROIHeads.

On the local test set AP50 is ~0.36 but AP75 ~0.09: RTS are found but outlined loosely. Each box stage
refines the previous stage's boxes and is trained at a stricter IoU:

    proposals -> stage 0 (IoU 0.5) -> stage 1 (IoU 0.6) -> stage 2 (IoU 0.7) -> final boxes -> mask head

Training:
    stage 0 samples RoIs as torchvision does; later stages relabel the refined boxes, without resampling.
    RoI features pass their gradient on at 1 / n_stages, so the backbone gets about the same RoI gradient
    as with a single stage.
    The mask head trains on stage 0's foreground RoIs (IoU >= 0.5), so the strict last stage cannot
    starve it early in training.
Inference:
    score = mean of the stages' class probabilities, box = the last stage's output, masks on those boxes.
    Filtering and NMS are torchvision's postprocess_detections, so the thresholds match Mask R-CNN.

There is one foreground class, so every stage refines with the class-1 box deltas.
`from_roi_heads` turns existing RoIHeads into cascade ones in place, adding the extra stages' heads.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models.detection.roi_heads as tv_roi_heads
from torchvision.models.detection._utils import BoxCoder, Matcher
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor, TwoMLPHead
from torchvision.models.detection.roi_heads import RoIHeads, fastrcnn_loss, maskrcnn_inference
from torchvision.ops import box_iou, clip_boxes_to_image, remove_small_boxes


class CascadeRoIHeads(RoIHeads):
    @classmethod
    def from_roi_heads(cls, heads: RoIHeads, ious, reg_weights) -> "CascadeRoIHeads":
        if len(ious) != len(reg_weights) or len(ious) < 2:
            raise ValueError(f"model.cascade_ious and cascade_reg_weights need one entry per stage (>= 2), "
                             f"got {ious} and {reg_weights}")
        if heads.box_predictor.cls_score.out_features != 2:
            raise ValueError("model.cascade supports one foreground class (model.num_classes=2)")
        heads.__class__ = cls
        heads.stage_matchers = [Matcher(float(i), float(i), allow_low_quality_matches=False) for i in ious]
        heads.stage_coders = [BoxCoder(tuple(float(w) for w in ws)) for ws in reg_weights]
        heads.proposal_matcher, heads.box_coder = heads.stage_matchers[0], heads.stage_coders[0]
        rep = heads.box_head.fc7.out_features
        heads.later_box_heads = nn.ModuleList(TwoMLPHead(heads.box_head.fc6.in_features, rep)
                                              for _ in ious[1:])
        heads.later_box_predictors = nn.ModuleList(FastRCNNPredictor(rep, 2) for _ in ious[1:])
        return heads

    @property
    def n_stages(self) -> int:
        return len(self.stage_coders)

    def _run_stage(self, k: int, features, boxes, image_shapes):
        """(class_logits, box_deltas) of stage k for `boxes`."""
        x = self.box_roi_pool(features, boxes, image_shapes)
        if self.training:                                 # same value, gradient scaled by 1 / n_stages
            x = x / self.n_stages + x.detach() * (self.n_stages - 1) / self.n_stages
        if k == 0:
            return self.box_predictor(self.box_head(x))
        return self.later_box_predictors[k - 1](self.later_box_heads[k - 1](x))

    def _refine(self, k: int, deltas: torch.Tensor, boxes, image_shapes) -> list[torch.Tensor]:
        """Boxes after stage k, detached and clipped. In training, degenerate boxes are dropped:
        a zero-sized box would give a non-finite regression target at the next stage."""
        decoded = self.stage_coders[k].decode(deltas[:, 4:8].detach(), boxes)[:, 0]
        out = []
        for b, shape in zip(decoded.split([len(b) for b in boxes]), image_shapes):
            b = clip_boxes_to_image(b, shape)
            out.append(b[remove_small_boxes(b, 1e-2)] if self.training else b)
        return out

    def _label(self, k: int, boxes, targets) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        """(labels, regression targets) of `boxes` at stage k's IoU threshold."""
        labels, matched_gt = [], []
        for b, t in zip(boxes, targets):
            gt = t["boxes"].to(b.dtype)
            if not gt.numel() or not b.numel():           # the matcher refuses empty inputs
                labels.append(torch.zeros(len(b), dtype=torch.int64, device=b.device))
                matched_gt.append(b.new_zeros((len(b), 4)))
                continue
            idx = self.stage_matchers[k](box_iou(gt, b))
            lab = t["labels"][idx.clamp(min=0)].to(torch.int64)
            lab[idx == Matcher.BELOW_LOW_THRESHOLD] = 0
            labels.append(lab)
            matched_gt.append(gt[idx.clamp(min=0)])
        return labels, list(self.stage_coders[k].encode(matched_gt, boxes))

    def forward(self, features, proposals, image_shapes, targets=None):
        losses, result, probs = {}, [], []
        boxes, labels, regression_targets = proposals, None, None
        if self.training:
            boxes, matched_idxs, labels, regression_targets = self.select_training_samples(proposals, targets)
            first_boxes, first_labels = boxes, labels         # the mask head trains on these

        for k in range(self.n_stages):
            if k:
                boxes = self._refine(k - 1, deltas, boxes, image_shapes)
                if self.training:
                    labels, regression_targets = self._label(k, boxes, targets)
            logits, deltas = self._run_stage(k, features, boxes, image_shapes)
            if self.training:
                # fastrcnn_loss divides by the box count: nothing left this stage would give NaN
                cls, reg = (fastrcnn_loss(logits, deltas, labels, regression_targets) if len(logits)
                            else (logits.sum() * 0, deltas.sum() * 0))
                suffix = f"_{k}" if k else ""
                losses[f"loss_classifier{suffix}"], losses[f"loss_box_reg{suffix}"] = cls, reg
            else:
                probs.append(F.softmax(logits, -1))

        if self.training:
            mask_boxes, pos_matched_idxs = [], []
            for b, lab, m in zip(first_boxes, first_labels, matched_idxs):
                pos = torch.where(lab > 0)[0]
                mask_boxes.append(b[pos])
                pos_matched_idxs.append(m[pos])
        else:
            boxes = self._refine(self.n_stages - 1, deltas, boxes, image_shapes)
            # torchvision's filtering on the final boxes: zero deltas keep them, softmax(log p) = p
            mean_probs = torch.stack(probs).mean(0)
            final, scores, classes = self.postprocess_detections(mean_probs.log(), torch.zeros_like(deltas),
                                                                 boxes, image_shapes)
            result = [{"boxes": b, "labels": c, "scores": s} for b, c, s in zip(final, classes, scores)]
            mask_boxes = final

        mask_logits = self.mask_predictor(self.mask_head(self.mask_roi_pool(features, mask_boxes, image_shapes)))
        if self.training:
            # looked up at call time: models/boundary.py swaps this function during forward
            losses["loss_mask"] = tv_roi_heads.maskrcnn_loss(mask_logits, mask_boxes, [t["masks"] for t in targets],
                                                             [t["labels"] for t in targets], pos_matched_idxs)
        else:
            for mask_prob, r in zip(maskrcnn_inference(mask_logits, [r["labels"] for r in result]), result):
                r["masks"] = mask_prob
        return result, losses
