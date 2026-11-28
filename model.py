import contextlib

import timm
import torch
import torch.nn as nn
import torch.nn.functional as F

import config


def _disable_cuda_amp(tensor: torch.Tensor):
    if tensor.is_cuda:
        return torch.amp.autocast("cuda", enabled=False)
    return contextlib.nullcontext()


class SafeGeM(nn.Module):
    def __init__(self, p: float = 3.0, eps: float = 1e-6):
        super().__init__()
        self.p = nn.Parameter(torch.ones(1) * p)
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        with _disable_cuda_amp(x):
            x_pos = F.relu(x.float()).clamp(min=self.eps)
            p = self.p.float().clamp(min=1.0, max=6.0)
            pooled = F.avg_pool2d(
                x_pos.pow(p), kernel_size=(x_pos.size(-2), x_pos.size(-1))
            )
            return pooled.pow(1.0 / p).flatten(1)


class CustomScratchCNN(nn.Module):
    def __init__(self):
        super().__init__()
        channels = [3, 32, 64, 128, 256, 512]
        blocks = []
        for in_c, out_c in zip(channels[:-1], channels[1:]):
            blocks.append(
                nn.Sequential(
                    nn.Conv2d(in_c, out_c, kernel_size=3, padding=1, bias=False),
                    nn.BatchNorm2d(out_c),
                    nn.SiLU(inplace=True),
                    nn.Conv2d(out_c, out_c, kernel_size=3, padding=1, bias=False),
                    nn.BatchNorm2d(out_c),
                    nn.SiLU(inplace=True),
                    nn.MaxPool2d(kernel_size=2, stride=2),
                )
            )
        self.features = nn.Sequential(*blocks)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(512, 1),
        )

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor | None]:
        feat = self.pool(self.features(x)).flatten(1)
        return {"bin_logit": self.head(feat).squeeze(-1), "species_logit": None}


class SnakeClassifier(nn.Module):
    def __init__(
        self,
        backbone_name: str,
        num_species: int,
        dual_head: bool = True,
        pretrained: bool = True,
        drop_path_rate: float = config.DROP_PATH_RATE,
        grad_checkpointing: bool = False,
    ):
        super().__init__()
        self.dual_head = dual_head
        self.backbone_name = backbone_name

        create_kwargs = dict(
            pretrained=pretrained,
            num_classes=0,
            global_pool="",
        )
        if drop_path_rate > 0:
            create_kwargs["drop_path_rate"] = drop_path_rate

        self.backbone = timm.create_model(backbone_name, **create_kwargs)
        if grad_checkpointing and hasattr(self.backbone, "set_grad_checkpointing"):
            self.backbone.set_grad_checkpointing(True)

        feat_dim = self.backbone.num_features

        if dual_head:
            self.gem = SafeGeM(p=3.0)
            pooled_dim = feat_dim * 2
            self.norm = nn.LayerNorm(pooled_dim)
            self.species_head = nn.Sequential(
                nn.Dropout(0.2),
                nn.Linear(pooled_dim, num_species),
            )
            self.toxicity_head = nn.Sequential(
                nn.Linear(pooled_dim, 512),
                nn.SiLU(inplace=True),
                nn.Dropout(0.3),
                nn.Linear(512, 1),
            )
        else:
            self.norm = nn.LayerNorm(feat_dim)
            self.toxicity_head = nn.Sequential(
                nn.Dropout(0.2),
                nn.Linear(feat_dim, 1),
            )

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor | None]:
        fmap = self.backbone.forward_features(x)
        gap = F.adaptive_avg_pool2d(fmap, 1).flatten(1)

        if self.dual_head:
            feat = self.norm(torch.cat([gap, self.gem(fmap)], dim=1))
            bin_logit = self.toxicity_head(feat).squeeze(-1)
            species_logit = self.species_head(feat)
            return {"bin_logit": bin_logit, "species_logit": species_logit}

        feat = self.norm(gap)
        bin_logit = self.toxicity_head(feat).squeeze(-1)
        return {"bin_logit": bin_logit, "species_logit": None}


class BinaryHeadWrapper(nn.Module):
    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)["bin_logit"].unsqueeze(-1)


def create_model(
    arch: str,
    num_species: int,
    dual_head: bool,
    pretrained: bool = True,
    grad_checkpointing: bool = False,
) -> tuple[nn.Module, tuple[float, float, float], tuple[float, float, float]]:
    default_mean = (0.485, 0.456, 0.406)
    default_std = (0.229, 0.224, 0.225)

    if arch == "custom_cnn":
        return CustomScratchCNN(), default_mean, default_std

    arch_map = {
        "resnet50": ("resnet50.a1_in1k", 0.0),
        "convnextv2_tiny": (config.TINY_BACKBONE, config.DROP_PATH_RATE),
        "convnextv2_base": (config.BASE_BACKBONE, config.DROP_PATH_RATE),
        "efficientnetv2_m": (config.ENSEMBLE_BACKBONE, config.DROP_PATH_RATE),
    }
    if arch not in arch_map:
        raise ValueError(
            f"Unknown arch '{arch}'. Expected one of {list(arch_map) + ['custom_cnn']}."
        )

    backbone_name, dpr = arch_map[arch]
    model = SnakeClassifier(
        backbone_name=backbone_name,
        num_species=num_species,
        dual_head=dual_head,
        pretrained=pretrained,
        drop_path_rate=dpr,
        grad_checkpointing=grad_checkpointing,
    )
    data_cfg = timm.data.resolve_model_data_config(model.backbone)
    return model, tuple(data_cfg["mean"]), tuple(data_cfg["std"])


class StandardBinaryLoss(nn.Module):
    def forward(
        self, outputs: dict, y_bin: torch.Tensor, y_sp: torch.Tensor
    ) -> torch.Tensor:
        with _disable_cuda_amp(outputs["bin_logit"]):
            return F.binary_cross_entropy_with_logits(
                outputs["bin_logit"].float(), y_bin.float()
            )


class ClinicalDualHeadLoss(nn.Module):
    def __init__(
        self,
        venomous_mask: list[int],
        pos_weight: float = config.FOCAL_POS_WEIGHT,
        gamma: float = config.FOCAL_GAMMA,
        label_smoothing: float = config.LABEL_SMOOTHING,
        lambda_species: float = config.LAMBDA_SPECIES,
        lambda_consistency: float = config.LAMBDA_CONSISTENCY,
    ):
        super().__init__()
        self.register_buffer(
            "venomous_mask", torch.tensor(venomous_mask, dtype=torch.float32)
        )
        self.pos_weight = pos_weight
        self.gamma = gamma
        self.eps = label_smoothing
        self.lambda_species = lambda_species
        self.lambda_consistency = lambda_consistency

    def _cost_sensitive_species_ce(
        self, sp_logits: torch.Tensor, y_sp: torch.Tensor
    ) -> torch.Tensor:
        valid = y_sp >= 0
        if not valid.any():
            return sp_logits.sum() * 0.0

        logits = sp_logits[valid]
        targets = y_sp[valid]

        v_mask = self.venomous_mask.unsqueeze(0)
        y_is_ven = self.venomous_mask[targets].unsqueeze(1)

        ven_aff = v_mask * 0.6
        harm_aff = (1.0 - v_mask) * 0.8 + v_mask * 0.6
        aff = torch.where(y_is_ven > 0.5, ven_aff, harm_aff)
        aff.scatter_(1, targets.unsqueeze(1), 0.0)
        aff = aff / aff.sum(dim=1, keepdim=True).clamp(min=1e-6)

        soft_targets = aff * self.eps
        soft_targets.scatter_(1, targets.unsqueeze(1), 1.0 - self.eps)

        log_probs = F.log_softmax(logits, dim=-1)
        return -(soft_targets * log_probs).sum(dim=-1).mean()

    def forward(
        self, outputs: dict, y_bin: torch.Tensor, y_sp: torch.Tensor
    ) -> torch.Tensor:
        with _disable_cuda_amp(outputs["bin_logit"]):
            bin_logit = outputs["bin_logit"].float()
            sp_logit = outputs["species_logit"].float()
            y_bin_f = y_bin.float()

            bce = F.binary_cross_entropy_with_logits(
                bin_logit, y_bin_f, reduction="none"
            )
            pt = torch.exp(-bce)
            focal = ((1.0 - pt) ** self.gamma) * bce
            w = torch.where(y_bin_f > 0.5, self.pos_weight, 1.0)
            loss_bin = (w * focal).mean()

            loss_sp = self._cost_sensitive_species_ce(sp_logit, y_sp)

            p_sp = F.softmax(sp_logit, dim=-1)
            p_agg = (
                (p_sp * self.venomous_mask).sum(dim=-1).clamp(1e-6, 1.0 - 1e-6).detach()
            )
            loss_cons = F.binary_cross_entropy_with_logits(bin_logit, p_agg)

            return (
                loss_bin
                + self.lambda_species * loss_sp
                + self.lambda_consistency * loss_cons
            )
