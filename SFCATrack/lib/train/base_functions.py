import torch
from torch.utils.data.distributed import DistributedSampler

from lib.train.dataset import (
    Lasot, Got10k, MSCOCOSeq, ImagenetVID, TrackingNet,
    Lasot_lmdb, Got10k_lmdb, MSCOCOSeq_lmdb,
    ImagenetVID_lmdb, TrackingNet_lmdb,
    VisEvent, LasHeR, DepthTrack, LUART_Dataset,
)
from lib.train.data import (
    sampler, opencv_loader, processing, LTRLoader,
)
import lib.train.data.transforms as tfm
from lib.utils.misc import is_main_process


def update_settings(settings, cfg):
    settings.print_interval = cfg.TRAIN.PRINT_INTERVAL

    settings.search_area_factor = {
        "template": cfg.DATA.TEMPLATE.FACTOR,
        "search": cfg.DATA.SEARCH.FACTOR,
    }
    settings.output_sz = {
        "template": cfg.DATA.TEMPLATE.SIZE,
        "search": cfg.DATA.SEARCH.SIZE,
    }
    settings.center_jitter_factor = {
        "template": cfg.DATA.TEMPLATE.CENTER_JITTER,
        "search": cfg.DATA.SEARCH.CENTER_JITTER,
    }
    settings.scale_jitter_factor = {
        "template": cfg.DATA.TEMPLATE.SCALE_JITTER,
        "search": cfg.DATA.SEARCH.SCALE_JITTER,
    }

    settings.grad_clip_norm = cfg.TRAIN.GRAD_CLIP_NORM
    settings.print_stats = None
    settings.batchsize = cfg.TRAIN.BATCH_SIZE
    settings.scheduler_type = cfg.TRAIN.SCHEDULER.TYPE
    settings.fix_bn = getattr(cfg.TRAIN, "FIX_BN", False)


def names2datasets(
    name_list: list,
    settings,
    image_loader,
    min_bias=0,
    max_bias=0,
    train_phase=None,
):
    assert isinstance(name_list, list)

    supported_names = {
        "LASOT",
        "GOT10K_vottrain",
        "GOT10K_votval",
        "GOT10K_train_full",
        "GOT10K_official_val",
        "COCO17",
        "VID",
        "TRACKINGNET",
        "DepthTrack_train",
        "DepthTrack_val",
        "LasHeR_all",
        "LasHeR_train",
        "LasHeR_val",
        "VisEvent",
        "LUART_train",
        "LUART_test",
    }

    datasets = []

    for name in name_list:
        if name not in supported_names:
            raise ValueError("Unsupported dataset: {}".format(name))

        if name == "DepthTrack_train":
            dataset = DepthTrack(
                settings.env.depthtrack_dir,
                dtype="rgbcolormap",
                split="train",
            )

        elif name == "DepthTrack_val":
            dataset = DepthTrack(
                settings.env.depthtrack_dir,
                dtype="rgbcolormap",
                split="val",
            )

        elif name == "LasHeR_all":
            dataset = LasHeR(
                settings.env.lasher_dir,
                dtype="rgbrgb",
                split="all",
            )

        elif name == "LasHeR_train":
            dataset = LasHeR(
                settings.env.lasher_train_dir,
                dtype="rgbrgb",
                split="train",
            )

        elif name == "LasHeR_val":
            dataset = LasHeR(
                settings.env.lasher_test_dir,
                dtype="rgbrgb",
                split="val",
            )

        elif name == "VisEvent":
            dataset = VisEvent(
                settings.env.visevent_dir,
                dtype="rgbrgb",
                split="train",
            )

        elif name == "LUART_train":
            dataset = LUART_Dataset(
                settings.env.luart_dir,
                dtype="rgbrgb_notalign_1",
                split="train",
                min_bias=min_bias,
                max_bias=max_bias,
                train_phase=train_phase,
            )

        elif name == "LUART_test":
            # 保留原验证集构建方式。
            dataset = LUART_Dataset(
                settings.env.luart_dir,
                dtype="rgbrgb_notalign_1",
                split="test",
            )

        elif name == "LASOT":
            if settings.use_lmdb:
                dataset = Lasot_lmdb(
                    settings.env.lasot_lmdb_dir,
                    split="train",
                    image_loader=image_loader,
                )
            else:
                dataset = Lasot(
                    settings.env.lasot_dir,
                    split="train",
                    image_loader=image_loader,
                )

        elif name in (
            "GOT10K_vottrain",
            "GOT10K_votval",
            "GOT10K_train_full",
        ):
            split = {
                "GOT10K_vottrain": "vottrain",
                "GOT10K_votval": "votval",
                "GOT10K_train_full": "train_full",
            }[name]

            if settings.use_lmdb:
                dataset = Got10k_lmdb(
                    settings.env.got10k_lmdb_dir,
                    split=split,
                    image_loader=image_loader,
                )
            else:
                dataset = Got10k(
                    settings.env.got10k_dir,
                    split=split,
                    image_loader=image_loader,
                )

        elif name == "GOT10K_official_val":
            if settings.use_lmdb:
                raise ValueError(
                    "GOT10K_official_val does not support LMDB"
                )
            dataset = Got10k(
                settings.env.got10k_val_dir,
                split=None,
                image_loader=image_loader,
            )

        elif name == "COCO17":
            if settings.use_lmdb:
                dataset = MSCOCOSeq_lmdb(
                    settings.env.coco_lmdb_dir,
                    version="2017",
                    image_loader=image_loader,
                )
            else:
                dataset = MSCOCOSeq(
                    settings.env.coco_dir,
                    version="2017",
                    image_loader=image_loader,
                )

        elif name == "VID":
            if settings.use_lmdb:
                dataset = ImagenetVID_lmdb(
                    settings.env.imagenet_lmdb_dir,
                    image_loader=image_loader,
                )
            else:
                dataset = ImagenetVID(
                    settings.env.imagenet_dir,
                    image_loader=image_loader,
                )

        elif name == "TRACKINGNET":
            if settings.use_lmdb:
                dataset = TrackingNet_lmdb(
                    settings.env.trackingnet_lmdb_dir,
                    image_loader=image_loader,
                )
            else:
                dataset = TrackingNet(
                    settings.env.trackingnet_dir,
                    image_loader=image_loader,
                )

        datasets.append(dataset)

    return datasets


def build_dataloaders(cfg, settings):
    train_phase = cfg.TRAIN.PROMPT.TYPE

    # 偏移监督使用原图坐标，MSEE 阶段关闭两处水平翻转。
    msee_training = train_phase in (
        "att_moe_phase1",
        "att_moe_phase2",
        "att_moe_phase3",
    )
    flip_probability = 0.0 if msee_training else 0.5

    transform_joint = tfm.Transform(
        tfm.ToGrayscale(probability=0.05),
        tfm.RandomHorizontalFlip(probability=flip_probability),
    )

    transform_train = tfm.Transform(
        tfm.ToTensorAndJitter(0.2),
        tfm.RandomHorizontalFlip_Norm(
            probability=flip_probability
        ),
        tfm.Normalize(
            mean=cfg.DATA.MEAN,
            std=cfg.DATA.STD,
        ),
    )

    transform_val = tfm.Transform(
        tfm.ToTensor(),
        tfm.Normalize(
            mean=cfg.DATA.MEAN,
            std=cfg.DATA.STD,
        ),
    )

    data_processing_train = processing.SFCAProcessing(
        search_area_factor=settings.search_area_factor,
        output_sz=settings.output_sz,
        center_jitter_factor=settings.center_jitter_factor,
        scale_jitter_factor=settings.scale_jitter_factor,
        mode="sequence",
        loader_mode="train",
        transform=transform_train,
        joint_transform=transform_joint,
        settings=settings,
    )

    data_processing_val = processing.SFCAProcessing(
        search_area_factor=settings.search_area_factor,
        output_sz=settings.output_sz,
        center_jitter_factor=settings.center_jitter_factor,
        scale_jitter_factor=settings.scale_jitter_factor,
        mode="sequence",
        loader_mode="val",
        transform=transform_val,
        joint_transform=transform_joint,
        settings=settings,
    )

    bias_min = cfg.TRAIN.BIAS_MIN
    bias_max = cfg.TRAIN.BIAS_MAX

    settings.num_template = getattr(
        cfg.DATA.TEMPLATE, "NUMBER", 1
    )
    settings.num_search = getattr(
        cfg.DATA.SEARCH, "NUMBER", 1
    )

    sampler_mode = getattr(
        cfg.DATA, "SAMPLER_MODE", "causal"
    )
    train_cls = getattr(cfg.TRAIN, "TRAIN_CLS", False)

    print("sampler_mode", sampler_mode)

    dataset_train = sampler.TrackingSampler(
        datasets=names2datasets(
            cfg.DATA.TRAIN.DATASETS_NAME,
            settings,
            opencv_loader,
            min_bias=bias_min,
            max_bias=bias_max,
            train_phase=train_phase,
        ),
        p_datasets=cfg.DATA.TRAIN.DATASETS_RATIO,
        samples_per_epoch=cfg.DATA.TRAIN.SAMPLE_PER_EPOCH,
        max_gap=cfg.DATA.MAX_SAMPLE_INTERVAL,
        bias_min=bias_min,
        bias_max=bias_max,
        num_search_frames=settings.num_search,
        num_template_frames=settings.num_template,
        processing=data_processing_train,
        frame_sample_mode=sampler_mode,
        train_cls=train_cls,
    )

    train_sampler = (
        DistributedSampler(dataset_train)
        if settings.local_rank != -1
        else None
    )
    shuffle = settings.local_rank == -1

    loader_train = LTRLoader(
        "train",
        dataset_train,
        training=True,
        batch_size=cfg.TRAIN.BATCH_SIZE,
        shuffle=shuffle,
        num_workers=cfg.TRAIN.NUM_WORKER,
        drop_last=True,
        stack_dim=1,
        sampler=train_sampler,
    )

    if cfg.DATA.VAL.DATASETS_NAME[0] is None:
        loader_val = None
    else:
        dataset_val = sampler.TrackingSampler(
            datasets=names2datasets(
                cfg.DATA.VAL.DATASETS_NAME,
                settings,
                opencv_loader,
            ),
            p_datasets=cfg.DATA.VAL.DATASETS_RATIO,
            samples_per_epoch=cfg.DATA.VAL.SAMPLE_PER_EPOCH,
            max_gap=cfg.DATA.MAX_SAMPLE_INTERVAL,
            bias_min=bias_min,
            bias_max=bias_max,
            num_search_frames=settings.num_search,
            num_template_frames=settings.num_template,
            processing=data_processing_val,
            frame_sample_mode=sampler_mode,
            train_cls=train_cls,
        )

        val_sampler = (
            DistributedSampler(dataset_val)
            if settings.local_rank != -1
            else None
        )

        loader_val = LTRLoader(
            "val",
            dataset_val,
            training=False,
            batch_size=cfg.TRAIN.BATCH_SIZE,
            num_workers=cfg.TRAIN.NUM_WORKER,
            drop_last=True,
            stack_dim=1,
            sampler=val_sampler,
            epoch_interval=cfg.TRAIN.VAL_EPOCH_INTERVAL,
        )

    return loader_train, loader_val


def get_optimizer_scheduler(net, cfg):
    train_type = getattr(cfg.TRAIN.PROMPT, "TYPE", "")
    expert_index = int(getattr(cfg.TRAIN, "EXPERT_INDEX", 0))

    def select_trainable(predicate):
        # 显式设置全部参数，避免继承上一阶段的 requires_grad。
        for name, parameter in net.named_parameters():
            parameter.requires_grad = bool(predicate(name))

        parameters = [
            parameter
            for parameter in net.parameters()
            if parameter.requires_grad
        ]

        if not parameters:
            raise ValueError(
                "No trainable parameters selected for '{}'".format(
                    train_type
                )
            )

        return parameters

    if train_type == "att_base":
        # 冻结整个 MSEE，只训练跟踪骨干、CMAF 和定位头。
        parameters = select_trainable(
            lambda name: (
                "offset_pred" not in name
                and (
                    "backbone" in name
                    or "box_head" in name
                )
            )
        )

        # 保留公开旧版 att_base 的统一学习率。
        param_dicts = [{"params": parameters}]

    elif train_type == "att_moe_phase1":
        parameters = select_trainable(
            lambda name: (
                "offset_pred.feature_extractor." in name
                or "offset_pred.moe.shared_expert." in name
                or "offset_pred.moe.mlp_head." in name
            )
        )
        param_dicts = [{"params": parameters}]

    elif train_type == "att_moe_phase2":
        model = net.module if hasattr(net, "module") else net
        moe = model.offset_pred.moe
        total_experts = len(moe.experts)

        # 优先使用配置；没有配置时使用模型自身的启用数量。
        active_experts = int(
            getattr(
                cfg.MODEL,
                "ACTIVE_EXPERTS",
                getattr(moe, "active_experts", total_experts),
            )
        )

        if not 1 <= active_experts <= total_experts:
            raise ValueError(
                "ACTIVE_EXPERTS must be between 1 and {}, got {}".format(
                    total_experts, active_experts
                )
            )

        if not 0 <= expert_index < active_experts:
            raise ValueError(
                "EXPERT_INDEX must be between 0 and {}, got {}".format(
                    active_experts - 1, expert_index
                )
            )

        expert_prefix = "offset_pred.moe.experts.{}.".format(
            expert_index
        )

        if not any(
            expert_prefix in name
            for name, _ in net.named_parameters()
        ):
            raise ValueError(
                "No parameters found for expert {}".format(
                    expert_index
                )
            )

        # 只训练当前尺度专家和偏移头。
        parameters = select_trainable(
            lambda name: (
                expert_prefix in name
                or "offset_pred.moe.mlp_head." in name
            )
        )
        param_dicts = [{"params": parameters}]

    elif train_type == "att_moe_phase3":
        # 冻结特征提取器和所有专家，只训练路由器、偏移头。
        parameters = select_trainable(
            lambda name: (
                "offset_pred.moe.router." in name
                or "offset_pred.moe.mlp_head." in name
            )
        )
        param_dicts = [{"params": parameters}]

    elif train_type == "bat":
        parameters = select_trainable(
            lambda name: "offset_pred" in name
        )
        param_dicts = [{"params": parameters}]

    else:
        # 保留其他训练类型的原有参数分组方式。
        param_dicts = [
            {
                "params": [
                    p for n, p in net.named_parameters()
                    if "backbone" not in n and p.requires_grad
                ]
            },
            {
                "params": [
                    p for n, p in net.named_parameters()
                    if "backbone" in n and p.requires_grad
                ],
                "lr": (
                    cfg.TRAIN.LR
                    * cfg.TRAIN.BACKBONE_MULTIPLIER
                ),
            },
        ]

    if is_main_process():
        total_num = sum(
            p.numel() for p in net.parameters()
        )
        trainable_num = sum(
            p.numel()
            for p in net.parameters()
            if p.requires_grad
        )

        print(
            "Total parameters:",
            total_num,
            "Trainable parameters:",
            trainable_num,
        )

        for name, parameter in net.named_parameters():
            if parameter.requires_grad:
                print(name, parameter.numel())

    if cfg.TRAIN.OPTIMIZER == "ADAMW":
        optimizer = torch.optim.AdamW(
            param_dicts,
            lr=cfg.TRAIN.LR,
            weight_decay=cfg.TRAIN.WEIGHT_DECAY,
        )
    else:
        raise ValueError("Unsupported Optimizer")

    if cfg.TRAIN.SCHEDULER.TYPE == "step":
        lr_scheduler = torch.optim.lr_scheduler.StepLR(
            optimizer,
            cfg.TRAIN.LR_DROP_EPOCH,
        )
    elif cfg.TRAIN.SCHEDULER.TYPE == "Mstep":
        lr_scheduler = torch.optim.lr_scheduler.MultiStepLR(
            optimizer,
            milestones=cfg.TRAIN.SCHEDULER.MILESTONES,
            gamma=cfg.TRAIN.SCHEDULER.GAMMA,
        )
    else:
        raise ValueError("Unsupported scheduler")

    return optimizer, lr_scheduler
