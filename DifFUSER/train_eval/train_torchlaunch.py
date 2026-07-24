import argparse
import os
import random
import time

import numpy as np
import torch
from mmcv import Config
from torchpack.environ import auto_set_run_dir, set_run_dir
from torchpack.utils.config import configs
from mmdet3d.apis import train_model
from mmdet3d.datasets import build_dataset
from mmdet3d.models import build_model
from mmdet3d.utils import get_root_logger, recursive_eval


def setup(rank, world_size):
    print(f"Setting up distributed environment: rank {rank}, world size {world_size}")
    os.environ['MASTER_ADDR'] = 'localhost' # actual ip-address of the master
    os.environ['MASTER_PORT'] = '29500'
    torch.distributed.init_process_group("nccl", rank=rank, world_size=world_size)

def cleanup():
    print("Cleaning up distributed environment.")
    torch.distributed.destroy_process_group()

def main():
    print("Starting main process.")
    parser = argparse.ArgumentParser()
    parser.add_argument("--local_rank", type=int, default=0)
    parser.add_argument("config", metavar="FILE", help="config file")
    parser.add_argument("--run-dir", metavar="DIR", help="run directory")
    args, opts = parser.parse_known_args()
    args.local_rank = int(os.environ.get('LOCAL_RANK', 0))
    world_size =torch.cuda.device_count()
    setup(args.local_rank, world_size)

    print("Loading configuration.")
    configs.load(args.config, recursive=True)
    configs.update(opts)
    print("####configs####")

    cfg = Config(recursive_eval(configs), filename=args.config)

    torch.backends.cudnn.benchmark = cfg.cudnn_benchmark
    torch.cuda.set_device(args.local_rank)
    print('####local_rank####')

    if args.run_dir is None:
        args.run_dir = auto_set_run_dir()
    else:
        set_run_dir(args.run_dir)
    cfg.run_dir = args.run_dir

    # dump config
    cfg.dump(os.path.join(cfg.run_dir, "configs.yaml"))

    # init the logger before other steps
    timestamp = time.strftime("%Y%m%d_%H%M%S", time.localtime())
    log_file = os.path.join(cfg.run_dir, f"{timestamp}.log")
    logger = get_root_logger(log_file=log_file)

    # log some basic info
    logger.info(f"Config:\n{cfg}")

    # set random seeds
    if cfg.seed is not None:
        logger.info(
            f"Set random seed to {cfg.seed}, "
            f"deterministic mode: {cfg.deterministic}"
        )
        random.seed(cfg.seed)
        np.random.seed(cfg.seed)
        torch.manual_seed(cfg.seed)
        if cfg.deterministic:
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False

    print("Building dataset.")
    datasets = [build_dataset(cfg.data.train)]

    print("Building model.")

    model = build_model(cfg.model)
    model.init_weights()
    if cfg.get("sync_bn", False):
        model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(model)

    model.cuda(args.local_rank)

    logger.info(f"Model:\n{model}")
    print("Starting training process.")
    train_model(
        model,
        datasets,
        cfg,
        distributed=True,
        validate=True,
        timestamp=timestamp
    )

    cleanup()


if __name__ == "__main__":
    main()
# RDMAV_FORK_SAFE=1 python -m torch.distributed.launch  --nproc_per_node=4  --use_env  train_eval/train.py  configs/nuscenes/det/transfusion/secfpn/camera+lidar/swint_v0p075/diffuser-cam640.yaml  --model.encoders.camera.backbone.init_cfg.checkpoint pretrained/swint-nuimages-pretrained.pth  --load_from pretrained/lidar-only-det.pth  --run-dir runs/test
