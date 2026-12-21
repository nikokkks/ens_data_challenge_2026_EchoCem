"""Lanceur d'entrainement Hydra SAM3 avec sauvegarde Drive event-driven."""

from __future__ import annotations

import glob
import logging
import os
import random
import re
import shutil
import sys
import threading
import traceback
import types
from argparse import ArgumentParser
from copy import deepcopy
from pathlib import Path

import torch
from tqdm import tqdm

from echocem.models.sam3.transforms import register_vflip_alias

os.environ["HYDRA_FULL_ERROR"] = "1"

_VALID_CKPT_RE = re.compile(r"^checkpoint_\d+\.pt$")
_NUM_CKPT_RE = re.compile(r"checkpoint_(\d+)\.pt$")


def _ckpt_num(path: str) -> int:
    m = _NUM_CKPT_RE.search(os.path.basename(path))
    return int(m.group(1)) if m else 0


def _move_one(src: str, dst_dir: str, prefix: str = "Q") -> bool:
    """Deplacement atomique d'un checkpoint vers le repertoire cible."""
    stem = os.path.basename(src)
    basename = re.sub(r"checkpoint_(\d+)\.pt$", rf"checkpoint_{prefix}\1.pt", stem)
    dst = os.path.join(dst_dir, basename)
    tmp = os.path.join("/tmp", basename + ".part")
    try:
        shutil.copy2(src, tmp)
        shutil.move(tmp, dst)
        os.remove(src)
        size_mb = os.path.getsize(dst) / 1e6
        logging.info(f"[ckpt-watcher] deplace {basename} ({size_mb:.0f} Mo) -> {dst_dir}")
        return True
    except Exception as exc:
        logging.warning(f"[ckpt-watcher] echec {basename} : {exc}")
        if os.path.exists(tmp):
            try:
                os.remove(tmp)
            except OSError:
                pass
        return False


def _ckpt_watcher(
    src_dir: str,
    dst_dir: str,
    trigger: threading.Event,
    stop: threading.Event,
) -> None:
    os.makedirs(dst_dir, exist_ok=True)
    done: set[str] = set()
    logging.info(f"[ckpt-watcher] demarre : {src_dir} -> {dst_dir}")

    while not stop.is_set():
        trigger.wait(timeout=30.0)
        trigger.clear()
        if stop.is_set():
            break

        raw = glob.glob(os.path.join(src_dir, "checkpoint_*.pt"))
        candidates = [
            p for p in set(raw) if _VALID_CKPT_RE.match(os.path.basename(p)) and p not in done
        ]
        for src in sorted(candidates, key=_ckpt_num):
            if _move_one(src, dst_dir):
                done.add(src)

    raw = glob.glob(os.path.join(src_dir, "checkpoint_*.pt"))
    candidates = [p for p in raw if _VALID_CKPT_RE.match(os.path.basename(p)) and p not in done]
    for src in sorted(candidates, key=_ckpt_num):
        _move_one(src, dst_dir)

    logging.info("[ckpt-watcher] arrete.")


def _start_watcher(
    ckpt_dir: str, dst_dir: str
) -> tuple[threading.Thread, threading.Event, threading.Event]:
    stop = threading.Event()
    trigger = threading.Event()
    thread = threading.Thread(
        target=_ckpt_watcher,
        args=(ckpt_dir, dst_dir, trigger, stop),
        daemon=True,
        name="ckpt-watcher",
    )
    thread.start()
    return thread, trigger, stop


def _stop_watcher(
    thread: threading.Thread,
    trigger: threading.Event,
    stop: threading.Event,
    timeout: float = 120.0,
) -> None:
    stop.set()
    trigger.set()
    thread.join(timeout=timeout)


def _add_pythonpath_to_sys_path() -> None:
    pypath = os.environ.get("PYTHONPATH", "")
    if pypath:
        sys.path = pypath.split(":") + sys.path


def single_proc_run(local_rank: int, main_port: int, cfg, world_size: int, drive_ckpt_dir: str | None) -> None:
    """Processus GPU unique avec watcher optionnel des checkpoints."""
    from hydra.utils import instantiate
    from sam3.train.utils.train_utils import register_omegaconf_resolvers

    register_vflip_alias()

    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = str(main_port)
    os.environ["RANK"] = str(local_rank)
    os.environ["LOCAL_RANK"] = str(local_rank)
    os.environ["WORLD_SIZE"] = str(world_size)
    try:
        register_omegaconf_resolvers()
    except Exception as exc:
        logging.info(exc)

    trainer = instantiate(cfg.trainer, _recursive_=False)

    ckpt_dir = os.path.join(cfg.launcher.experiment_log_dir, "checkpoints")
    watcher_thread = watcher_trigger = watcher_stop = None

    if local_rank == 0 and drive_ckpt_dir:
        if "/content/drive" in drive_ckpt_dir and not os.path.ismount("/content/drive"):
            logging.warning("[ckpt-watcher] /content/drive non monte -> watcher desactive.")
        else:
            watcher_thread, watcher_trigger, watcher_stop = _start_watcher(ckpt_dir, drive_ckpt_dir)
            original_save = trainer.__class__.save_checkpoint

            def _patched_save(self_trainer, epoch, checkpoint_names=None):
                result = original_save(self_trainer, epoch, checkpoint_names)
                watcher_trigger.set()
                logging.info(f"[ckpt-watcher] trigger pose apres epoch {epoch}")
                return result

            trainer.save_checkpoint = types.MethodType(_patched_save, trainer)

    try:
        trainer.run()
    finally:
        if watcher_thread is not None:
            watcher_trigger.set()
            _stop_watcher(watcher_thread, watcher_trigger, watcher_stop)


def single_node_runner(cfg, main_port: int, drive_ckpt_dir: str | None) -> None:
    assert cfg.launcher.num_nodes == 1
    num_proc = cfg.launcher.gpus_per_node
    torch.multiprocessing.set_start_method("spawn", force=True)
    if num_proc == 1:
        single_proc_run(0, main_port, cfg, num_proc, drive_ckpt_dir)
    else:
        torch.multiprocessing.start_processes(
            single_proc_run,
            args=(main_port, cfg, num_proc, drive_ckpt_dir),
            nprocs=num_proc,
            start_method="spawn",
        )


def _format_exception(exc: Exception, limit: int = 20) -> str:
    tb_str = "".join(traceback.format_tb(exc.__traceback__, limit=limit))
    return f"{type(exc).__name__}: {exc}\nTraceback:\n{tb_str}"


def run_training(args) -> None:
    import submitit
    from hydra import compose, initialize_config_dir, initialize_config_module
    from hydra.utils import instantiate
    from iopath.common.file_io import g_pathmgr
    from omegaconf import OmegaConf
    from sam3.train.utils.train_utils import makedir, register_omegaconf_resolvers

    register_vflip_alias()
    register_omegaconf_resolvers()

    cfg_path = Path(args.config)
    if cfg_path.is_file():
        with initialize_config_dir(config_dir=str(cfg_path.resolve().parent), version_base="1.2"):
            cfg = compose(config_name=cfg_path.stem)
    else:
        with initialize_config_module("sam3.train", version_base="1.2"):
            cfg = compose(config_name=args.config)

    if cfg.launcher.experiment_log_dir is None:
        cfg.launcher.experiment_log_dir = os.path.join(os.getcwd(), "sam3_logs", cfg_path.stem)

    print("###################### Train App Config ####################")
    print(OmegaConf.to_yaml(cfg))
    print("############################################################")

    _add_pythonpath_to_sys_path()
    makedir(cfg.launcher.experiment_log_dir)
    with g_pathmgr.open(os.path.join(cfg.launcher.experiment_log_dir, "config.yaml"), "w") as f:
        f.write(OmegaConf.to_yaml(cfg))

    cfg_resolved = OmegaConf.create(OmegaConf.to_container(cfg, resolve=False))
    with g_pathmgr.open(os.path.join(cfg.launcher.experiment_log_dir, "config_resolved.yaml"), "w") as f:
        f.write(OmegaConf.to_yaml(cfg_resolved, resolve=True))

    submitit_conf = cfg.get("submitit", None)
    assert submitit_conf is not None, "Missing submitit config"

    cfg.launcher.gpus_per_node = args.num_gpus if args.num_gpus is not None else cfg.launcher.gpus_per_node
    cfg.launcher.num_nodes = args.num_nodes if args.num_nodes is not None else cfg.launcher.num_nodes
    submitit_conf.use_cluster = (
        args.use_cluster if args.use_cluster is not None else submitit_conf.use_cluster
    )

    if not submitit_conf.use_cluster:
        cfg.launcher.num_nodes = 1
        main_port = random.randint(submitit_conf.port_range[0], submitit_conf.port_range[1])
        single_node_runner(cfg, main_port, args.drive_ckpt_dir)
        return

    class SubmititRunner(submitit.helpers.Checkpointable):
        def __init__(self, port: int, runner_cfg):
            self.cfg = runner_cfg
            self.port = port

        def __call__(self):
            job_env = submitit.JobEnvironment()
            _add_pythonpath_to_sys_path()
            register_vflip_alias()
            os.environ["MASTER_ADDR"] = job_env.hostnames[0]
            os.environ["MASTER_PORT"] = str(self.port)
            os.environ["RANK"] = str(job_env.global_rank)
            os.environ["LOCAL_RANK"] = str(job_env.local_rank)
            os.environ["WORLD_SIZE"] = str(job_env.num_tasks)
            register_omegaconf_resolvers()
            resolved = OmegaConf.create(OmegaConf.to_container(self.cfg, resolve=False))
            try:
                instantiate(resolved.trainer, _recursive_=False).run()
            except Exception as exc:
                logging.error(_format_exception(exc))
                raise

    submitit_dir = os.path.join(cfg.launcher.experiment_log_dir, "submitit_logs")
    executor = submitit.AutoExecutor(folder=submitit_dir)
    job_kwargs = {
        "timeout_min": 60 * submitit_conf.timeout_hour,
        "name": getattr(submitit_conf, "name", cfg_path.stem),
        "slurm_partition": args.partition or submitit_conf.get("partition"),
        "gpus_per_node": cfg.launcher.gpus_per_node,
        "tasks_per_node": cfg.launcher.gpus_per_node,
        "cpus_per_task": submitit_conf.cpus_per_task,
        "nodes": cfg.launcher.num_nodes,
        "slurm_additional_parameters": {
            "exclude": " ".join(submitit_conf.get("exclude_nodes", [])),
        },
    }
    if args.account or submitit_conf.get("account"):
        job_kwargs["slurm_additional_parameters"]["account"] = args.account or submitit_conf.get("account")
    if args.qos or submitit_conf.get("qos"):
        job_kwargs["slurm_additional_parameters"]["qos"] = args.qos or submitit_conf.get("qos")
    if submitit_conf.get("mem_gb") is not None:
        job_kwargs["mem_gb"] = submitit_conf.mem_gb
    elif submitit_conf.get("mem") is not None:
        job_kwargs["slurm_mem"] = submitit_conf.mem

    executor.update_parameters(**job_kwargs)
    main_port = random.randint(submitit_conf.port_range[0], submitit_conf.port_range[1])
    job = executor.submit(SubmititRunner(main_port, deepcopy(cfg)))
    print(f"Submitit Job ID: {job.job_id}")


def parse_args(argv: list[str] | None = None):
    parser = ArgumentParser(description="Lanceur d'entrainement SAM3 EchoCem.")
    parser.add_argument(
        "-c",
        "--config",
        default="configs/sam3/aug_aspect_preserve.yaml",
        type=str,
        help="Chemin vers un YAML local (configs/sam3/*.yaml) ou nom Hydra sam3.train.",
    )
    parser.add_argument("--use-cluster", type=int, default=0)
    parser.add_argument("--partition", type=str, default=None)
    parser.add_argument("--account", type=str, default=None)
    parser.add_argument("--qos", type=str, default=None)
    parser.add_argument("--num-gpus", type=int, default=1)
    parser.add_argument("--num-nodes", type=int, default=1)
    parser.add_argument(
        "--drive-ckpt-dir",
        type=str,
        default=None,
        help="Dossier cible optionnel (ex: /content/drive/MyDrive) pour deplacer les checkpoints.",
    )
    args = parser.parse_args(argv)
    args.use_cluster = bool(args.use_cluster) if args.use_cluster is not None else None
    return args


def main(argv: list[str] | None = None) -> None:
    run_training(parse_args(argv))
