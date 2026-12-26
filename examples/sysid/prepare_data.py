"""Extract only the numerical signals used by the offline cable demo."""

import argparse
import hashlib
from pathlib import Path

import numpy as np

SOURCE_SHA256 = "c50ee9bf5e07f71f749057eba2d9b45890f7407e559a73b2c93086b88eb6f05b"
DATA = Path(__file__).with_name("insertion.npz")


def extract(source: Path, destination: Path):
    if hashlib.sha256(source.read_bytes()).hexdigest() != SOURCE_SHA256:
        raise ValueError("Expected the original November 21 insertion_replay.npz")
    with np.load(source, allow_pickle=False) as data:
        selected = {
            k: data[k]
            for k in (
                "time_s",
                "robotA_tcp_pose_sampled",
                "robotA_reference_pose",
                "initial_loaded_qpos",
                "rest_qpos",
                "pipe_mouth_base",
                "pipe_entry_rotation",
            )
        }
        np.savez_compressed(
            destination,
            **selected,
            measured_force=data["axia_corrected_sensor_base"][:, :3],
            archived_force=data["sim_wrench_grasp_base"][:, :3],
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    extract(parser.parse_args().source, DATA)
