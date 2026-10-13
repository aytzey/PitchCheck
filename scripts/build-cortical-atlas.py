#!/usr/bin/env python3
"""Rebuild the bundled atlas from two locally downloaded, pinned annotations."""
import argparse
import hashlib
import json
import struct
from pathlib import Path

import numpy as np

COMMIT = "634f676630929a71297852d01dd92a287103e861"
SOURCE_PATH = "stable_projects/brain_parcellation/Schaefer2018_LocalGlobal/Parcellations/FreeSurfer5.3/fsaverage5/label"
HASHES = {"lh": "b19c45830f473c802db40171d6af745950edccd614d58f1cf5a25d1b2aa6adce",
          "rh": "49f7fa5960baca9b291557499a125eb242f3dd17001cc41e5d345d69d3f30c86"}
NETWORKS = ["medial_wall", "visual", "somatomotor", "dorsal_attention", "salience_ventral_attention",
            "limbic", "control", "default"]
ABBREVIATIONS = {"Vis": 1, "SomMot": 2, "DorsAttn": 3, "SalVentAttn": 4,
                 "Limbic": 5, "Cont": 6, "Default": 7}


def annotation_networks(path, hemisphere):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != HASHES[hemisphere]:
        raise ValueError("Annotation hash does not match the pinned source")
    position = 0

    def integer():
        nonlocal position
        value = struct.unpack_from(">i", raw, position)[0]
        position += 4
        return value

    def string():
        nonlocal position
        length = integer()
        value = raw[position:position + length].rstrip(b"\0").decode()
        position += length
        return value

    count = integer()
    pairs = np.frombuffer(raw, dtype=">i4", count=count * 2, offset=position).reshape(count, 2)
    position += count * 8
    if count != 10242 or not np.array_equal(pairs[:, 0], np.arange(count)):
        raise ValueError("Expected ordered fsaverage5 vertices")
    if integer() != 1 or integer() != -2:
        raise ValueError("Expected annotation color table version 2")
    integer()  # maximum table index
    string()  # source table name
    table = {}
    for _ in range(integer()):
        integer()
        name = string()
        r, g, b, _ = [integer() for _ in range(4)]
        network = ABBREVIATIONS[name.split("_")[2]] if name.startswith("7Networks_") else 0
        table[r + (g << 8) + (b << 16)] = network
    return np.array([table[int(label)] for label in pairs[:, 1]], dtype=np.uint8)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("left", type=Path)
    parser.add_argument("right", type=Path)
    parser.add_argument("--output", type=Path, default=Path("tribe_service/assets"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    labels = np.concatenate([annotation_networks(args.left, "lh"), annotation_networks(args.right, "rh")])
    asset = args.output / "schaefer100_yeo7_fsaverage5.npy"
    np.save(asset, labels, allow_pickle=False)
    provenance = {"atlas_id": "schaefer2018_100_yeo7_fsaverage5_v1", "asset": asset.name,
                  "asset_sha256": hashlib.sha256(asset.read_bytes()).hexdigest(), "networks": NETWORKS,
                  "vertex_order": "left_then_right_fsaverage5", "vertices_per_hemisphere": 10242,
                  "source_commit": COMMIT, "license": "MIT (CBIG-LICENSE.txt)",
                  "sources": [{"hemisphere": hemi, "sha256": HASHES[hemi],
                               "url": f"https://github.com/ThomasYeoLab/CBIG/blob/{COMMIT}/{SOURCE_PATH}/{hemi}.Schaefer2018_100Parcels_7Networks_order.annot"}
                              for hemi in ("lh", "rh")],
                  "model_order_source": "https://github.com/facebookresearch/tribev2/blob/af58661791a351a448a489042a28f6c37e1c14b7/tribev2/utils_fmri.py"}
    (args.output / "cortical_atlas.json").write_text(json.dumps(provenance, indent=2) + "\n")


if __name__ == "__main__":
    main()
