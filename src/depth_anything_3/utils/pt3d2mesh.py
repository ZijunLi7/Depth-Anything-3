import glob, os, torch
from depth_anything_3.api import DepthAnything3

import os

import numpy as np
from numpy.typing import NDArray
import open3d as o3d
from torch import Tensor
import utils3d

def create_edge_mask(depth_map, threshold=0.1):
    edge_mask = utils3d.depth_map_edge(depth_map, rtol=threshold)
    depth_map[edge_mask.astype(bool)] = 0
    return depth_map

class TSDFMeshExtrator:
    def __init__(
        self,
        depth_trunc: float = 4.0,
        voxel_length: float | None = None,
        sdf_trunc: float | None = None,
        mesh_res: int = 1024,
        clean_depth: bool = False,
    ) -> None:
        voxel_length = depth_trunc / mesh_res if voxel_length is None else voxel_length
        sdf_trunc = 5.0 * voxel_length if sdf_trunc is None else sdf_trunc

        self._depth_trunc = depth_trunc
        self._voxel_length = voxel_length
        self._sdf_trunc = 5.0 * voxel_length
        self._clean_depth = clean_depth

        self._volume = o3d.pipelines.integration.ScalableTSDFVolume(
            voxel_length=self._voxel_length,
            sdf_trunc=self._sdf_trunc,
            color_type=o3d.pipelines.integration.TSDFVolumeColorType.RGB8,
        )

    def add_frame(
        self,
        rgb: NDArray,
        depth: NDArray,
        intrinsics: NDArray,
        extrinsics: NDArray,
    ) -> None:
        rgb = np.asarray(rgb, dtype=np.uint8, order="C")
        depth = np.asarray(depth, dtype=np.float32, order="C")
        if self._clean_depth:
            depth = create_edge_mask(depth)
        
        # Ensure depth is contiguous
        # rgb = np.ascontiguousarray(rgb)
        # depth = np.ascontiguousarray(depth)

        rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
            o3d.geometry.Image(rgb),
            o3d.geometry.Image(depth),
            depth_scale=1.0,
            depth_trunc=self._depth_trunc,
            convert_rgb_to_intensity=False,
        )

        intrinsics = intrinsics.astype(np.float64)

        intrinsics = o3d.camera.PinholeCameraIntrinsic(
            depth.shape[1],
            depth.shape[0],
            intrinsics[0, 0],
            intrinsics[1, 1],
            intrinsics[0, 2],
            intrinsics[1, 2],
        )
        
        extrinsics = extrinsics.astype(np.float64)
        extrinsics = np.concatenate((extrinsics, np.array([[0, 0, 0, 1]])), axis=0)

        self._volume.integrate(rgbd, intrinsics, extrinsics)

    def extract_and_save(self, path: str) -> None:
        base_dir = os.path.dirname(path)
        os.makedirs(base_dir, exist_ok=True)

        mesh = self._volume.extract_triangle_mesh()
        o3d.io.write_triangle_mesh(path, mesh)

if __name__ == "__main__":
    device = torch.device("cuda")
    model = DepthAnything3.from_pretrained("depth-anything/DA3NESTED-GIANT-LARGE")
    model = model.to(device=device)
    example_path = "assets/examples/temp_traj1_img"
    images = sorted(glob.glob(os.path.join(example_path, "*.png")))
    prediction = model.inference(images)

    conf_thresh = 0.1
    valid_mask = prediction.conf > conf_thresh
    prediction.depth = prediction.depth * valid_mask
    depth_thresh = np.percentile(prediction.depth[prediction.depth > 0], 90)

    MeshExtractor = TSDFMeshExtrator(
        depth_trunc=depth_thresh,
        voxel_length=0.04,
        mesh_res=1024,
        clean_depth=True,
    )

    for i in range(len(images)):
        MeshExtractor.add_frame(
            rgb=prediction.processed_images[i],
            depth=prediction.depth[i],
            intrinsics=prediction.intrinsics[i],
            extrinsics=prediction.extrinsics[i],
        )

    save_path = "outputs/pt3d2mesh_traj1.ply"
    MeshExtractor.extract_and_save(save_path)

    