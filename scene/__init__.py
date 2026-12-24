#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use 
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#

import os
import random
import json
from utils.system_utils import searchForMaxIteration
from scene.dataset_readers import sceneLoadTypeCallbacks
from scene.gaussian_model import GaussianModel
from arguments import ModelParams
import torch
from utils.camera_utils import cameraList_from_camInfos, camera_to_JSON

class Scene:

    gaussians : GaussianModel

    def __init__(self, args : ModelParams, gaussians : GaussianModel, camera_lr: float=0.0, load_iteration=None, shuffle=True, resolution_scales=[2, 1, 0], resize_to_orig=False):
        """b
        :param path: Path to colmap scene main folder.
        """
        self.model_path = args.model_path
        self.loaded_iter = None
        self.gaussians = gaussians

        if load_iteration:
            if load_iteration == -1:
                self.loaded_iter = searchForMaxIteration(os.path.join(self.model_path, "point_cloud"))
            else:
                self.loaded_iter = load_iteration
            print("Loading trained model at iteration {}".format(self.loaded_iter))

        self.train_cameras = {}
        self.test_cameras = {}
        self.resolution_scales = resolution_scales   # 不同分辨率比例列表
        self.cur_resolution = 0  # 当前分辨率索引(从最低分辨率开始)


        if 'SMVP3D' in args.source_path and os.path.exists(os.path.join(args.source_path, "cameras.npz")):
            print("Found SMVP3D data format!")
            scene_info = sceneLoadTypeCallbacks["SMVP3D"](args.source_path, args.white_background, args.eval)
        elif os.path.exists(os.path.join(args.source_path, "cameras.npz")):
            print("Found cameras.npz file, assuming REALWORLD data format!")
            scene_info = sceneLoadTypeCallbacks["REALWORLD"](args.source_path, args.white_background, args.eval)
        else:
            assert False, "Could not recognize scene type!"

        if not self.loaded_iter:
            # with open(scene_info.ply_path, 'rb') as src_file, open(os.path.join(self.model_path, "input.ply") , 'wb') as dest_file:
            #     dest_file.write(src_file.read())
            json_cams = []
            camlist = []
            if scene_info.test_cameras:
                camlist.extend(scene_info.test_cameras)
            if scene_info.train_cameras:
                camlist.extend(scene_info.train_cameras)
            for id, cam in enumerate(camlist):
                json_cams.append(camera_to_JSON(id, cam))
            with open(os.path.join(self.model_path, "cameras.json"), 'w') as file:
                json.dump(json_cams, file)
            del camlist

        if shuffle:
            random.shuffle(scene_info.train_cameras)  # Multi-res consistent random shuffling
            random.shuffle(scene_info.test_cameras)  # Multi-res consistent random shuffling

        self.cameras_extent = scene_info.nerf_normalization["radius"]

        print(f"Loading cameras: {len(scene_info.train_cameras)} for training and {len(scene_info.test_cameras)} for testing")
        # print('train views:', [i.uid for i in scene_info.train_cameras])
        # print('test views:', [i.uid for i in scene_info.test_cameras])
        # for resolution_scale in resolution_scales:
            # self.train_cameras[resolution_scale] = cameraList_from_camInfos(scene_info.train_cameras, resolution_scale, self.cameras_extent, camera_lr, args)
            # self.test_cameras[resolution_scale] = cameraList_from_camInfos(scene_info.test_cameras, resolution_scale, self.cameras_extent, camera_lr, args)
        
        print(f"Loading multi-resolution cameras with scales: {resolution_scales}")
        print("Loading Training Cameras")
        train_camera_list, _ = cameraList_from_camInfos(scene_info.train_cameras, resolution_scales, self.cameras_extent, camera_lr, args, resize_to_original=resize_to_orig)
        # 存放进相机字典
        for idx, scale in enumerate(resolution_scales):
            self.train_cameras[scale] = train_camera_list[idx]

        #print("Loading Test Cameras")
        #test_camera_list, _ = cameraList_from_camInfos(scene_info.test_cameras, resolution_scales, self.cameras_extent, camera_lr, args, resize_to_original=resize_to_orig)
        #for idx, scale in enumerate(resolution_scales):
        #    self.test_cameras[scale] = test_camera_list[idx]


        if gaussians is None:
            return
        if self.loaded_iter:
            self.gaussians.load_ply(os.path.join(self.model_path,
                                                           "point_cloud",
                                                           "iteration_" + str(self.loaded_iter),
                                                           "point_cloud.ply"))
        else:
            self.gaussians.create_from_pcd(scene_info.point_cloud, self.cameras_extent)
        

        self.gaussians.config.append(camera_lr > 0)
        self.gaussians.config = torch.tensor(self.gaussians.config, dtype=torch.float32, device="cuda")

    def save(self, iteration):
        point_cloud_path = os.path.join(self.model_path, "point_cloud/iteration_{}".format(iteration))
        self.gaussians.save_ply(os.path.join(point_cloud_path, "point_cloud.ply"))

    def getTrainCameras(self):
        # [i.to_device() for i in self.train_cameras[scale]]
        # return [i.get() for i in self.train_cameras[scale]]
        cur_scale = self.resolution_scales[self.cur_resolution]
        return self.train_cameras[cur_scale]
    
    def getTrainCamerasOrig(self):
        # get train max resulution
        orig_scale = self.resolution_scales[-1]
        return self.train_cameras[orig_scale]
    
    def getTestCamerasOrig(self):
        # get test max resulution    
        orig_scale = self.resolution_scales[-1]
        return self.test_cameras[orig_scale]

    #def getTestCameras(self, scale=1.0):
    #    return self.test_cameras[scale]
    def getTestCameras(self):
        cur_scale = self.resolution_scales[self.cur_resolution]
        return self.test_cameras[cur_scale]
    
    '''
    def getTrainCamerasByIdx(self, idx, scale=1.0):
        cameras = self.train_cameras[scale]
        return [cameras[i] for i in idx]
    '''
    def getTrainCamerasByIdx(self, idx):
        cameras = self.getTrainCameras()
        return [cameras[i] for i in idx]
    
    # 提升到下一分辨率
    def up_one_resolution(self):
        if self.cur_resolution + 1 < len(self.resolution_scales):
            self.cur_resolution += 1
            print(f"Switching to resolution scale {self.resolution_scales[self.cur_resolution]} (index {self.cur_resolution})")
    
    def clear_image(self):
        if self.cur_resolution - 1 >= 0:
            delete_scale = self.resolution_scales[self.cur_resolution - 1]
            self.train_cameras[delete_scale] = None
            torch.cuda.empty_cache()
            print(f"Cleared cameras at resolution scale {delete_scale}")
    
    @property
    def get_cur_resolution(self):
        return self.resolution_scales[self.cur_resolution]
    
    @property
    def isNotLastStage(self):
        return self.cur_resolution != len(self.resolution_scales) - 1

    def get_random_pose(self, camera0, k=4, n=1):
        # get near ref poses,
        # if i0 is None:
        #     i0 = random.randint(0, self.item_num - 1)
        centeri = torch.stack([i.world_view_transform[3, :3].cuda() for i in self.getTrainCameras()])
        center0 = camera0.world_view_transform[3, :3]
        dist = torch.abs(center0 - centeri).norm(2, -1)


        topk_v, topk_i = dist.topk(k=min(k + 1, len(centeri)), dim=0, largest=False)
        # print(topk_v)
        # print(topk_i)
        # # exit()
        topk_i = topk_i[1:].tolist()
        # print(i0, topk_i)
        random.shuffle(topk_i)
        i_n = topk_i[:min(n, k)]

        return self.getTrainCamerasByIdx(i_n)

    def get_bound(self):
        centers = torch.stack([i.camera_center for i in self.getTrainCameras()], 0)
        min_bound = centers.min(0)[0]
        max_bound = centers.max(0)[0]
        return min_bound, max_bound
    
    def visualize_cameras(self):
        points = []
        colors = []
        for i in self.getTrainCameras():
            center = i.camera_center.detach().cpu().numpy()
            # print(center)
            viewDir = i.R[:3, 2].cpu().numpy()
            for j in range(1):
                points.append(center + viewDir * j * 0.1)
                # print(center)
                # print(i.T@i.R)
                # colors.append([1, 1, 1, 1.0] if j == 0 else [0, 0, 0, 0.0])
        import pymeshlab
        import numpy as np
        ms = pymeshlab.MeshSet()
        ms.add_mesh(pymeshlab.Mesh(vertex_matrix=np.array(points)))
        ms.save_current_mesh('test/cameras.ply')
        
    def pass_pose(self, s0, s1):
        c0 = self.getTrainCameras(s0)
        c1 = self.getTrainCameras(s1)
        for i in range(len(c0)):
            c1[i].overwrite_pose(c0[i])