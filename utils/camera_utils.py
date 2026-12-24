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

from scene.cameras import Camera
import numpy as np
import torch
from utils.general_utils import PILtoTorch, quaternion2rotmat, rotmat2quaternion
from utils.graphics_utils import fov2focal
from utils.image_utils import resize_image
from utils.polar_frame import build_polar_axes
from torchvision.utils import save_image
import cv2 as cv
WARNED = False

def loadCam(args, id, cam_info, resolution_scales, scene_scale, camera_lr, resize_to_original=True):
    orig_w, orig_h = cam_info.width, cam_info.height

    if args.resolution in [1, 2, 4, 8]:
        resolution = round(orig_w / (1.0 * args.resolution)), round(orig_h / (1.0 * args.resolution))
        '''
        HWK = None
        if cam_info.K is not None:
            K = cam_info.K.copy()
            K[:2] = K[:2] / (resolution_scale * args.resolution)
            HWK = (resolution[1], resolution[0], K)
        '''
    else:  # should be a type that converts to float
        if args.resolution == -1:
            if orig_w > 1600:
                global WARNED
                if not WARNED:
                    print("[ INFO ] Encountered quite large input images (>1.6K pixels width), rescaling to 1.6K.\n "
                        "If this is not desired, please explicitly specify '--resolution/-r' as 1")
                    WARNED = True
                global_down = orig_w / 1600
            else:
                global_down = 1
        else:
            global_down = orig_w / args.resolution

        #scale = float(global_down) * float(resolution_scale)
        scale = float(global_down) * 1.0
        resolution = (int(orig_w / scale), int(orig_h / scale))
        '''
        HWK = None
        if cam_info.K is not None:
            K = cam_info.K.copy()
            K[:2] = K[:2] / (resolution_scale * args.resolution)
            HWK = (resolution[1], resolution[0], K)
        '''

    
    # 加载原始图像并转换
    resized_image_rgb = PILtoTorch(cam_info.image, resolution)
    resized_mask = resize_image(cam_info.mask, [resolution[1], resolution[0]]).astype(np.float32)
    resized_mono = None if cam_info.mono is None else resize_image(cam_info.mono, [resolution[1], resolution[0]]).astype(np.float32)
    s0 = None if cam_info.s0 is None else resize_image(cam_info.s0, [resolution[1], resolution[0]]).astype(np.float32)
    s1 = None if cam_info.s1 is None else resize_image(cam_info.s1, [resolution[1], resolution[0]]).astype(np.float32)
    s2 = None if cam_info.s2 is None else resize_image(cam_info.s2, [resolution[1], resolution[0]]).astype(np.float32)
    gt_image = resized_image_rgb[:3, ...]
    downed_image = gt_image.permute(1, 2, 0).cpu().numpy()
    loaded_mask = None

    if resized_image_rgb.shape[1] == 4:
        loaded_mask = resized_image_rgb[3:4, ...]
        downed_alpha_mask = loaded_mask.permute(1, 2, 0).cpu().numpy()
    else:
        downed_alpha_mask = None

    downed_mask = (resized_mask.transpose(1, 2, 0) if resized_mask.ndim == 3 else resized_mask[:, :, np.newaxis]) if resized_mask is not None else None
    downed_mono = (resized_mono.transpose(1, 2, 0) if resized_mono.ndim == 3 else resized_mono[:, :, np.newaxis]) if resized_mono is not None else None
    downed_s0 = (s0.transpose(1, 2, 0) if s0.ndim == 3 else s0[:, :, np.newaxis]) if s0 is not None else None
    downed_s1 = (s1.transpose(1, 2, 0) if s1.ndim == 3 else s1[:, :, np.newaxis]) if s1 is not None else None
    downed_s2 = (s2.transpose(1, 2, 0) if s2.ndim == 3 else s2[:, :, np.newaxis]) if s2 is not None else None

    image_pyramid = []
    up_image_pyramid = []
    size_list = []
    last_size = None
    last_resolution = 0
    
    '''
    xx, yy = np.meshgrid(range(HWK[1]), range(HWK[0]))
    uv_homo = np.stack((xx.reshape((-1)), yy.reshape((-1)), np.ones_like(xx.reshape((-1)))), axis=-1)
    view_direction = (cam_info.R[:3, :3] @ np.linalg.inv(K[:3, :3]) @ uv_homo.T).T
    view_direction = view_direction / (np.linalg.norm(view_direction, axis=-1, keepdims=True)+1e-7)
    view_direction = view_direction.reshape(HWK[0],HWK[1],3)

    return Camera(colmap_id=cam_info.uid, R=cam_info.R, T=cam_info.T, 
                  FoVx=cam_info.FovX, FoVy=cam_info.FovY, prcppoint=cam_info.prcppoint,
                  image=gt_image, gt_alpha_mask=loaded_mask,
                  image_name=cam_info.image_name, uid=id, data_device=args.data_device,
                  mask=resized_mask, mono=resized_mono, scene_scale=scene_scale, camera_lr=camera_lr,HWK=HWK,
                  s0=s0,s1=s1,s2=s2, view_direction = view_direction)
    '''

    # 创建图像金字塔
    for i in range(resolution_scales[0] + 1):
        if i in resolution_scales:
            if resize_to_original:
                # 將下采样的图像上采样回原始分辨率
                uped_resized_image = downed_image
                for j in range(1, i + 1):
                    cur_size = size_list[-j]
                    uped_resized_image = cv.pyrUp(uped_resized_image, dstsize=(cur_size[1], cur_size[0]))
                gt_image = torch.from_numpy(uped_resized_image).permute(2, 0, 1).float()
            else:
                gt_image = torch.from_numpy(downed_image).permute(2, 0, 1).float()
            
            # 计算当前分辨率的HWK(相机内参)
            cur_h, cur_w = gt_image.shape[1], gt_image.shape[2]
            HWK = None
            if cam_info.K is not None:
                K = cam_info.K.copy()
                K[:2] = K[:2] / args.resolution
                if not resize_to_original:
                    # 如果没有resize回原始分辨率，需要调整K
                    scale_factor = 2 ** i
                    K[:2] = K[:2] / scale_factor
                HWK = (cur_h, cur_w, K)

            # 处理mask
            if downed_mask is not None:
                if resize_to_original:
                    uped_mask = downed_mask
                    for j in range(1, i + 1):
                        cur_size = size_list[-j]
                        uped_mask = cv.pyrUp(uped_mask, dstsize=(cur_size[1], cur_size[0]))
                    if len(uped_mask.shape) == 2:
                        uped_mask = uped_mask[:, :, np.newaxis]
                    cur_mask = uped_mask.transpose(2, 0, 1) if uped_mask is not None else uped_mask
                else:
                    cur_mask = downed_mask.transpose(2, 0, 1) if downed_mask is not None else downed_mask
            else:
                cur_mask = None
            
            # 处理mono
            if downed_mono is not None:
                if resize_to_original:
                    uped_mono = downed_mono
                    for j in range(1, i + 1):
                        cur_size = size_list[-j]
                        uped_mono = cv.pyrUp(uped_mono, dstsize=(cur_size[1], cur_size[0]))
                    if uped_mono.ndim == 2:
                        uped_mono = uped_mono[:, :, np.newaxis]
                    cur_mono = uped_mono.transpose(2, 0, 1)
                else:
                    if downed_mono.ndim == 2:
                        downed_mono = downed_mono[:, :, np.newaxis]
                    cur_mono = downed_mono.transpose(2, 0, 1)
            else:
                cur_mono = None

            # 处理stokes图像
            if downed_s0 is not None:
                if resize_to_original:
                    uped_s0, uped_s1, uped_s2 = downed_s0, downed_s1, downed_s2
                    for j in range(1, i + 1):
                        cur_size = size_list[-j]
                        uped_s0 = cv.pyrUp(uped_s0, dstsize=(cur_size[1], cur_size[0]))
                        uped_s1 = cv.pyrUp(uped_s1, dstsize=(cur_size[1], cur_size[0]))
                        uped_s2 = cv.pyrUp(uped_s2, dstsize=(cur_size[1], cur_size[0]))
                    cur_s0 = uped_s0[np.newaxis, :, :] if uped_s0.ndim == 2 else uped_s0.transpose(2, 0, 1)
                    cur_s1 = uped_s1[np.newaxis, :, :] if uped_s1.ndim == 2 else uped_s1.transpose(2, 0, 1)
                    cur_s2 = uped_s2[np.newaxis, :, :] if uped_s2.ndim == 2 else uped_s2.transpose(2, 0, 1)
                else:
                    cur_s0 = downed_s0.transpose(2, 0, 1) if len(downed_s0.shape) == 3 else downed_s0
                    cur_s1 = downed_s1.transpose(2, 0, 1) if len(downed_s1.shape) == 3 else downed_s1
                    cur_s2 = downed_s2.transpose(2, 0, 1) if len(downed_s2.shape) == 3 else downed_s2
            else:
                cur_s0 = cur_s1 = cur_s2 = None

            # 处理RGBA的alpha通道（loaded_mask）
            if downed_alpha_mask is not None:
                if resize_to_original:
                    uped_alpha_mask = downed_alpha_mask
                    for j in range(1, i + 1):
                        cur_size = size_list[-j]
                        uped_alpha_mask = cv.pyrUp(uped_alpha_mask, dstsize=(cur_size[1], cur_size[0]))
                    loaded_mask = torch.from_numpy(uped_alpha_mask).permute(2, 0, 1).float()
                else:
                    loaded_mask = torch.from_numpy(downed_alpha_mask).permute(2, 0, 1).float()
            else:
                loaded_mask = None

            # 计算view_direction，并按 stokes_frame 生成 Stokes 0° 轴
            view_direction = None
            polar_rx = None
            polar_ry = None
            if HWK is not None:
                K = HWK[2]
                xx, yy = np.meshgrid(range(HWK[1]), range(HWK[0]))
                uv_homo = np.stack((xx.reshape((-1)), yy.reshape((-1)), np.ones_like(xx.reshape((-1)))), axis=-1)
                view_direction = (cam_info.R[:3, :3] @ np.linalg.inv(K[:3, :3]) @ uv_homo.T).T
                view_direction = view_direction / (np.linalg.norm(view_direction, axis=-1, keepdims=True) + 1e-7)
                view_direction = view_direction.reshape(HWK[0], HWK[1], 3)
                frame = str(getattr(args, "stokes_frame", "main")).lower().replace("-", "_")
                if frame not in ("main", "pj"):
                    raise ValueError("stokes_frame must be main|pj, got %r" % (frame,))
                use_pj = frame == "pj"
                cam_y = None
                if use_pj:
                    cam_y = np.asarray(cam_info.R[:3, :3][:, 1], dtype=np.float64)
                    yn = np.linalg.norm(cam_y)
                    if yn > 1e-12:
                        cam_y = cam_y / yn
                polar_rx, polar_ry = build_polar_axes(view_direction, cam_y=cam_y, use_pj=use_pj)

            if i == 0:
                up_image_pyramid.append(None)
            else:
                if resize_to_original is False:
                    uped_image = cv.pyrUp(downed_image, dstsize=(last_size[1], last_size[0]))
                    uped_mask_for_up = cv.pyrUp(downed_mask, dstsize=(last_size[1], last_size[0])) if downed_mask is not None else None
                    uped_mono_for_up = cv.pyrUp(downed_mono, dstsize=(last_size[1], last_size[0])) if downed_mono is not None else None
                    uped_alpha_for_up = cv.pyrUp(downed_alpha_mask, dstsize=(last_size[1], last_size[0])) if downed_alpha_mask is not None else None
                    if downed_s0 is not None:
                        uped_s0_for_up = cv.pyrUp(downed_s0, dstsize=(last_size[1], last_size[0]))
                        uped_s1_for_up = cv.pyrUp(downed_s1, dstsize=(last_size[1], last_size[0]))
                        uped_s2_for_up = cv.pyrUp(downed_s2, dstsize=(last_size[1], last_size[0]))
                    else:
                        uped_s0_for_up = uped_s1_for_up = uped_s2_for_up = None
                    for j in range(1, i - last_resolution):
                        cur_size = size_list[-(j + 1)]
                        uped_image = cv.pyrUp(uped_image, dstsize=(cur_size[1], cur_size[0]))
                        if uped_mask_for_up is not None:
                            uped_mask_for_up = cv.pyrUp(uped_mask_for_up, dstsize=(cur_size[1], cur_size[0]))
                        if uped_mono_for_up is not None:
                            uped_mono_for_up = cv.pyrUp(uped_mono_for_up, dstsize=(cur_size[1], cur_size[0]))
                        if uped_alpha_for_up is not None:
                            uped_alpha_for_up = cv.pyrUp(uped_alpha_for_up, dstsize=(cur_size[1], cur_size[0]))
                        if uped_s0_for_up is not None:
                            uped_s0_for_up = cv.pyrUp(uped_s0_for_up, dstsize=(cur_size[1], cur_size[0]))
                            uped_s1_for_up = cv.pyrUp(uped_s1_for_up, dstsize=(cur_size[1], cur_size[0]))
                            uped_s2_for_up = cv.pyrUp(uped_s2_for_up, dstsize=(cur_size[1], cur_size[0]))

                    # 处理最终结果
                    if uped_mask_for_up is not None:
                        up_cur_mask = uped_mask_for_up[np.newaxis, :, :] if uped_mask_for_up.ndim == 2 else uped_mask_for_up.transpose(2, 0, 1)
                    else:
                        up_cur_mask = None
                    up_cur_mono = uped_mono_for_up.squeeze() if uped_mono_for_up is not None and uped_mono_for_up.shape[-1] == 1 else uped_mono_for_up
                    up_loaded_mask = torch.from_numpy(uped_alpha_for_up).permute(2, 0, 1).float() if uped_alpha_for_up is not None else None
                    if uped_s0_for_up is not None:
                        up_cur_s0 = uped_s0_for_up[np.newaxis, :, :] if uped_s0_for_up.ndim == 2 else uped_s0_for_up.transpose(2, 0, 1)
                        up_cur_s1 = uped_s1_for_up[np.newaxis, :, :] if uped_s1_for_up.ndim == 2 else uped_s1_for_up.transpose(2, 0, 1)
                        up_cur_s2 = uped_s2_for_up[np.newaxis, :, :] if uped_s2_for_up.ndim == 2 else uped_s2_for_up.transpose(2, 0, 1)
                    else:
                        up_cur_s0 = up_cur_s1 = up_cur_s2 = None
                else:
                    uped_image = uped_resized_image
                    up_cur_mask = cur_mask
                    up_cur_mono = cur_mono
                    up_cur_s0, up_cur_s1, up_cur_s2 = cur_s0, cur_s1, cur_s2
                    up_loaded_mask = loaded_mask
                
                uped_image_torch = torch.from_numpy(uped_image).permute(2, 0, 1).float()
                up_image_pyramid.append(Camera(
                    colmap_id=cam_info.uid, R=cam_info.R, T=cam_info.T,
                    FoVx=cam_info.FovX, FoVy=cam_info.FovY, prcppoint=cam_info.prcppoint,
                    image=uped_image_torch, gt_alpha_mask=up_loaded_mask,
                    image_name=cam_info.image_name, uid=id, data_device=args.data_device,
                    mask=up_cur_mask, mono=up_cur_mono, scene_scale=scene_scale, camera_lr=camera_lr, HWK=HWK,
                    s0=up_cur_s0, s1=up_cur_s1, s2=up_cur_s2, view_direction=view_direction,
                    polar_rx=polar_rx, polar_ry=polar_ry
                ))
            
            loaded_mask = None
            image_pyramid.append(Camera(
                colmap_id=cam_info.uid, R=cam_info.R, T=cam_info.T,
                FoVx=cam_info.FovX, FoVy=cam_info.FovY, prcppoint=cam_info.prcppoint,
                image=gt_image, gt_alpha_mask=loaded_mask,
                image_name=cam_info.image_name, uid=id, data_device=args.data_device,
                mask=cur_mask, mono=cur_mono, scene_scale=scene_scale, camera_lr=camera_lr, HWK=HWK,
                s0=cur_s0, s1=cur_s1, s2=cur_s2, view_direction=view_direction,
                polar_rx=polar_rx, polar_ry=polar_ry
            ))
            last_resolution = i
        
        last_size = downed_image.shape
        size_list.append(last_size)
        downed_image = cv.pyrDown(downed_image)

        # 同步下采样所有图像 
        if downed_alpha_mask is not None:
            downed_alpha_mask = cv.pyrDown(downed_alpha_mask)
            if downed_alpha_mask.ndim == 2:
                downed_alpha_mask = downed_alpha_mask[:, :, np.newaxis]
        if downed_mask is not None:
            downed_mask = cv.pyrDown(downed_mask)
            if downed_mask.ndim == 2:
                downed_mask = downed_mask[:, :, np.newaxis]
        if downed_mono is not None:
            downed_mono = cv.pyrDown(downed_mono)
        if downed_s0 is not None:
            downed_s0 = cv.pyrDown(downed_s0)
            downed_s1 = cv.pyrDown(downed_s1)
            downed_s2 = cv.pyrDown(downed_s2)
            if downed_s0.ndim == 2:
                downed_s0 = downed_s0[:, :, np.newaxis]
            if downed_s1.ndim == 2:
                downed_s1 = downed_s1[:, :, np.newaxis]
            if downed_s2.ndim == 2:
                downed_s2 = downed_s2[:, :, np.newaxis]

    # 反转列表, 使得索引0是最低分辨率
    up_image_pyramid.reverse()
    image_pyramid.reverse()
    
    return image_pyramid, up_image_pyramid

def loadPANDORACam(args, id, cam_info, resolution_scale, scene_scale, camera_lr):
    orig_w, orig_h = cam_info.width, cam_info.height

    if args.resolution in [1, 2, 4, 8]:
        resolution = round(orig_w/(resolution_scale * args.resolution)), round(orig_h/(resolution_scale * args.resolution))
        HWK = None
        if cam_info.K is not None:
            K = cam_info.K.copy()
            K[:2] = K[:2] / (resolution_scale * args.resolution)
            HWK = (resolution[1], resolution[0], K)
    else:  # should be a type that converts to float
        if args.resolution == -1:
            if orig_w > 1600:
                global WARNED
                if not WARNED:
                    print("[ INFO ] Encountered quite large input images (>1.6K pixels width), rescaling to 1.6K.\n "
                        "If this is not desired, please explicitly specify '--resolution/-r' as 1")
                    WARNED = True
                global_down = orig_w / 1600
            else:
                global_down = 1
        else:
            global_down = orig_w / args.resolution

        scale = float(global_down) * float(resolution_scale)
        resolution = (int(orig_w / scale), int(orig_h / scale))
        HWK = None
        if cam_info.K is not None:
            K = cam_info.K.copy()
            K[:2] = K[:2] / (resolution_scale * args.resolution)
            HWK = (resolution[1], resolution[0], K)

    new_resolution = (int(orig_w), int(orig_h))
    resized_image_rgb = PILtoTorch(cam_info.image, new_resolution)
    resized_mask = resize_image(cam_info.mask, [new_resolution[1], new_resolution[0]])
    resized_mono = None if cam_info.mono is None else resize_image(cam_info.mono, [new_resolution[1], new_resolution[0]])
    s0 = None if cam_info.s0 is None else resize_image(cam_info.s0, [new_resolution[1], new_resolution[0]])
    s1 = None if cam_info.s1 is None else resize_image(cam_info.s1, [new_resolution[1], new_resolution[0]])
    s2 = None if cam_info.s2 is None else resize_image(cam_info.s2, [new_resolution[1], new_resolution[0]])
    azimuth = None if cam_info.azimuth is None else resize_image(cam_info.azimuth, [new_resolution[1], new_resolution[0]])
    gt_image = resized_image_rgb[:3, ...]
    loaded_mask = None

    
    # import torch
    # from torchvision.utils import save_image
    # print(cam_info.image.shape)
    # save_image(torch.from_numpy(cam_info.image).permute([2, 0, 1]) / 255, 'test/test.png')
    # exit()


    return Camera(colmap_id=cam_info.uid, R=cam_info.R, T=cam_info.T, 
                  FoVx=cam_info.FovX, FoVy=cam_info.FovY, prcppoint=cam_info.prcppoint,
                  image=gt_image, gt_alpha_mask=loaded_mask,
                  image_name=cam_info.image_name, uid=id, data_device=args.data_device,
                  mask=resized_mask, mono=resized_mono, scene_scale=scene_scale, camera_lr=camera_lr,HWK=HWK,
                  s0=s0,s1=s1,s2=s2,azimuth=azimuth)


def cameraList_from_camInfos(cam_infos, resolution_scales, scene_scale, camera_lr, args, resize_to_original=True):
    camera_list = []
    pry_up_camera_list = []
    for i in range(len(resolution_scales)):
        camera_list.append([])
        pry_up_camera_list.append([])
    for id, c in enumerate(cam_infos):
        cam_pyramid, cam_up_pyramid = loadCam(args, id, c, resolution_scales, scene_scale, camera_lr, resize_to_original=resize_to_original)
        for i in range(len(resolution_scales)):
            camera_list[i].append(cam_pyramid[i])
            pry_up_camera_list[i].append(cam_up_pyramid[i])
    
    return camera_list, pry_up_camera_list

def camera_to_JSON(id, camera : Camera):
    Rt = np.zeros((4, 4))
    Rt[:3, :3] = camera.R.transpose()
    Rt[:3, 3] = camera.T
    Rt[3, 3] = 1.0

    W2C = np.linalg.inv(Rt)
    pos = W2C[:3, 3]
    rot = W2C[:3, :3]
    serializable_array_2d = [x.tolist() for x in rot]
    camera_entry = {
        'id' : id,
        'img_name' : camera.image_name,
        'width' : camera.width,
        'height' : camera.height,
        'position': pos.tolist(),
        'rotation': serializable_array_2d,
        'fy' : fov2focal(camera.FovY, camera.height),
        'fx' : fov2focal(camera.FovX, camera.width),
        'prcp': camera.prcppoint.tolist()
    }
    return camera_entry

def interpolate_camera(cam_lst, num):
    cam_inter = []
    count = 0
    for i in range(len(cam_lst) - 1):
        c0 = cam_lst[i]
        c0.image_name = str(count).zfill(5)
        count += 1
        cam_inter.append(c0)
        c1 = cam_lst[i + 1]
        q0 = rotmat2quaternion(c0.R[None], True)
        q1 = rotmat2quaternion(c1.R[None], True)
        # img = torch.zeros_like(c0.original_image)
        for j in range(1, num):
            k = 1 - j / num
            t = k * c0.T + (1 - k) * c1.T
            q = k * q0 + (1 - k) * q1
            R = quaternion2rotmat(torch.nn.functional.normalize(q))[0]
            fovx = k * c0.FoVx + (1 - k) * c1.FoVx
            fovy = k * c0.FoVy + (1 - k) * c1.FoVy
            prcp = k * c0.prcppoint + (1 - k) * c1.prcppoint
            c = Camera(None, R.cpu().numpy(), t.cpu().numpy(), fovx, fovy, prcp.numpy(), image_name=str(count).zfill(5),
                       img_w=c0.original_image.shape[2], img_h=c0.original_image.shape[1])
            count += 1
            cam_inter.append(c)
    cam_last = cam_lst[-1]
    cam_last.image_name = str(count).zfill(5)
    cam_inter.append(cam_last)
    return cam_inter



