"""Load-time Stokes 0° axes as world components. Default = main; use_pj for 2211.

pj: camY = R[:,1] (camera Y in world), rx = camY × view, ry = view × rx.
main: o = -view, rx = e_z × o, ry = rx × o.
"""
import numpy as np


def _normalize(v, eps=1e-12):
    return v / (np.linalg.norm(v, axis=-1, keepdims=True) + eps)


def build_polar_axes(view, cam_y=None, use_pj=False):
    """(rx, ry) like view (..., 3). use_pj=False → main."""
    view = _normalize(np.asarray(view, dtype=np.float64))
    if use_pj:
        if cam_y is None:
            raise ValueError("use_pj requires cam_y = R[:,1]")
        y_cam = np.asarray(cam_y, dtype=np.float64)
        if y_cam.ndim == 1:
            y_cam = np.broadcast_to(
                y_cam.reshape((1,) * (view.ndim - 1) + (3,)), view.shape
            )
        y_cam = _normalize(y_cam)
        rx = _normalize(np.cross(y_cam, view))
        ry = _normalize(np.cross(view, rx))
        return rx.astype(np.float32), ry.astype(np.float32)
    o = -view
    rx = _normalize(np.stack([-o[..., 1], o[..., 0], np.zeros_like(o[..., 2])], -1))
    ry = _normalize(np.cross(rx, o))
    return rx.astype(np.float32), ry.astype(np.float32)
