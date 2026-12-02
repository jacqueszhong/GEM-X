# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pytest

from gem.common.rendering import MotionMeshRenderer


def _moderngl():
    try:
        import moderngl

        moderngl.create_standalone_context(require=330).release()
    except Exception as error:  # noqa: BLE001 - missing package or no OpenGL driver
        pytest.skip(f"moderngl unavailable: {error}")
    from gem.common.rendering import ModernGLMeshRenderer

    return ModernGLMeshRenderer


@pytest.fixture
def Renderer():  # noqa: N802
    return _moderngl()

K = np.array([[100.0, 0, 32], [0, 100.0, 24], [0, 0, 1]])
# A square facing the camera (counter-clockwise as seen from it), 2m ahead.
SQUARE = np.array([[-0.2, -0.2, 2.0], [0.2, -0.2, 2.0], [0.2, 0.2, 2.0], [-0.2, 0.2, 2.0]])
FACES = np.array([[0, 2, 1], [0, 3, 2]])


def test_factory_selects_moderngl_and_rejects_unknown_backends(Renderer):  # noqa: N803
    with MotionMeshRenderer(64, 48, backend="moderngl") as renderer:
        assert isinstance(renderer, Renderer)
        assert (renderer.width, renderer.height) == (64, 48)
    with pytest.raises(ValueError, match="Render backend"):
        MotionMeshRenderer(64, 48, backend="vulkan")


def test_overlay_paints_front_faces_and_preserves_background(Renderer):  # noqa: N803
    background = np.full((48, 64, 3), 7, np.uint8)
    with Renderer(64, 48) as renderer:
        rgb = renderer.render(SQUARE, FACES, K, np.eye(4), background=background)
        culled = renderer.render(SQUARE, FACES[:, ::-1], K, np.eye(4), background=background)
        faded = renderer.render(SQUARE, FACES, K, np.eye(4), background=background, opacity=0.5)
    assert rgb.shape == (48, 64, 3) and rgb.dtype == np.uint8
    center = rgb[24, 32]
    assert center[1] > center[0] > background[0, 0, 0]  # lit green body
    assert (rgb[:5, :5] == 7).all()  # outside the projected square
    assert (culled == background).all()  # back faces are not drawn
    assert np.allclose(faded[24, 32], (center.astype(float) + 7) / 2, atol=1)


def test_world_view_has_ground_trajectory_and_body(Renderer):  # noqa: N803
    extrinsic = np.eye(4)
    extrinsic[:3, :3] = [[1, 0, 0], [0, 0, 1], [0, -1, 0]]  # look down -Y from 3m
    extrinsic[:3, 3] = [0, 0, 3]
    lying = np.array([[-0.2, 0.5, -0.2], [0.2, 0.5, -0.2], [0.2, 0.5, 0.2], [-0.2, 0.5, 0.2]])
    with Renderer(64, 48) as renderer:
        empty = renderer.render(lying[:0], FACES[:0], K, extrinsic)
        rgb = renderer.render(
            lying,
            FACES,
            K,
            extrinsic,
            ground_bounds=(-2, 2, -2, 2),
            trajectory=np.array([[-0.9, 0.015, 0.0], [-0.5, 0.015, 0.0]]),
        )
    assert (empty == 255).all()
    body = rgb[24, 32]
    assert body[2] > body[0]  # light-blue body over the checkerboard
    assert len(np.unique(rgb[:, :5].reshape(-1, 3), axis=0)) >= 2  # ground tiles
    line = rgb[24, 3:15]  # x=-0.9..-0.5 at 3m depth
    assert (line[:, 2] > line[:, 0] + 50).any()  # blue trajectory


def test_closed_renderer_rejects_rendering(Renderer):  # noqa: N803
    renderer = Renderer(64, 48)
    renderer.close()
    with pytest.raises(RuntimeError, match="closed"):
        renderer.render(SQUARE, FACES, K, np.eye(4))
