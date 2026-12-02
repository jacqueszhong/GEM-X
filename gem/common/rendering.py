# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Optional mesh rendering with explicit camera coordinates.

Vertices are already in the caller's world or camera frame. ``extrinsic`` is
world-to-camera in OpenCV coordinates (+X right, +Y down, +Z forward). This
module applies no body translation, axis conversion, grounding or framing.

Two implementations share one ``render`` contract: Open3D 0.19 (``software``
Mesa EGL or caller-selected ``egl``; headless only on Linux), and a GPU OpenGL
rasterizer through a windowless moderngl context (``moderngl``; optional
dependency) that also runs on Windows.
"""

import os
import sys
from importlib.metadata import version
from importlib.util import find_spec
from pathlib import Path

import numpy as np

RENDER_BACKENDS = ("software", "egl", "moderngl")
# Open3D 0.19 cannot create a headless context on Windows or macOS; there the
# GPU moderngl backend is the default when installed.
if not sys.platform.startswith("linux") and find_spec("moderngl") is not None:
    DEFAULT_RENDER_BACKEND = "moderngl"
else:
    DEFAULT_RENDER_BACKEND = "software"


def MotionMeshRenderer(width, height, *, backend=None):  # noqa: N802
    """Create the mesh renderer for ``backend`` (None: platform default); a context manager."""
    backend = backend or DEFAULT_RENDER_BACKEND
    if backend not in RENDER_BACKENDS:
        raise ValueError(f"Render backend must be one of {', '.join(RENDER_BACKENDS)}")
    if backend == "moderngl":
        return ModernGLMeshRenderer(width, height)
    return Open3DMeshRenderer(width, height, backend=backend)


_OVERLAY_COLOR = np.array([0.4, 0.8, 0.4])
_WORLD_COLOR = np.array([0x98, 0xBD, 0xFF]) / 255  # sRGB, as the deployed viewer
_OVERLAY_LIGHT = np.array([-0.35, 0.35, np.sqrt(0.755)])  # frontal key, camera frame
_WORLD_LIGHT = np.array([-2.5, -4.0, -3.0])  # deployed viewer key at (+2.5,+4,+3), Y-up
_NEAR = 0.01


def _blend(foreground, background, coverage, opacity):
    """Composite by a uint8 coverage mask in native code; full frames in NumPy floats are slow."""
    import cv2

    weight = coverage.astype(np.float32) * np.float32(opacity / 255)
    return cv2.blendLinear(foreground, background, weight, 1 - weight)


class _Context:
    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()


_LIT_VERTEX = """
#version 330
uniform mat4 view;
uniform mat4 proj;
in vec3 in_pos;
in vec3 in_normal;
out vec3 v_cam;
out vec3 v_normal;
void main() {
    vec4 camera = view * vec4(in_pos, 1.0);
    v_cam = camera.xyz;
    v_normal = mat3(view) * in_normal;
    gl_Position = proj * camera;
}
"""
_LIT_FRAGMENT = """
#version 330
uniform vec3 color;
uniform vec3 light;
uniform float ambient;
in vec3 v_cam;
in vec3 v_normal;
out vec4 frag;
void main() {
    vec3 n = normalize(v_normal);
    if (dot(n, v_cam) > 0.0) n = -n;  // two-sided: face the viewer
    float diffuse = max(dot(-n, light), 0.0);
    frag = vec4(color * (ambient + (1.0 - ambient) * diffuse), 1.0);
}
"""
_IMAGE_VERTEX = """
#version 330
out vec2 v_uv;
void main() {
    // One triangle covering the viewport; uv (0,0) is the image's top-left texel.
    // Texture row 0 is the image's top row, so v grows downward on screen.
    vec2 corner = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2);
    v_uv = vec2(corner.x, 1.0 - corner.y);
    gl_Position = vec4(corner * 2.0 - 1.0, 0.0, 1.0);
}
"""
_IMAGE_FRAGMENT = """
#version 330
uniform sampler2D image;
in vec2 v_uv;
out vec4 frag;
void main() { frag = vec4(texture(image, v_uv).rgb, 0.0); }
"""
_FLAT_VERTEX = """
#version 330
uniform mat4 view;
uniform mat4 proj;
in vec3 in_pos;
in vec3 in_color;
out vec3 v_color;
void main() {
    v_color = in_color;
    gl_Position = proj * (view * vec4(in_pos, 1.0));
}
"""
_FLAT_FRAGMENT = """
#version 330
in vec3 v_color;
out vec4 frag;
void main() { frag = vec4(v_color, 1.0); }
"""


class ModernGLMeshRenderer(_Context):
    """GPU rasterizer through a windowless OpenGL 3.3 context (``pip install moderngl``).

    Works on Windows and Linux desktops with an OpenGL driver. Smooth-shaded,
    depth-buffered and 4x multisampled; colors and lights follow the Open3D
    renderer. Frames are read back to the CPU for compositing and encoding.
    """

    _SAMPLES = 4

    def __init__(self, width, height):
        try:
            import moderngl
        except ImportError as error:
            raise RuntimeError(
                "The moderngl render backend requires `pip install moderngl`"
            ) from error
        self.width, self.height = int(width), int(height)
        ctx = moderngl.create_standalone_context(require=330)
        self._ctx = ctx
        samples = min(self._SAMPLES, ctx.max_samples)
        size = (self.width, self.height)
        self._msaa = ctx.framebuffer(
            ctx.renderbuffer(size, 4, samples=samples),
            ctx.depth_renderbuffer(size, samples=samples),
        )
        self._resolved = ctx.framebuffer(ctx.renderbuffer(size, 4))
        self._lit = ctx.program(vertex_shader=_LIT_VERTEX, fragment_shader=_LIT_FRAGMENT)
        self._flat = ctx.program(vertex_shader=_FLAT_VERTEX, fragment_shader=_FLAT_FRAGMENT)
        self._image = ctx.program(vertex_shader=_IMAGE_VERTEX, fragment_shader=_IMAGE_FRAGMENT)
        self._image_vao = ctx.vertex_array(self._image, [])
        self._texture = ctx.texture(size, 3, alignment=1)
        self._body = None  # (vertex count, faces, vbo, ibo, vao)
        self._ground_key, self._ground_vao = None, None
        self._ground_buffers = ()

    def _projection(self, intrinsics, far):
        """OpenCV K (pixel centers at integers) to an OpenGL clip matrix, image top up."""
        w, h = self.width, self.height
        fx, skew, cx = intrinsics[0]
        fy, cy = intrinsics[1, 1], intrinsics[1, 2]
        cx, cy = cx + 0.5, cy + 0.5
        return np.array(
            [
                [2 * fx / w, 2 * skew / w, 2 * cx / w - 1, 0],
                [0, -2 * fy / h, 1 - 2 * cy / h, 0],
                [0, 0, (far + _NEAR) / (far - _NEAR), -2 * far * _NEAR / (far - _NEAR)],
                [0, 0, 1, 0],
            ]
        )

    @staticmethod
    def _matrix(value):
        return np.ascontiguousarray(np.asarray(value, dtype="f4").T).tobytes()

    def _set_camera(self, program, view, proj):
        program["view"].write(self._matrix(view))
        program["proj"].write(self._matrix(proj))

    def _upload_body(self, vertices, faces):
        vertices = np.asarray(vertices, dtype=np.float64)
        faces = np.asarray(faces, dtype=np.int32)
        triangles = vertices[faces]
        face_normal = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
        flat = faces.ravel()
        normal = np.stack(
            [
                np.bincount(flat, np.repeat(face_normal[:, axis], 3), minlength=len(vertices))
                for axis in range(3)
            ],
            axis=1,
        )
        normal /= np.linalg.norm(normal, axis=1, keepdims=True) + 1e-12
        data = np.hstack((vertices, normal)).astype("f4")
        cached = self._body
        if cached is not None and cached[0] == len(vertices) and np.array_equal(cached[1], faces):
            cached[2].write(data.tobytes())
            return cached[4]
        if cached is not None:
            for resource in cached[2:]:
                resource.release()
        ctx = self._ctx
        vbo = ctx.buffer(data.tobytes(), dynamic=True)
        ibo = ctx.buffer(faces.tobytes())
        vao = ctx.vertex_array(self._lit, [(vbo, "3f 3f", "in_pos", "in_normal")], ibo)
        self._body = (len(vertices), faces.copy(), vbo, ibo, vao)
        return vao

    def _flat_vao(self, positions, colors):
        data = np.hstack((positions, colors)).astype("f4")
        vbo = self._ctx.buffer(data.tobytes())
        return vbo, self._ctx.vertex_array(self._flat, [(vbo, "3f 3f", "in_pos", "in_color")])

    def _ground(self, bounds):
        key = tuple(map(float, bounds))
        if key == self._ground_key:
            return self._ground_vao
        for resource in self._ground_buffers:
            resource.release()
        xmin, xmax, zmin, zmax = key
        xs = np.r_[np.arange(xmin, xmax, 0.5), xmax]
        zs = np.r_[np.arange(zmin, zmax, 0.5), zmax]
        positions, colors = [], []
        for i in range(len(xs) - 1):
            for j in range(len(zs) - 1):
                a, b = (xs[i], 0, zs[j]), (xs[i], 0, zs[j + 1])
                c, d = (xs[i + 1], 0, zs[j + 1]), (xs[i + 1], 0, zs[j])
                positions += [a, b, c, a, c, d]
                colors += [[0.88 if (i + j) % 2 else 0.68] * 3] * 6
        vbo, vao = self._flat_vao(np.asarray(positions), np.asarray(colors))
        self._ground_key, self._ground_vao, self._ground_buffers = key, vao, (vbo, vao)
        return vao

    def _trajectory(self, points, intrinsics, extrinsic):
        """A camera-facing ribbon about 3 pixels wide, occluded by the body."""
        points = np.asarray(points, dtype=np.float64)
        step = np.gradient(points, axis=0)
        eye = -extrinsic[:3, :3].T @ extrinsic[:3, 3]
        side = np.cross(step, points - eye)
        side /= np.linalg.norm(side, axis=1, keepdims=True) + 1e-12
        depth = np.maximum(points @ extrinsic[2, :3] + extrinsic[2, 3], _NEAR)
        side *= (1.5 * depth / intrinsics[0, 0])[:, None]
        strip = np.stack((points - side, points + side), axis=1).reshape(-1, 3)
        color = np.tile(np.array([31, 77, 179]) / 255, (len(strip), 1))
        return self._flat_vao(strip, color)

    def render(
        self,
        vertices,
        faces,
        intrinsics,
        extrinsic,
        *,
        background=None,
        opacity=1.0,
        ground_bounds=None,
        trajectory=None,
    ):
        """Return RGB uint8, with the same arguments as ``Open3DMeshRenderer.render``."""
        import moderngl

        if self._ctx is None:
            raise RuntimeError("MotionMeshRenderer is closed")
        if not 0 <= opacity <= 1:
            raise ValueError("Render opacity must be in [0,1]")
        if background is not None:
            background = np.asarray(background)
            if background.shape != (self.height, self.width, 3) or background.dtype != np.uint8:
                raise ValueError("Render background must be RGB uint8 with the viewport dimensions")
        vertices = np.asarray(vertices, dtype=np.float64)
        intrinsics = np.asarray(intrinsics, dtype=np.float64)
        extrinsic = np.asarray(extrinsic, dtype=np.float64)
        depth = vertices @ extrinsic[2, :3] + extrinsic[2, 3]
        far = max(100.0, float(depth.max()) * 1.1) if len(vertices) else 100.0
        proj = self._projection(intrinsics, far)

        ctx = self._ctx
        self._msaa.use()
        ctx.enable(moderngl.DEPTH_TEST)
        ctx.disable(moderngl.CULL_FACE)  # ground and trajectory are drawn double-sided
        if background is None:
            self._msaa.clear(1.0, 1.0, 1.0, 1.0, depth=1.0)
            self._set_camera(self._flat, extrinsic, proj)
            if ground_bounds is not None:
                self._ground(ground_bounds).render(moderngl.TRIANGLES)
            if trajectory is not None and len(trajectory) > 1:
                vbo, vao = self._trajectory(trajectory, intrinsics, extrinsic)
                vao.render(moderngl.TRIANGLE_STRIP)
                vao.release()
                vbo.release()
            light, color, ambient = extrinsic[:3, :3] @ _WORLD_LIGHT, _WORLD_COLOR, 0.45
        else:
            # Composite on the GPU: the frame is drawn behind the body with alpha 0,
            # so multisampled body edges blend into it and alpha keeps coverage.
            self._msaa.clear(0.0, 0.0, 0.0, 0.0, depth=1.0)
            self._texture.write(np.ascontiguousarray(background))
            self._texture.use(0)
            ctx.disable(moderngl.DEPTH_TEST)
            self._image_vao.render(moderngl.TRIANGLES, vertices=3)
            ctx.enable(moderngl.DEPTH_TEST)
            light, color, ambient = _OVERLAY_LIGHT, _OVERLAY_COLOR, 0.35
        if len(faces):
            # Cull back faces like the other backends; outward faces wind
            # counter-clockwise on screen once the image Y axis is flipped up.
            ctx.enable(moderngl.CULL_FACE)
            program = self._lit
            self._set_camera(program, extrinsic, proj)
            program["light"].value = tuple(light / np.linalg.norm(light))
            program["color"].value = tuple(color)
            program["ambient"].value = ambient
            self._upload_body(vertices, faces).render(moderngl.TRIANGLES)
        ctx.copy_framebuffer(self._resolved, self._msaa)
        partial = background is not None and opacity < 1
        channels = 4 if partial else 3
        raw = self._resolved.read(components=channels, alignment=1)
        # OpenGL rows run bottom-up.
        pixels = np.frombuffer(raw, np.uint8).reshape(self.height, self.width, channels)[::-1]
        if not partial:
            return np.ascontiguousarray(pixels)
        return _blend(np.ascontiguousarray(pixels[..., :3]), background, pixels[..., 3], opacity)

    def close(self):
        if self._ctx is not None:
            self._ctx.release()
            self._ctx = None


class Open3DMeshRenderer(_Context):
    """Reuse one headless rendering context for camera overlays or world views.

    Open3D is an optional dependency, imported at construction. ``software``
    selects Mesa EGL in the current process; ``egl`` keeps the caller's EGL
    driver selection. Choose the backend before creating any Open3D context.
    """

    def __init__(self, width, height, *, backend="software"):
        if backend not in {"software", "egl"}:
            raise ValueError("Render backend must be 'software' or 'egl'")
        installed = version("open3d")
        if tuple(int(part) for part in installed.split(".")[:2]) != (0, 19):
            raise RuntimeError(
                f"GEM rendering requires Open3D 0.19; installed version is {installed}. "
                "Render saved results in an Open3D 0.19 environment, such as the supported "
                "x86 setup; ARM64 Open3D 0.20 video rendering has not passed validation."
            )
        if backend == "software":
            mesa = Path("/usr/share/glvnd/egl_vendor.d/50_mesa.json")
            if not mesa.is_file():
                raise RuntimeError(
                    "Software rendering requires the Mesa EGL vendor library; "
                    "on Windows install moderngl (pip install -e '.[render-gl]') for --backend moderngl"
                )
            os.environ["EGL_PLATFORM"] = "surfaceless"
            os.environ["LIBGL_ALWAYS_SOFTWARE"] = "true"
            os.environ["__EGL_VENDOR_LIBRARY_FILENAMES"] = str(mesa)
        import open3d as o3d

        self._o3d = o3d
        self.width, self.height = int(width), int(height)
        self._renderer = o3d.visualization.rendering.OffscreenRenderer(self.width, self.height)
        self._ground_bounds = None
        self._body_material = self._material("defaultLit", [0.4, 0.8, 0.4, 1])
        self._body_material.base_metallic = 0.0
        self._body_material.base_roughness = 0.72
        self._ground_material = self._material("defaultUnlit", [1, 1, 1, 1])
        self._line_material = self._material("unlitLine", [0.12, 0.3, 0.7, 1])
        self._line_material.line_width = 3

    @staticmethod
    def _body_color(background):
        if background is not None:
            return [0.4, 0.8, 0.4, 1.0]
        # The deployed world viewer uses sRGB #98bdff. Material colors are
        # linear, as in Three.js's color-managed MeshStandardMaterial.
        rgb = np.array([0x98, 0xBD, 0xFF], dtype=float) / 255
        return [*(((rgb + 0.055) / 1.055) ** 2.4), 1.0]

    def _lighting(self, extrinsic, background):
        """A frontal key and indirect fill preserve readable surface shading.

        Filament uses only one dominant directional light, so the old
        three-light Raymond rig cannot be copied literally. Its frontal light
        and ambient fill are represented by one key plus image-based lighting.
        """
        if background is not None:
            direction = extrinsic[:3, :3].T @ np.array([-0.35, 0.35, np.sqrt(0.755)])
            key_intensity, fill_intensity = 90000, 37500
        else:
            # The deployed world viewer's key is at (+2.5,+4,+3), in Y-up axes.
            direction = np.array([-2.5, -4.0, -3.0])
            key_intensity, fill_intensity = 100000, 45000
        direction = direction / np.linalg.norm(direction)
        self._renderer.scene.set_lighting(
            self._renderer.scene.LightingProfile.NO_SHADOWS, direction
        )
        scene = self._renderer.scene.scene
        scene.set_sun_light(direction, [1, 1, 1], key_intensity)
        # NO_SHADOWS disables the key as well as shadows in Open3D0.19.
        # Restore direct surface lighting, then turn off cast shadows alone.
        scene.enable_sun_light(True)
        self._renderer.scene.view.set_shadowing(False)
        scene.set_indirect_light_intensity(fill_intensity)

    def _material(self, shader, color):
        material = self._o3d.visualization.rendering.MaterialRecord()
        material.shader = shader
        material.base_color = color
        return material

    def _mesh(self, vertices, faces):
        mesh = self._o3d.geometry.TriangleMesh(
            self._o3d.utility.Vector3dVector(np.asarray(vertices, dtype=np.float64)),
            self._o3d.utility.Vector3iVector(np.asarray(faces, dtype=np.int32)),
        )
        mesh.compute_vertex_normals()
        return mesh

    def _remove(self, name):
        if self._renderer.scene.has_geometry(name):
            self._renderer.scene.remove_geometry(name)

    def _ground(self, bounds):
        bounds = None if bounds is None else tuple(map(float, bounds))
        if bounds == self._ground_bounds:
            return
        self._remove("ground")
        self._ground_bounds = bounds
        if bounds is None:
            return
        xmin, xmax, zmin, zmax = bounds
        xs = np.r_[np.arange(xmin, xmax, 0.5), xmax]
        zs = np.r_[np.arange(zmin, zmax, 0.5), zmax]
        vertices, faces, colors = [], [], []
        for i in range(len(xs) - 1):
            for j in range(len(zs) - 1):
                offset = len(vertices)
                vertices.extend(
                    [
                        [xs[i], 0, zs[j]],
                        [xs[i], 0, zs[j + 1]],
                        [xs[i + 1], 0, zs[j + 1]],
                        [xs[i + 1], 0, zs[j]],
                    ]
                )
                faces.extend([[offset, offset + 1, offset + 2], [offset, offset + 2, offset + 3]])
                color = [0.88] * 3 if (i + j) % 2 else [0.68] * 3
                colors.extend([color] * 4)
        mesh = self._mesh(vertices, faces)
        mesh.vertex_colors = self._o3d.utility.Vector3dVector(np.asarray(colors))
        self._renderer.scene.add_geometry("ground", mesh, self._ground_material)

    def render(
        self,
        vertices,
        faces,
        intrinsics,
        extrinsic,
        *,
        background=None,
        opacity=1.0,
        ground_bounds=None,
        trajectory=None,
    ):
        """Return RGB uint8, preserving the supplied full-image intrinsic matrix.

        Camera overlays default to the deployed opaque green surface; world
        views use the deployed light blue. ``opacity`` controls depth-masked
        compositing only when an RGB uint8
        background is supplied. Ground bounds are ``(xmin,xmax,zmin,zmax)`` at
        Y=0; an optional trajectory is an ``(N,3)`` line in the vertex frame.
        """
        if self._renderer is None:
            raise RuntimeError("MotionMeshRenderer is closed")
        if not 0 <= opacity <= 1:
            raise ValueError("Render opacity must be in [0,1]")
        if background is not None:
            background = np.asarray(background)
            if background.shape != (self.height, self.width, 3) or background.dtype != np.uint8:
                raise ValueError("Render background must be RGB uint8 with the viewport dimensions")
        vertices = np.asarray(vertices)
        intrinsics = np.asarray(intrinsics, dtype=np.float64)
        extrinsic = np.asarray(extrinsic, dtype=np.float64)
        renderer = self._renderer
        self._body_material.base_color = self._body_color(background)
        self._remove("body")
        renderer.scene.add_geometry("body", self._mesh(vertices, faces), self._body_material)
        self._ground(ground_bounds)
        self._remove("trajectory")
        if trajectory is not None and len(trajectory) > 1:
            points = np.asarray(trajectory, dtype=np.float64)
            indices = np.arange(len(points) - 1)
            lines = self._o3d.geometry.LineSet(
                self._o3d.utility.Vector3dVector(points),
                self._o3d.utility.Vector2iVector(np.stack((indices, indices + 1), axis=-1)),
            )
            renderer.scene.add_geometry("trajectory", lines, self._line_material)
        renderer.scene.set_background([1, 1, 1, 1] if background is None else [0, 0, 0, 0])
        self._lighting(extrinsic, background)
        renderer.setup_camera(intrinsics, extrinsic, self.width, self.height)
        # Keep the historical 1cm near plane and preserve distant world motion.
        view_depth = vertices @ extrinsic[2, :3] + extrinsic[2, 3]
        far = max(100.0, float(view_depth.max()) * 1.1)
        renderer.scene.camera.set_projection(
            intrinsics, 0.01, far, float(self.width), float(self.height)
        )
        rgb = np.asarray(renderer.render_to_image()).copy()
        if background is None:
            return rgb
        depth = np.asarray(renderer.render_to_depth_image(z_in_view_space=True))
        foreground = np.isfinite(depth) & (depth > 0)
        blended = np.rint(rgb.astype(np.float32) * opacity + background * (1 - opacity))
        return np.where(foreground[..., None], blended, background).clip(0, 255).astype(np.uint8)

    def close(self):
        """Release the native offscreen context; safe to call more than once."""
        self._renderer = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()
