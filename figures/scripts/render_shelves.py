"""Blender cutaways in shelf coordinates. Run with blender -b -P render_shelves.py."""
from __future__ import annotations
import json, math, os
from pathlib import Path
import bpy
from mathutils import Matrix, Vector
ROOT = Path(__file__).resolve().parents[2]
T = json.loads((Path(os.getenv("CORAL_DATA", ROOT/"data"))/"exact_trajectories.json").read_text())
OUT_DIR = Path(os.getenv("CORAL_BUILD", ROOT/"build"))/"renders"
OUT_DIR.mkdir(parents=True,exist_ok=True)

def srgb_to_linear(c: float) -> float:
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def hex_to_rgba(h: str, alpha: float = 1.0) -> tuple[float, float, float, float]:
    h = h.lstrip("#")
    r = srgb_to_linear(int(h[0:2], 16) / 255.0)
    g = srgb_to_linear(int(h[2:4], 16) / 255.0)
    b = srgb_to_linear(int(h[4:6], 16) / 255.0)
    return (r, g, b, alpha)


def clear_scene() -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = "BLENDER_EEVEE"
    scene.render.resolution_x = 1280
    scene.render.resolution_y = 1120
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"
    scene.render.film_transparent = True

    world = bpy.data.worlds.new("StudioWorld")
    scene.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    if bg:
        bg.inputs[0].default_value = hex_to_rgba("#F8FAFC", 1.0)
        bg.inputs[1].default_value = 0.42

    scene.view_settings.view_transform = "Standard"
    scene.view_settings.look = "None"
    scene.view_settings.exposure = -0.15

    if hasattr(scene.eevee, "taa_render_samples"):
        scene.eevee.taa_render_samples = 64
    if hasattr(scene.eevee, "use_gtao"):
        scene.eevee.use_gtao = True


def make_mat(name: str, hex_color: str, *, roughness: float = 0.55, metallic: float = 0.0, alpha: float = 1.0, emission: float = 0.0):
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    rgba = hex_to_rgba(hex_color, 1.0)
    bsdf.inputs["Base Color"].default_value = rgba
    bsdf.inputs["Roughness"].default_value = roughness
    bsdf.inputs["Metallic"].default_value = metallic
    if "Alpha" in bsdf.inputs:
        bsdf.inputs["Alpha"].default_value = alpha
    if emission > 0.0 and "Emission Color" in bsdf.inputs:
        bsdf.inputs["Emission Color"].default_value = rgba
        bsdf.inputs["Emission Strength"].default_value = emission
    if alpha < 1.0:
        if hasattr(mat, "surface_render_method"):
            mat.surface_render_method = "BLENDED"
        elif hasattr(mat, "blend_method"):
            mat.blend_method = "BLEND"
    return mat


def add_studio_lights() -> None:
    # Balanced directional studio lighting so shelf floor/walls show crisp tonal planes & soft grounded shadows
    key_data = bpy.data.lights.new("KeyLight", type="AREA")
    key_data.energy = 15.0
    key_data.size = 0.85
    key_data.color = (1.0, 0.99, 0.96)
    key = bpy.data.objects.new("KeyLight", key_data)
    bpy.context.collection.objects.link(key)
    key.location = (-0.75, -0.70, 1.25)
    key.rotation_euler = (Vector((0.18, 0.0, 0.08)) - key.location).to_track_quat("-Z", "Y").to_euler()

    fill_data = bpy.data.lights.new("FillLight", type="AREA")
    fill_data.energy = 7.5
    fill_data.size = 1.1
    fill_data.color = (0.92, 0.96, 1.0)
    fill = bpy.data.objects.new("FillLight", fill_data)
    bpy.context.collection.objects.link(fill)
    fill.location = (-0.65, 0.95, 0.80)
    fill.rotation_euler = (Vector((0.18, 0.0, 0.08)) - fill.location).to_track_quat("-Z", "Y").to_euler()

    rim_data = bpy.data.lights.new("RimLight", type="AREA")
    rim_data.energy = 6.0
    rim_data.size = 0.8
    rim = bpy.data.objects.new("RimLight", rim_data)
    bpy.context.collection.objects.link(rim)
    rim.location = (0.60, 0.15, 1.15)
    rim.rotation_euler = (Vector((0.18, 0.0, 0.08)) - rim.location).to_track_quat("-Z", "Y").to_euler()


def add_camera(loc: tuple[float, float, float], target: tuple[float, float, float], lens: float = 48.0) -> None:
    cam_data = bpy.data.cameras.new("StudioCam")
    cam_data.type = "ORTHO"
    cam_data.ortho_scale = .59
    cam_data.clip_start = 0.01
    cam_data.clip_end = 20.0
    cam = bpy.data.objects.new("StudioCam", cam_data)
    bpy.context.collection.objects.link(cam)
    cam.location = Vector(loc)
    cam.rotation_euler = (Vector(target) - cam.location).to_track_quat("-Z", "Y").to_euler()
    bpy.context.scene.camera = cam


def add_box(name: str, center, half_extents, yaw_rad: float, mat, bevel_m: float = 0.0025):
    bpy.ops.mesh.primitive_cube_add(size=2.0, location=center)
    obj = bpy.context.active_object
    obj.name = name
    obj.scale = half_extents
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    obj.rotation_euler = (0.0, 0.0, yaw_rad)
    if bevel_m > 0:
        mod = obj.modifiers.new("Bevel", "BEVEL")
        mod.width = min(bevel_m, min(half_extents) * 0.22)
        mod.segments = 2
    obj.data.materials.append(mat)
    return obj


def add_cylinder(name: str, center, radius: float, height: float, mat, vertices: int = 48):
    bpy.ops.mesh.primitive_cylinder_add(vertices=vertices, radius=radius, depth=height, location=center)
    obj = bpy.context.active_object
    obj.name = name
    for poly in obj.data.polygons:
        poly.use_smooth = True
    mod = obj.modifiers.new("Bevel", "BEVEL")
    mod.width = min(0.0022, radius * 0.12)
    mod.segments = 2
    obj.data.materials.append(mat)
    return obj


def add_segment_rod(name: str, p0, p1, radius: float, mat):
    v0, v1 = Vector(p0), Vector(p1)
    diff = v1 - v0
    length = diff.length
    if length < 1e-6:
        return None
    mid = (v0 + v1) * 0.5
    bpy.ops.mesh.primitive_cylinder_add(vertices=14, radius=radius, depth=length, location=mid)
    obj = bpy.context.active_object
    obj.name = name
    obj.rotation_euler = diff.to_track_quat("Z", "Y").to_euler()
    obj.data.materials.append(mat)
    return obj


def add_3d_arrow(name: str, p0, p1, shaft_r: float, head_r: float, head_len: float, mat):
    v0, v1 = Vector(p0), Vector(p1)
    diff = v1 - v0
    total = diff.length
    if total < head_len * 1.1:
        head_len = total * 0.45
    shaft_end = v0 + diff.normalized() * (total - head_len)
    add_segment_rod(f"{name}_shaft", v0, shaft_end, shaft_r, mat)
    cone_mid = shaft_end + diff.normalized() * (head_len * 0.5)
    bpy.ops.mesh.primitive_cone_add(vertices=20, radius1=head_r, radius2=0.0, depth=head_len, location=cone_mid)
    cone = bpy.context.active_object
    cone.name = f"{name}_head"
    cone.rotation_euler = diff.to_track_quat("Z", "Y").to_euler()
    cone.data.materials.append(mat)


def add_cutaway_shelf(mats: dict) -> None:
    walls = T["shelf"]["wall_aabbs_m"]
    # 0=back wall, 2=far left wall (y=+0.18), 3=floor
    for idx in (0, 2, 3):
        lo, hi = walls[idx]
        center = [(lo[i] + hi[i]) * 0.5 for i in range(3)]
        half = [(hi[i] - lo[i]) * 0.5 for i in range(3)]
        m = mats["shelf_floor"] if idx == 3 else (mats["shelf_back"] if idx == 0 else mats["shelf_side"])
        add_box(f"ShelfWall_{idx}", center, half, 0.0, m, bevel_m=0.001)

    # Crisp 60 mm metrological floor grid
    z_g = 0.0006
    for k in range(7):
        xg = k * 0.06
        add_segment_rod(f"GridX_{k}", (xg, -0.18, z_g), (xg, 0.18, z_g), 0.0008, mats["grid"])
    for k in range(-3, 4):
        yg = k * 0.06
        add_segment_rod(f"GridY_{k}", (0.0, yg, z_g), (0.36, yg, z_g), 0.0008, mats["grid"])

    # Clean wireframe outline of cutaway shelf envelope
    corners = [
        (0.0, -0.18, 0.0), (0.36, -0.18, 0.0), (0.36, 0.18, 0.0), (0.0, 0.18, 0.0),
        (0.0, -0.18, 0.27), (0.36, -0.18, 0.27), (0.36, 0.18, 0.27), (0.0, 0.18, 0.27),
    ]
    wire_edges = [(0, 4), (1, 5), (4, 5), (5, 6), (6, 7), (7, 4), (0, 1), (0, 3)]
    for i, (a, b) in enumerate(wire_edges):
        add_segment_rod(f"BayWire_{i}", corners[a], corners[b], 0.0012, mats["wire"])


def add_ghost_wireframe(name: str, cl: dict, mats: dict) -> None:
    """Clean CAD dashed-style wireframe outline for pre-push object footprint (zero alpha-sorting artifacts)."""
    x, y, yaw = cl["x"], cl["y"], cl["yaw"]
    z0, z1 = cl["bottom"] + 0.001, cl["bottom"] + cl["h"]
    c, s = math.cos(yaw), math.sin(yaw)
    if cl["kind"] == "cylinder":
        r = cl["hx"]
        n = 24
        for z in (z0, z1):
            for k in range(0, n, 2):
                a0 = 2 * math.pi * k / n
                a1 = 2 * math.pi * (k + 1) / n
                p0 = (x + r * math.cos(a0), y + r * math.sin(a0), z)
                p1 = (x + r * math.cos(a1), y + r * math.sin(a1), z)
                add_segment_rod(f"{name}_c_{z:.3f}_{k}", p0, p1, 0.0012, mats["ghost_wire"])
    else:
        hx, hy = cl["hx"], cl["hy"]
        local_c = [(-hx, -hy), (hx, -hy), (hx, hy), (-hx, hy)]
        w_bot = [(x + c * lx - s * ly, y + s * lx + c * ly, z0) for lx, ly in local_c]
        w_top = [(x + c * lx - s * ly, y + s * lx + c * ly, z1) for lx, ly in local_c]
        for i in range(4):
            add_segment_rod(f"{name}_b_{i}", w_bot[i], w_bot[(i + 1) % 4], 0.0013, mats["ghost_wire"])
            add_segment_rod(f"{name}_t_{i}", w_top[i], w_top[(i + 1) % 4], 0.0011, mats["ghost_wire"])
            add_segment_rod(f"{name}_v_{i}", w_bot[i], w_top[i], 0.0010, mats["ghost_wire"])


def add_scene_bodies(scene_dict: dict, mats: dict, highlight_clutter: dict[int, str] | None = None, ghost_clutter: dict[int, dict] | None = None) -> None:
    highlight_clutter = highlight_clutter or {}
    ghost_clutter = ghost_clutter or {}

    tg = scene_dict["target"]
    tc = (tg["x"], tg["y"], tg["bottom"] + tg["h"] * 0.5)
    if tg["kind"] == "cylinder":
        add_cylinder("Target", tc, tg["hx"], tg["h"], mats["target"])
        add_cylinder("TargetCap", (tg["x"], tg["y"], tg["bottom"] + tg["h"] + 0.0012), tg["hx"] * 0.70, 0.0022, mats["target_cap"])
    else:
        add_box("Target", tc, (tg["hx"], tg["hy"], tg["h"] * 0.5), tg["yaw"], mats["target"])

    for idx, cl in enumerate(scene_dict["clutter"]):
        mat_key = highlight_clutter.get(idx, "clutter_cool")
        cc = (cl["x"], cl["y"], cl["bottom"] + cl["h"] * 0.5)
        if cl["kind"] == "cylinder":
            add_cylinder(f"Clutter_{idx}", cc, cl["hx"], cl["h"], mats[mat_key])
        else:
            add_box(f"Clutter_{idx}", cc, (cl["hx"], cl["hy"], cl["h"] * 0.5), cl["yaw"], mats[mat_key])

    for idx, cl in ghost_clutter.items():
        add_ghost_wireframe(f"Ghost_{idx}", cl, mats)


def add_corridor_sweep(sweep_dict: dict, mats: dict, *, blocked: bool = False, show_gripper: bool = True, gripper_t: float = 0.62) -> None:
    wp = sweep_dict["waypoints_m"]
    p_start = Vector(wp["start"])
    p_cap = Vector(wp["capture"])
    x_ax = Vector(sweep_dict["x_axis_world"]).normalized()
    y_ax = Vector(sweep_dict["y_axis_world"]).normalized()
    z_ax = Vector(sweep_dict["z_axis_world"]).normalized()
    opening = float(sweep_dict["opening_m"])
    half_w = opening * 0.5 + 0.0075
    half_h = 0.013

    # Clip corridor entry neatly just in front of shelf opening (x = -0.055)
    if p_start.x < -0.055 and abs(x_ax.x) > 1e-4:
        t_clip = (-0.055 - p_start.x) / x_ax.x
        p_vis_start = p_start + x_ax * max(0.0, t_clip)
    else:
        p_vis_start = p_start

    vis_len = (p_cap - p_vis_start).length
    mid = (p_vis_start + p_cap) * 0.5
    yaw = math.atan2(x_ax.y, x_ax.x)

    vol_mat = mats["corr_blocked_fill"] if blocked else mats["corr_free_fill"]
    edge_mat = mats["corr_blocked_edge"] if blocked else mats["corr_free_edge"]
    add_box("CorridorVolume", mid, (vis_len * 0.5, half_w, half_h), yaw, vol_mat, bevel_m=0.0)

    # Crisp corridor rails (solid = free, dashed = rejected/blocked)
    for sy in (-half_w, half_w):
        for sz in (-half_h, half_h):
            off = y_ax * sy + z_ax * sz
            q0 = p_vis_start + off
            q1 = p_cap + off
            if blocked:
                n_seg = 9
                for k in range(n_seg):
                    if k % 2 == 0:
                        a = q0.lerp(q1, k / n_seg)
                        b = q0.lerp(q1, min(1.0, (k + 0.62) / n_seg))
                        add_segment_rod(f"RailB_{sy}_{sz}_{k}", a, b, 0.0019, edge_mat)
            else:
                add_segment_rod(f"RailF_{sy}_{sz}", q0, q1, 0.0020, edge_mat)

    if show_gripper:
        g_pos = p_vis_start.lerp(p_cap, gripper_t)
        g_mat = mats["gripper_blocked"] if blocked else mats["gripper"]
        parts = sweep_dict.get("open_parts", [])
        rot_m = Matrix((
            (x_ax.x, y_ax.x, z_ax.x, 0.0),
            (x_ax.y, y_ax.y, z_ax.y, 0.0),
            (x_ax.z, y_ax.z, z_ax.z, 0.0),
            (0.0, 0.0, 0.0, 1.0),
        ))
        for part in parts:
            lc = Vector(part["local_center_m"])
            he = part["half_extents_m"]
            wc = g_pos + (rot_m @ lc)
            add_box(f"Grip_{part['name']}", wc, he, yaw, g_mat, bevel_m=0.0012)


def make_palette_mats() -> dict:
    return {
        "shelf_floor": make_mat("ShelfFloor", "#F1F2F0", roughness=0.72),
        "shelf_back": make_mat("ShelfBack", "#E4E9F0", roughness=0.76),
        "shelf_side": make_mat("ShelfSide", "#ECEFF4", roughness=0.76),
        "grid": make_mat("Grid", "#94A3B8", roughness=0.8),
        "wire": make_mat("Wire", "#475569", roughness=0.5),
        "target": make_mat("Target", "#143960", roughness=0.36, metallic=0.14),
        "target_cap": make_mat("TargetCap", "#5294C1", roughness=0.28, emission=0.15),
        "clutter_cool": make_mat("ClutterCool", "#7B8799", roughness=0.55),
        "clutter_sand": make_mat("ClutterSand", "#E5AC57", roughness=0.48),
        "clutter_warn": make_mat("ClutterWarn", "#C55326", roughness=0.45),
        "ghost_wire": make_mat("GhostWire", "#9A4A18", roughness=0.55),
        "corr_free_fill": make_mat("CorrFreeFill", "#00756F", roughness=0.35, alpha=0.26),
        "corr_free_edge": make_mat("CorrFreeEdge", "#005955", roughness=0.35),
        "corr_blocked_fill": make_mat("CorrBlockedFill", "#C55326", roughness=0.35, alpha=0.26),
        "corr_blocked_edge": make_mat("CorrBlockedEdge", "#B5450E", roughness=0.35),
        "gripper": make_mat("Gripper", "#334155", roughness=0.38, metallic=0.32),
        "gripper_blocked": make_mat("GripperBlocked", "#9A3412", roughness=0.48, alpha=0.58),
        "push_arrow": make_mat("PushArrow", "#C55326", roughness=0.32, emission=0.12),
        "cam_body": make_mat("CamBody", "#6D4C9E", roughness=0.42),
        "cam_wire": make_mat("CamWire", "#7B5EA7", roughness=0.45),
    }



def plate(name,kind,index,block=False,pick=False,motion=None):
    clear_scene()
    mats=make_palette_mats()
    add_studio_lights()
    add_camera((-.53,-.38,.81) if kind=="B-2" else (-.65,.38,.63),(.137,0,.06))
    add_cutaway_shelf(mats)
    step=T["trajectories"][kind]["steps"][index]
    scene=step["scene_before"]
    colors={0:"clutter_sand",1:"clutter_warn"} if kind=="B-2" else {1:"clutter_warn" if block else "clutter_cool"}
    add_scene_bodies(scene,mats,highlight_clutter=colors)
    if block or pick:
        add_corridor_sweep(step["illustrative_blocked_sweep" if block else "commanded_grasp_sweep"],mats,
                           blocked=block,show_gripper=True,gripper_t=.40 if block else .60)
    if motion is not None:
        a=scene["clutter"][motion]
        b=step["scene_after"]["clutter"][motion]
        z=a["h"]+.025
        add_3d_arrow("Displacement",(a["x"],a["y"],z),(b["x"],b["y"],z),.004,.010,.019,mats["wire"])
    bpy.context.scene.render.filepath=str(OUT_DIR/(name+".png"))
    bpy.ops.render.render(write_still=True)

plate("visible","V",3,pick=True)
plate("obstructed","B-1",4,block=True)
plate("first","B-2",1,block=True,motion=1)
plate("second","B-2",3,motion=0)
plate("measure","B-2",5)
plate("grasp","B-2",7,pick=True)
