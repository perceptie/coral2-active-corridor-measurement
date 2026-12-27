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
    scene.render.engine = "CYCLES"
    scene.cycles.samples = int(os.environ.get('CORAL_SAMPLES', 24))
    scene.cycles.use_denoising = True
    scene.cycles.max_bounces = 5
    scene.cycles.seed = 38
    scene.render.resolution_x = 1440
    scene.render.resolution_y = 1220
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"
    scene.render.film_transparent = True

    world = bpy.data.worlds.new("StudioWorld")
    scene.world = world
    bg = world.node_tree.nodes.get("Background")
    if bg:
        bg.inputs[0].default_value = hex_to_rgba("#F8FAFC", 1.0)
        bg.inputs[1].default_value = 0.38

    scene.view_settings.view_transform = "Standard"
    scene.view_settings.look = "None"
    scene.view_settings.exposure = -0.19



def make_mat(name: str, hex_color: str, *, roughness: float = 0.55, metallic: float = 0.0, alpha: float = 1.0, emission: float = 0.0):
    mat = bpy.data.materials.new(name=name)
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
    key_data.energy = 14.8
    key_data.size = 0.68
    key_data.color = (1.0, 0.99, 0.96)
    key = bpy.data.objects.new("KeyLight", key_data)
    bpy.context.collection.objects.link(key)
    key.location = (-0.68, -0.60, 1.28)
    key.rotation_euler = (Vector((0.18, 0.0, 0.08)) - key.location).to_track_quat("-Z", "Y").to_euler()

    fill_data = bpy.data.lights.new("FillLight", type="AREA")
    fill_data.energy = 4.5
    fill_data.size = 1.1
    fill_data.color = (0.92, 0.96, 1.0)
    fill = bpy.data.objects.new("FillLight", fill_data)
    bpy.context.collection.objects.link(fill)
    fill.location = (-0.65, 0.95, 0.80)
    fill.rotation_euler = (Vector((0.18, 0.0, 0.08)) - fill.location).to_track_quat("-Z", "Y").to_euler()

    rim_data = bpy.data.lights.new("RimLight", type="AREA")
    rim_data.energy = 6.2
    rim_data.size = 0.46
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
    n = (cam.location-Vector(target)).normalized()
    right = (Vector((1,0,0)) - n*n.x).normalized()
    cam.rotation_euler = Matrix((right,n.cross(right),n)).transposed().to_euler()
    cam.data.ortho_scale = .518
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
        mod.segments = 4
    obj.data.materials.append(mat)
    return obj


def add_cylinder(name: str, center, radius: float, height: float, mat, vertices: int = 112):
    bpy.ops.mesh.primitive_cylinder_add(vertices=vertices, radius=radius, depth=height, location=center)
    obj = bpy.context.active_object
    obj.name = name
    for poly in obj.data.polygons:
        poly.use_smooth = len(poly.vertices) == 4
    mod = obj.modifiers.new("Bevel", "BEVEL")
    mod.width = min(0.0022, radius * 0.12)
    mod.segments = 4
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



def palette():
    return {k:make_mat(k, col, roughness=rough, metallic=metal) for k,col,rough,metal in [
        ("shelf","#D6DFE8",.70,.08),("floor","#E4E8EC",.72,.02),("edge","#97A8B8",.56,.15),
        ("mug","#1264B0",.29,.09), ("neutral","#8E9CAC",.54,.04),("amber","#F7B948",.39,.04),
        ("coral","#E26532",.43,.04),("path","#007E76",.42,.04),("cold","#234765",.32,.22),
        ("void","#993332",.43,.05),("motion","#2F435A",.4,.06)]}


def envelope(m):
    # Floor and the lower strips of the far walls. The ceiling and near walls are cut away.
    for i in [0,1,2,3]:
        lo,hi = map(Vector,T["shelf"]["wall_aabbs_m"][i])
        if i != 3:
            hi.z = .034 if i in [0,1] else .004
        add_box("frame_%d"%i, (lo+hi)*.5,(hi-lo)*.5,0,m["shelf" if i!=3 else "floor"],.001)
    for k in range(7):
        y = -.18 + .06*k
        add_box("ruler",(.008,y,.00004),(.008,.00085,.00004),0,m["edge"],0)
        add_box("ruler",(.06*k,.173,.00004),(.0010,.007,.00004),0,m["edge"],0)


def solid(name,b,mat):
    z = b['bottom']+b['h']/2
    q = b['x'],b['y'],z
    if b['kind']=='cylinder':
        add_cylinder(name,q,b['hx'],b['h'],mat)
    else:
        add_box(name,q,(b['hx'],b['hy'],b['h']/2),b['yaw'],mat)


def dashed(name,p,q,mat,rad=.00165,period=.017):
    n=max(1,round((q-p).length/period))
    for i in range(n):
        add_segment_rod(name,p.lerp(q,i/n),p.lerp(q,(i+.58)/n),rad,mat)


def hand(m,s,show):
    x,y,z = [Vector(s[k+'_axis_world']) for k in "xyz"]
    R=Matrix((x,y,z)).transposed()
    a,c=[Vector(s["waypoints_m"][k]) for k in ("start","capture")]
    u=a.lerp(c,(-.017-a.x)/(c.x-a.x))
    for part in s["open_parts"]:
        p=c+R@Vector(part['local_center_m'])
        dx,dy,dz=part['half_extents_m']
        name=part['name']
        finger='finger' in name
        if finger:
            v=p+x*dx
            start=u+(v-c)
            if show:
                add_segment_rod("track",start,v,.00195,m["path"])
            else:
                dashed("test",start,v,m["void"])
        if show:
            add_box(name,p,(dx,dy,dz),math.atan2(x.y,x.x),m['path' if finger else 'cold'],.0018)
        else:
            corners=[p+x*dx*i+y*dy*j+z*dz for i,j in [(1,1),(1,-1),(-1,-1),(-1,1)]]
            for q,r in zip(corners,corners[1:]+corners[:1]):
                dashed(name,q,r,m["void"],.0015,.011)


def plate(name,kind,index,draw=None,motion=None):
    clear_scene()
    m=palette()
    add_studio_lights()
    chain=kind=="B-2"
    add_camera((-.30,.49,1.50) if chain else (-.11,.49,1.40),(.170,.004,.047))
    envelope(m)
    step=T["trajectories"][kind]["steps"][index]
    scene=step["scene_before"]
    solid("mug",scene["target"],m["mug"])
    for i,b in enumerate(scene["clutter"]):
        color=("amber" if i==0 else "coral") if chain else ("coral" if i==1 else "neutral")
        solid("clutter_%d"%i,b,m[color])
    if draw:
        hand(m,step[draw+"_sweep"],draw=="commanded_grasp")
    if motion is not None:
        a=scene["clutter"][motion]
        b=step["scene_after"]["clutter"][motion]
        z=a["h"]+.009
        add_3d_arrow("displacement",(a["x"],a["y"],z),(b["x"],b["y"],z),.0045,.012,.021,m["motion"])
    settings=bpy.context.scene.render
    settings.filepath=str(OUT_DIR/(name+".png"))
    bpy.ops.render.render(write_still=True)


for spec in [("direct","V",3,"commanded_grasp"),("blocked","B-1",4,"illustrative_blocked"),
             ("after","B-1",9,"commanded_grasp"),("move1","B-2",1,None,1),
             ("move2","B-2",3,None,0),("updated","B-2",5),("take","B-2",7,"commanded_grasp")]:
    if os.getenv("CORAL_PLATE",spec[0])==spec[0]:
        plate(*spec)
