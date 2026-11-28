"""Photoreal render of the FLIP water simulation in Blender (Cycles).

Run with Blender 3.6 or newer (4.x recommended), on a machine with a GPU if possible:

  blender -b -P render_water_blender.py -- fluid_out renders
  blender -b -P render_water_blender.py -- fluid_out renders --samples 64 --res 1280x720 --every 2   # quick pass
  blender -b -P render_water_blender.py -- fluid_out renders --frames 150 150                      # one still

Reads fluid_out/scene.txt, frames.txt, water_NNNN.bin and foam_NNNN.bin (written by flip),
builds a scene -- glass tank on a table with a metal frame, studio lighting and sky --
renders each frame to renders/frame_NNNN.png (frames already rendered are skipped, so a
long render can be stopped and resumed), then joins them into renders/water.mp4 with
Blender's own encoder. The tank moves with the shaking schedule from frames.txt.

Water: clear refractive surface (IOR 1.333) with blue-green absorption by depth.
Foam: white points sized by remaining life; spray smaller, bubbles below the surface.
Generated with assistance of claude code
"""
import math
import os
import sys

import bpy
import numpy as np

# ------------------------------------------------------------------------------ arguments
argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
if len(argv) < 2:
    print(__doc__)
    sys.exit(1)
SIM, OUT = argv[0], argv[1]
opts = {"--samples": "192", "--res": "1920x1080", "--every": "1", "--frames": None, "--no-video": None}
i = 2
while i < len(argv):
    if argv[i] == "--frames":
        opts["--frames"] = (int(argv[i + 1]), int(argv[i + 2])); i += 3
    elif argv[i] == "--no-video":
        opts["--no-video"] = True; i += 1
    else:
        opts[argv[i]] = argv[i + 1]; i += 2
SAMPLES = int(opts["--samples"])
RES = [int(v) for v in opts["--res"].lower().split("x")]
EVERY = int(opts["--every"])
os.makedirs(OUT, exist_ok=True)

scene_info = {}
for line in open(os.path.join(SIM, "scene.txt")):
    p = line.split()
    scene_info[p[0]] = p[1:]
LX, LY, LZ = (float(scene_info[k][0]) for k in ("Lx", "Ly", "Lz"))   # length, depth, height (m)
FPS = float(scene_info["fps"][0])
NFR = int(scene_info["frames"][0])
tank_x = {}
for line in open(os.path.join(SIM, "frames.txt")):
    if line.startswith("#"):
        continue
    p = line.split()
    tank_x[int(p[0])] = float(p[2])


# ------------------------------------------------------------------------------ helpers
def set_in(node, names, value):
    """set the first input that exists (socket names changed between Blender 3 and 4)"""
    for n in names:
        if n in node.inputs:
            node.inputs[n].default_value = value
            return


def principled(name, color, rough, transmission=0.0, ior=1.45, metallic=0.0, subsurface=0.0, alpha=1.0):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    b = m.node_tree.nodes.get("Principled BSDF")
    set_in(b, ["Base Color"], (*color, 1.0))
    set_in(b, ["Roughness"], rough)
    set_in(b, ["Metallic"], metallic)
    set_in(b, ["IOR"], ior)
    set_in(b, ["Transmission Weight", "Transmission"], transmission)
    set_in(b, ["Subsurface Weight", "Subsurface"], subsurface)
    set_in(b, ["Alpha"], alpha)
    return m, b


def box(name, size, loc, mat, parent=None):
    bpy.ops.mesh.primitive_cube_add(size=1, location=loc)
    o = bpy.context.active_object
    o.name = name
    o.scale = size
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    o.data.materials.append(mat)
    if parent:
        o.parent = parent
    return o


def read_water(k):
    with open(os.path.join(SIM, f"water_{k:04d}.bin"), "rb") as f:
        assert f.read(4) == b"WMSH"
        nv, nq = np.frombuffer(f.read(8), np.int32)
        v = np.frombuffer(f.read(12 * int(nv)), np.float32)
        q = np.frombuffer(f.read(16 * int(nq)), np.int32)
    return int(nv), int(nq), v, q


def read_foam(k):
    with open(os.path.join(SIM, f"foam_{k:04d}.bin"), "rb") as f:
        assert f.read(4) == b"FOAM"
        n = int(np.frombuffer(f.read(4), np.int32)[0])
        xyz = np.frombuffer(f.read(12 * n), np.float32)
        typ = np.frombuffer(f.read(n), np.uint8)
        life = np.frombuffer(f.read(4 * n), np.float32)
    return n, xyz, typ, life


def mesh_from_quads(name, nv, nq, v, q):
    me = bpy.data.meshes.new(name)
    me.vertices.add(nv)
    me.vertices.foreach_set("co", v)
    me.loops.add(4 * nq)
    me.loops.foreach_set("vertex_index", q)
    me.polygons.add(nq)
    me.polygons.foreach_set("loop_start", np.arange(0, 4 * nq, 4, dtype=np.int32))
    if bpy.app.version < (4, 0, 0):          # 4.x derives loop_total from loop_start
        me.polygons.foreach_set("loop_total", np.full(nq, 4, dtype=np.int32))
    me.polygons.foreach_set("use_smooth", np.ones(nq, dtype=bool))
    me.update(calc_edges=True)
    me.validate(clean_customdata=False)
    return me


def mesh_from_points(name, n, xyz, typ, life):
    me = bpy.data.meshes.new(name)
    me.vertices.add(n)
    me.vertices.foreach_set("co", xyz)
    # radius: foam fades as it ages; spray droplets are small, bubbles smaller still
    base = np.where(typ == 0, 0.0016, np.where(typ == 1, 0.0028, 0.0012)).astype(np.float32)
    rad = base * (0.35 + 0.65 * np.sqrt(life))
    a = me.attributes.new("radius_in", "FLOAT", "POINT")
    a.data.foreach_set("value", rad)
    me.update()
    return me


# ------------------------------------------------------------------------------ scene
bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene
sc.render.engine = "CYCLES"
sc.cycles.samples = SAMPLES
sc.cycles.use_denoising = True
sc.cycles.max_bounces = 24
sc.cycles.transmission_bounces = 16
sc.cycles.transparent_max_bounces = 16
sc.cycles.caustics_refractive = False
sc.cycles.caustics_reflective = False
sc.render.resolution_x, sc.render.resolution_y = RES
sc.render.fps = int(round(FPS))
sc.render.image_settings.file_format = "PNG"
try:
    sc.view_settings.view_transform = "AgX"
except TypeError:
    sc.view_settings.view_transform = "Filmic"

# GPU if there is one
try:
    prefs = bpy.context.preferences.addons["cycles"].preferences
    for kind in ("OPTIX", "CUDA", "HIP", "METAL", "ONEAPI"):
        try:
            prefs.compute_device_type = kind
        except TypeError:
            continue
        prefs.get_devices()
        gpus = [d for d in prefs.devices if d.type != "CPU"]
        if gpus:
            for d in prefs.devices:
                d.use = d.type != "CPU"
            sc.cycles.device = "GPU"
            print(f"Rendering on {kind}: {', '.join(d.name for d in gpus)}")
            break
    else:
        print("No GPU found: rendering on the CPU (slow; try --samples 64 --res 1280x720)")
except Exception as e:  # noqa: BLE001
    print("GPU setup skipped:", e)

# world: physical sky, a bit dimmed, so the glass and water have something to refract
world = bpy.data.worlds.new("World")
sc.world = world
world.use_nodes = True
wn = world.node_tree.nodes
bg = wn.get("Background")
try:
    sky = wn.new("ShaderNodeTexSky")
    for t in ("NISHITA", "MULTIPLE_SCATTERING", "SINGLE_SCATTERING", "PREETHAM"):
        try:
            sky.sky_type = t
            break
        except TypeError:
            continue
    if hasattr(sky, "sun_elevation"):
        sky.sun_elevation = math.radians(35)
        sky.sun_rotation = math.radians(210)
    world.node_tree.links.new(sky.outputs[0], bg.inputs[0])
    bg.inputs[1].default_value = 0.35
except Exception:  # noqa: BLE001
    bg.inputs[0].default_value = (0.75, 0.8, 0.85, 1)
    bg.inputs[1].default_value = 0.8

# materials
glass, _ = principled("Glass", (0.95, 0.98, 1.0), 0.0, transmission=1.0, ior=1.5)
frame_mat, _ = principled("BrushedSteel", (0.55, 0.56, 0.58), 0.28, metallic=1.0)
table_mat, tb = principled("Table", (0.30, 0.22, 0.16), 0.45)
floor_mat, _ = principled("Floor", (0.18, 0.18, 0.19), 0.6)
backdrop_mat, _ = principled("Backdrop", (0.62, 0.64, 0.66), 0.8)
# wood grain on the table
nt = table_mat.node_tree
noise = nt.nodes.new("ShaderNodeTexWave")
noise.inputs["Scale"].default_value = 3.0
set_in(noise, ["Distortion"], 6.0)
ramp = nt.nodes.new("ShaderNodeValToRGB")
ramp.color_ramp.elements[0].color = (0.22, 0.14, 0.09, 1)
ramp.color_ramp.elements[1].color = (0.42, 0.30, 0.20, 1)
nt.links.new(noise.outputs[0], ramp.inputs[0])
nt.links.new(ramp.outputs[0], tb.inputs["Base Color"])

water, wb = principled("Water", (1.0, 1.0, 1.0), 0.005, transmission=1.0, ior=1.333)
wnodes = water.node_tree.nodes
absorb = wnodes.new("ShaderNodeVolumeAbsorption")
absorb.inputs["Color"].default_value = (0.55, 0.82, 0.80, 1)
absorb.inputs["Density"].default_value = 2.5
water.node_tree.links.new(absorb.outputs[0], wnodes.get("Material Output").inputs["Volume"])
foam_mat, fb = principled("Foam", (0.96, 0.97, 0.98), 0.35, subsurface=0.25)

# tank: glass panes (6 mm) around the water box, steel corner posts, all on a moving rig
rig = bpy.data.objects.new("TankRig", None)
sc.collection.objects.link(rig)
gt, eps = 0.006, 0.0005
H = LZ + 0.02
box("GlassBottom", (LX + 2 * gt, LY + 2 * gt, gt), (LX / 2, LY / 2, -gt / 2 - eps), glass, rig)
box("GlassFront", (LX + 2 * gt, gt, H), (LX / 2, -gt / 2 - eps, H / 2), glass, rig)
box("GlassBack", (LX + 2 * gt, gt, H), (LX / 2, LY + gt / 2 + eps, H / 2), glass, rig)
box("GlassLeft", (gt, LY, H), (-gt / 2 - eps, LY / 2, H / 2), glass, rig)
box("GlassRight", (gt, LY, H), (LX + gt / 2 + eps, LY / 2, H / 2), glass, rig)
fw = 0.018
for x in (-gt - fw / 2, LX + gt + fw / 2):
    for y in (-gt - fw / 2, LY + gt + fw / 2):
        box("Post", (fw, fw, H + fw), (x, y, H / 2 - fw / 2), frame_mat, rig)
for y in (-gt - fw / 2, LY + gt + fw / 2):
    box("Rail", (LX + 2 * gt + 2 * fw, fw, fw), (LX / 2, y, -fw / 2 - gt), frame_mat, rig)
    box("TopRail", (LX + 2 * gt + 2 * fw, fw, fw), (LX / 2, y, H + fw / 2), frame_mat, rig)

# table, floor and backdrop (static)
box("Table", (LX * 2.4, LY * 3.2, 0.05), (LX / 2, LY / 2, -gt - fw - 0.025), table_mat)
box("Floor", (30, 30, 0.02), (LX / 2, LY / 2, -0.9), floor_mat)
box("Backdrop", (30, 0.02, 12), (LX / 2, LY * 4.5, 5), backdrop_mat)

# water and foam objects (data swapped every frame)
water_obj = bpy.data.objects.new("Water", bpy.data.meshes.new("w0"))
water_obj.data.materials.append(water)
water_obj.parent = rig
sc.collection.objects.link(water_obj)
sub = water_obj.modifiers.new("Smooth", "SUBSURF")
sub.levels = 0
sub.render_levels = 1

foam_obj = bpy.data.objects.new("Foam", bpy.data.meshes.new("f0"))
foam_obj.parent = rig
sc.collection.objects.link(foam_obj)
gn = bpy.data.node_groups.new("FoamPoints", "GeometryNodeTree")
if hasattr(gn, "interface"):
    gn.interface.new_socket(name="Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    gn.interface.new_socket(name="Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
else:
    gn.inputs.new("NodeSocketGeometry", "Geometry")
    gn.outputs.new("NodeSocketGeometry", "Geometry")
gi = gn.nodes.new("NodeGroupInput")
go = gn.nodes.new("NodeGroupOutput")
m2p = gn.nodes.new("GeometryNodeMeshToPoints")
attr = gn.nodes.new("GeometryNodeInputNamedAttribute")
attr.data_type = "FLOAT"
attr.inputs["Name"].default_value = "radius_in"
smat = gn.nodes.new("GeometryNodeSetMaterial")
smat.inputs["Material"].default_value = foam_mat
gn.links.new(gi.outputs[0], m2p.inputs["Mesh"])
gn.links.new(attr.outputs["Attribute"], m2p.inputs["Radius"])
gn.links.new(m2p.outputs["Points"], smat.inputs["Geometry"])
gn.links.new(smat.outputs["Geometry"], go.inputs[0])
foam_obj.modifiers.new("Points", "NODES").node_group = gn

# lights: soft key from the front-left, rim from behind, plus the sky's sun
def area(name, loc, rot, size, energy, color=(1, 1, 1)):
    l = bpy.data.lights.new(name, "AREA")
    l.size = size
    l.energy = energy
    l.color = color
    o = bpy.data.objects.new(name, l)
    o.location = loc
    o.rotation_euler = rot
    sc.collection.objects.link(o)

area("Key", (LX * 0.1 - 1.2, -1.6, 1.6), (math.radians(55), 0, math.radians(-35)), 1.6, 900)
area("Rim", (LX * 1.1 + 0.8, LY + 1.4, 1.2), (math.radians(-55), 0, math.radians(150)), 1.2, 600, (0.9, 0.95, 1.0))
area("Top", (LX / 2, LY / 2, 2.2), (0, 0, 0), 2.0, 300)

# camera: three-quarter view, slightly above the water line
cam = bpy.data.objects.new("Camera", bpy.data.cameras.new("Camera"))
cam.data.lens = 42
cam.location = (LX * 0.5 - 0.55, -1.75, 0.62)
sc.collection.objects.link(cam)
target = bpy.data.objects.new("Target", None)
target.location = (LX * 0.5, LY * 0.5, LZ * 0.32)
sc.collection.objects.link(target)
tr = cam.constraints.new("TRACK_TO")
tr.target = target
tr.track_axis = "TRACK_NEGATIVE_Z"
tr.up_axis = "UP_Y"
sc.camera = cam

# ------------------------------------------------------------------------------ frames
first, last = opts["--frames"] if opts["--frames"] else (0, NFR - 1)
done = []
for k in range(first, last + 1, EVERY):
    out = os.path.join(OUT, f"frame_{k:04d}.png")
    if os.path.exists(out):
        done.append(out)
        continue
    nv, nq, v, q = read_water(k)
    old = water_obj.data
    water_obj.data = mesh_from_quads(f"w{k}", nv, nq, v, q)
    water_obj.data.materials.append(water)
    bpy.data.meshes.remove(old)
    n, xyz, typ, life = read_foam(k)
    old = foam_obj.data
    foam_obj.data = mesh_from_points(f"f{k}", n, xyz, typ, life)
    bpy.data.meshes.remove(old)
    rig.location = (tank_x.get(k, 0.0), 0, 0)
    sc.render.filepath = out
    bpy.ops.render.render(write_still=True)
    done.append(out)
    print(f"rendered frame {k} ({len(done)} of {(last - first) // EVERY + 1})", flush=True)

# ------------------------------------------------------------------------------ video
if not opts["--no-video"] and len(done) > 1:
    try:
        vs = bpy.data.scenes.new("Video")
        vs.render.resolution_x, vs.render.resolution_y = RES
        vs.render.fps = max(1, int(round(FPS / EVERY)))
        ed = vs.sequence_editor_create()
        coll = ed.sequences if hasattr(ed, "sequences") else ed.strips
        strip = coll.new_image("frames", done[0], 1, 1)
        for f in done[1:]:
            strip.elements.append(os.path.basename(f))
        vs.frame_start, vs.frame_end = 1, len(done)
        vs.render.image_settings.file_format = "FFMPEG"
        vs.render.ffmpeg.format = "MPEG4"
        vs.render.ffmpeg.codec = "H264"
        vs.render.ffmpeg.constant_rate_factor = "HIGH"
        vs.render.filepath = os.path.join(OUT, "water.mp4")
        bpy.ops.render.render(animation=True, scene=vs.name)
        print("wrote", os.path.join(OUT, "water.mp4"))
    except Exception as e:  # noqa: BLE001
        print("Could not assemble the video inside Blender:", e)
        print("Join the PNGs with: ffmpeg -framerate 30 -i frame_%04d.png -pix_fmt yuv420p water.mp4")
