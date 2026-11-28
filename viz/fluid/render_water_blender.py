"""Photoreal render of the FLIP water simulation in Blender (Cycles).

Run with Blender 4.x or 5.x, on a machine with a GPU if possible:

  blender -b -P render_water_blender.py -- fluid_out renders                                   # 30 fps, defaults
  blender -b -P render_water_blender.py -- fluid_out renders --samples 32 --res 1280x720        # laptop CPU
  blender -b -P render_water_blender.py -- fluid_out renders --frames 120 120                  # one test still

Options
  --samples N        Cycles samples per pixel (default 64; the denoiser cleans up the rest)
  --res WxH          resolution (default 1280x720)
  --every N          render every Nth simulation frame (default 1 = full 30 fps)
  --frames A B       only frames A..B
  --hdri NAME        environment lighting from Blender's bundled HDRIs: interior (default),
                     courtyard, city, forest, studio, sunrise, sunset, night
  --exposure E       brighten (+) or darken (-) the image in stops (default 0)
  --foam-scale S     multiply foam/spray/bubble sizes (default 1.0; 0.7 = less white)
  --wall             plain plaster wall behind the tank instead of the HDRI room
  --static-camera    no slow camera drift
  --no-video         skip joining the frames into water.mp4

Reads fluid_out/scene.txt, frames.txt, water_NNNN.bin and foam_NNNN.bin (written by flip),
builds a glass tank on a wooden table in a room lit by an HDRI plus a low sun through the
"window", renders each frame to renders/frame_NNNN.png (frames already rendered are
skipped, so a long render can be stopped and resumed), then joins them into
renders/water.mp4 with Blender's own encoder. The tank moves with the shaking schedule
from frames.txt.

Realism features
  water   : refractive (IOR 1.333), depth-based blue-green absorption, animated micro-ripples
            on the surface, light-transmitting shadows (no black shadow under the tank)
  glass   : 6 mm panes with a faint green edge tint, IOR 1.52, bevelled edges
  foam    : surface foam (soft, translucent white), spray (bright droplets),
            bubbles (air in water, IOR 0.75, so they look silvery like real bubbles)
  camera  : 50 mm, shallow depth of field focused on the water, slow drift
  colour  : AgX view transform with a medium-high-contrast look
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
SIM, OUT = os.path.abspath(argv[0]), os.path.abspath(argv[1])
FLAGS = {"--no-video", "--wall", "--static-camera"}
opts = {"--samples": "64", "--res": "1280x720", "--every": "1", "--frames": None,
        "--hdri": "interior", "--exposure": "0", "--foam-scale": "1.0"}
i = 2
while i < len(argv):
    if argv[i] == "--frames":
        opts["--frames"] = (int(argv[i + 1]), int(argv[i + 2])); i += 3
    elif argv[i] in FLAGS:
        opts[argv[i]] = True; i += 1
    else:
        opts[argv[i]] = argv[i + 1]; i += 2
SAMPLES = int(opts["--samples"])
RES = [int(v) for v in opts["--res"].lower().split("x")]
EVERY = int(opts["--every"])
FOAM_SCALE = float(opts["--foam-scale"])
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
def try_set(obj, attr, *values):
    """set the first value Blender accepts (enum names / properties differ between versions)"""
    for v in values:
        try:
            setattr(obj, attr, v)
            return True
        except (AttributeError, TypeError, ValueError):
            continue
    return False


def set_in(node, names, value):
    """set the first input that exists (socket names changed between Blender 3, 4 and 5)"""
    for n in names:
        if n in node.inputs:
            try:
                node.inputs[n].default_value = value
            except (TypeError, ValueError):
                pass
            return node.inputs[n]
    return None


def new_material(name):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    return m, m.node_tree.nodes, m.node_tree.links


def principled(name, color, rough, transmission=0.0, ior=1.45, metallic=0.0, subsurface=0.0):
    m, nodes, _ = new_material(name)
    b = nodes.get("Principled BSDF")
    set_in(b, ["Base Color"], (*color, 1.0))
    set_in(b, ["Roughness"], rough)
    set_in(b, ["Metallic"], metallic)
    set_in(b, ["IOR"], ior)
    set_in(b, ["Transmission Weight", "Transmission"], transmission)
    set_in(b, ["Subsurface Weight", "Subsurface"], subsurface)
    return m, b


def light_shadows(mat, bsdf_socket, tint):
    """Cycles makes refractive objects cast black shadows unless caustics are on (slow and
    noisy). Real water and glass let most light through, so shadow rays see a tinted
    transparent shader instead -- the usual production trick."""
    nodes, links = mat.node_tree.nodes, mat.node_tree.links
    out = nodes.get("Material Output")
    lp = nodes.new("ShaderNodeLightPath")
    tr = nodes.new("ShaderNodeBsdfTransparent")
    tr.inputs["Color"].default_value = (*tint, 1)
    mix = nodes.new("ShaderNodeMixShader")
    links.new(lp.outputs["Is Shadow Ray"], mix.inputs[0])
    links.new(bsdf_socket, mix.inputs[1])
    links.new(tr.outputs[0], mix.inputs[2])
    links.new(mix.outputs[0], out.inputs["Surface"])


def bevel(o, width, segments=3):
    b = o.modifiers.new("Bevel", "BEVEL")
    b.width = width
    b.segments = segments
    try_set(b, "limit_method", "ANGLE")
    try_set(b, "harden_normals", True)
    return b


def box(name, size, loc, mat, parent=None, bev=0.0):
    bpy.ops.mesh.primitive_cube_add(size=1, location=loc)
    o = bpy.context.active_object
    o.name = name
    o.scale = size
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    o.data.materials.append(mat)
    if bev > 0:
        bevel(o, bev)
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
        xyz = np.frombuffer(f.read(12 * n), np.float32).reshape(-1, 3)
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


# whitewater types written by flip: 0 = spray, 1 = surface foam, 2 = bubble
BASE_RADIUS = {0: 0.0014, 1: 0.0026, 2: 0.0011}


def points_mesh(name, xyz, life, base):
    """point cloud with a per-point radius; size shrinks as the particle ages, plus a
    stable per-particle jitter so the foam does not look like identical beads"""
    n = len(xyz)
    me = bpy.data.meshes.new(name)
    me.vertices.add(n)
    if n:
        me.vertices.foreach_set("co", np.ascontiguousarray(xyz, dtype=np.float32).ravel())
        h = np.abs(np.sin(xyz[:, 0] * 12.9898 + xyz[:, 1] * 78.233 + xyz[:, 2] * 37.719) * 43758.5453) % 1.0
        rad = base * FOAM_SCALE * (0.3 + 0.7 * np.sqrt(life)) * (0.6 + 0.8 * h)
        a = me.attributes.new("radius_in", "FLOAT", "POINT")
        a.data.foreach_set("value", rad.astype(np.float32))
    me.update()
    return me


# ------------------------------------------------------------------------------ render settings
bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene
sc.render.engine = "CYCLES"
cy = sc.cycles
cy.samples = SAMPLES
try_set(cy, "use_adaptive_sampling", True)
try_set(cy, "adaptive_threshold", 0.02)
cy.use_denoising = True
try_set(cy, "denoiser", "OPENIMAGEDENOISE")
try_set(cy, "denoising_input_passes", "RGB_ALBEDO_NORMAL")
try_set(cy, "denoising_prefilter", "ACCURATE")
try_set(cy, "denoising_quality", "HIGH")
cy.max_bounces = 24
try_set(cy, "diffuse_bounces", 3)
try_set(cy, "glossy_bounces", 6)
cy.transmission_bounces = 20
cy.transparent_max_bounces = 24
try_set(cy, "volume_bounces", 1)
cy.caustics_refractive = False
cy.caustics_reflective = False
try_set(cy, "blur_glossy", 0.5)               # "Filter Glossy": fewer fireflies through glass
try_set(cy, "sample_clamp_indirect", 8.0)
try_set(cy, "use_light_tree", True)
try_set(sc.render, "use_persistent_data", True)   # keep the static scene between frames
sc.render.resolution_x, sc.render.resolution_y = RES
sc.render.resolution_percentage = 100
sc.render.fps = int(round(FPS))
sc.render.image_settings.file_format = "PNG"
try_set(sc.view_settings, "view_transform", "AgX", "Filmic")
try_set(sc.view_settings, "look", "AgX - Medium High Contrast", "Medium High Contrast",
        "Filmic - Medium High Contrast", "None")
sc.view_settings.exposure = float(opts["--exposure"])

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
            cy.device = "GPU"
            print(f"Rendering on {kind}: {', '.join(d.name for d in gpus)}")
            break
    else:
        print("No GPU found: rendering on the CPU (slow; try --samples 32 --res 1280x720)")
except Exception as e:  # noqa: BLE001
    print("GPU setup skipped:", e)

# ------------------------------------------------------------------------------ world
world = bpy.data.worlds.new("World")
sc.world = world
world.use_nodes = True
wn, wl = world.node_tree.nodes, world.node_tree.links
bg = wn.get("Background")
hdri_ok = False
try:
    folder = bpy.utils.system_resource("DATAFILES", path="studiolights/world")
    files = sorted(f for f in os.listdir(folder) if f.lower().endswith((".exr", ".hdr")))
    want = [f for f in files if f.lower().startswith(opts["--hdri"].lower())] or files
    env = wn.new("ShaderNodeTexEnvironment")
    env.image = bpy.data.images.load(os.path.join(folder, want[0]))
    tc = wn.new("ShaderNodeTexCoord")
    mp = wn.new("ShaderNodeMapping")
    set_in(mp, ["Rotation"], (0, 0, math.radians(110)))
    wl.new(tc.outputs["Generated"], mp.inputs["Vector"])
    wl.new(mp.outputs[0], env.inputs["Vector"])
    wl.new(env.outputs["Color"], bg.inputs["Color"])
    bg.inputs["Strength"].default_value = 0.8
    hdri_ok = True
    print("HDRI:", want[0])
except Exception as e:  # noqa: BLE001
    print("No bundled HDRI, using a physical sky:", e)
    sky = wn.new("ShaderNodeTexSky")
    try_set(sky, "sky_type", "NISHITA", "MULTIPLE_SCATTERING", "SINGLE_SCATTERING", "PREETHAM")
    if hasattr(sky, "sun_elevation"):
        sky.sun_elevation = math.radians(35)
        sky.sun_rotation = math.radians(210)
    wl.new(sky.outputs[0], bg.inputs[0])
    bg.inputs[1].default_value = 0.35

# ------------------------------------------------------------------------------ materials
# glass: faint green tint (iron in soda-lime glass), light shadows
glass, gb = principled("Glass", (0.93, 0.98, 0.96), 0.0, transmission=1.0, ior=1.52)
light_shadows(glass, gb.outputs[0], (0.92, 0.97, 0.95))

# brushed steel frame
frame_mat, fb = principled("BrushedSteel", (0.62, 0.63, 0.65), 0.24, metallic=1.0)
set_in(fb, ["Anisotropic"], 0.6)

# wood table: rings + fine grain + roughness variation + bump
table_mat, tb = principled("Table", (0.30, 0.22, 0.16), 0.42)
nt, nl = table_mat.node_tree.nodes, table_mat.node_tree.links
tco = nt.new("ShaderNodeTexCoord")
tmap = nt.new("ShaderNodeMapping")
set_in(tmap, ["Scale"], (1.0, 9.0, 1.0))                # stretch along the boards
nl.new(tco.outputs["Object"], tmap.inputs["Vector"])
grain_noise = nt.new("ShaderNodeTexNoise")
set_in(grain_noise, ["Scale"], 6.0)
set_in(grain_noise, ["Detail"], 8.0)
nl.new(tmap.outputs[0], grain_noise.inputs["Vector"])
wave = nt.new("ShaderNodeTexWave")
set_in(wave, ["Scale"], 2.2)
set_in(wave, ["Distortion"], 7.0)
set_in(wave, ["Detail"], 4.0)
nl.new(tmap.outputs[0], wave.inputs["Vector"])
ramp = nt.new("ShaderNodeValToRGB")
ramp.color_ramp.elements[0].color = (0.16, 0.09, 0.05, 1)
ramp.color_ramp.elements[1].color = (0.40, 0.26, 0.15, 1)
nl.new(wave.outputs[0], ramp.inputs[0])
nl.new(ramp.outputs[0], tb.inputs["Base Color"])
rmap = nt.new("ShaderNodeMapRange")
set_in(rmap, ["To Min"], 0.30)
set_in(rmap, ["To Max"], 0.55)
nl.new(grain_noise.outputs["Fac"], rmap.inputs[0])
nl.new(rmap.outputs[0], tb.inputs["Roughness"])
tbump = nt.new("ShaderNodeBump")
set_in(tbump, ["Strength"], 0.15)
set_in(tbump, ["Distance"], 0.001)
nl.new(wave.outputs[0], tbump.inputs["Height"])
nl.new(tbump.outputs["Normal"], tb.inputs["Normal"])

floor_mat, _ = principled("Floor", (0.10, 0.10, 0.11), 0.55)

# plaster wall (only with --wall)
wall_mat, wlb = principled("Plaster", (0.70, 0.69, 0.66), 0.85)
wnt, wnl = wall_mat.node_tree.nodes, wall_mat.node_tree.links
pn = wnt.new("ShaderNodeTexNoise")
set_in(pn, ["Scale"], 25.0)
set_in(pn, ["Detail"], 10.0)
pb = wnt.new("ShaderNodeBump")
set_in(pb, ["Strength"], 0.08)
wnl.new(pn.outputs["Fac"], pb.inputs["Height"])
wnl.new(pb.outputs["Normal"], wlb.inputs["Normal"])

# water: clear surface, absorption by depth, animated micro-ripples, light shadows
water, wb = principled("Water", (1.0, 1.0, 1.0), 0.01, transmission=1.0, ior=1.333)
wnodes, wlinks = water.node_tree.nodes, water.node_tree.links
absorb = wnodes.new("ShaderNodeVolumeAbsorption")
absorb.inputs["Color"].default_value = (0.50, 0.80, 0.76, 1)
absorb.inputs["Density"].default_value = 3.0
wlinks.new(absorb.outputs[0], wnodes.get("Material Output").inputs["Volume"])
rip_co = wnodes.new("ShaderNodeTexCoord")
ripple = wnodes.new("ShaderNodeTexNoise")
try_set(ripple, "noise_dimensions", "4D")
set_in(ripple, ["Scale"], 55.0)
set_in(ripple, ["Detail"], 6.0)
set_in(ripple, ["Roughness"], 0.55)
wlinks.new(rip_co.outputs["Object"], ripple.inputs["Vector"])
wbump = wnodes.new("ShaderNodeBump")
set_in(wbump, ["Strength"], 0.12)
set_in(wbump, ["Distance"], 0.0015)
wlinks.new(ripple.outputs["Fac"], wbump.inputs["Height"])
wlinks.new(wbump.outputs["Normal"], wb.inputs["Normal"])
light_shadows(water, wb.outputs[0], (0.80, 0.93, 0.92))


def mixed(name, a, b, fac):
    """mix of two BSDF nodes made by the caller"""
    m, nodes, links = new_material(name)
    for n in list(nodes):
        if n.type != "OUTPUT_MATERIAL":
            nodes.remove(n)
    out = nodes.get("Material Output")
    na = nodes.new(a[0]); nb = nodes.new(b[0])
    for k, v in a[1].items():
        set_in(na, [k], v)
    for k, v in b[1].items():
        set_in(nb, [k], v)
    mix = nodes.new("ShaderNodeMixShader")
    mix.inputs[0].default_value = fac
    links.new(na.outputs[0], mix.inputs[1])
    links.new(nb.outputs[0], mix.inputs[2])
    links.new(mix.outputs[0], out.inputs["Surface"])
    return m


# surface foam: dense white, light leaks through it
foam_mat = mixed("Foam", ("ShaderNodeBsdfDiffuse", {"Color": (0.92, 0.94, 0.95, 1)}),
                 ("ShaderNodeBsdfTranslucent", {"Color": (0.90, 0.95, 0.96, 1)}), 0.35)
# spray: bright, partly see-through droplets
spray_mat = mixed("Spray", ("ShaderNodeBsdfTranslucent", {"Color": (0.95, 0.97, 0.98, 1)}),
                  ("ShaderNodeBsdfGlossy", {"Color": (1, 1, 1, 1), "Roughness": 0.1}), 0.4)
# bubbles: air inside water has relative IOR 1/1.333 -> silvery total-internal-reflection look
bubble_mat, nodes, links = new_material("Bubble")
for n in list(nodes):
    if n.type != "OUTPUT_MATERIAL":
        nodes.remove(n)
gl = nodes.new("ShaderNodeBsdfGlass")
set_in(gl, ["IOR"], 0.75)
set_in(gl, ["Roughness"], 0.0)
links.new(gl.outputs[0], nodes.get("Material Output").inputs["Surface"])

# ------------------------------------------------------------------------------ tank
rig = bpy.data.objects.new("TankRig", None)
sc.collection.objects.link(rig)
gt, eps = 0.006, 0.0005
H = LZ + 0.02
box("GlassBottom", (LX + 2 * gt, LY + 2 * gt, gt), (LX / 2, LY / 2, -gt / 2 - eps), glass, rig, 0.0012)
box("GlassFront", (LX + 2 * gt, gt, H), (LX / 2, -gt / 2 - eps, H / 2), glass, rig, 0.0012)
box("GlassBack", (LX + 2 * gt, gt, H), (LX / 2, LY + gt / 2 + eps, H / 2), glass, rig, 0.0012)
box("GlassLeft", (gt, LY, H), (-gt / 2 - eps, LY / 2, H / 2), glass, rig, 0.0012)
box("GlassRight", (gt, LY, H), (LX + gt / 2 + eps, LY / 2, H / 2), glass, rig, 0.0012)
fw = 0.018
for x in (-gt - fw / 2, LX + gt + fw / 2):
    for y in (-gt - fw / 2, LY + gt + fw / 2):
        box("Post", (fw, fw, H + fw), (x, y, H / 2 - fw / 2), frame_mat, rig, 0.002)
for y in (-gt - fw / 2, LY + gt + fw / 2):
    box("Rail", (LX + 2 * gt + 2 * fw, fw, fw), (LX / 2, y, -fw / 2 - gt), frame_mat, rig, 0.002)
    box("TopRail", (LX + 2 * gt + 2 * fw, fw, fw), (LX / 2, y, H + fw / 2), frame_mat, rig, 0.002)
# rubber feet so the rig visibly sits on the table
rubber, _ = principled("Rubber", (0.03, 0.03, 0.03), 0.7)
for x in (0.04, LX - 0.04):
    for y in (-gt - fw / 2, LY + gt + fw / 2):
        box("Foot", (0.04, fw * 1.2, 0.008), (x, y, -gt - fw - 0.004), rubber, rig, 0.002)

# table, floor, optional wall (static)
TABLE_TOP = -gt - fw - 0.008
box("Table", (LX * 2.6, LY * 3.4, 0.045), (LX / 2, LY / 2, TABLE_TOP - 0.0225), table_mat, bev=0.004)
box("Floor", (30, 30, 0.02), (LX / 2, LY / 2, -0.9), floor_mat)
if opts.get("--wall") or not hdri_ok:
    box("Wall", (30, 0.02, 12), (LX / 2, LY * 4.5, 5), wall_mat)

# ------------------------------------------------------------------------------ water and foam objects
water_obj = bpy.data.objects.new("Water", bpy.data.meshes.new("w0"))
water_obj.data.materials.append(water)
water_obj.parent = rig
sc.collection.objects.link(water_obj)
sub = water_obj.modifiers.new("Smooth", "SUBSURF")
sub.levels = 0
sub.render_levels = 1


def points_node_group(name, mat):
    gn = bpy.data.node_groups.new(name, "GeometryNodeTree")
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
    smat.inputs["Material"].default_value = mat
    gn.links.new(gi.outputs[0], m2p.inputs["Mesh"])
    gn.links.new(attr.outputs["Attribute"], m2p.inputs["Radius"])
    gn.links.new(m2p.outputs["Points"], smat.inputs["Geometry"])
    gn.links.new(smat.outputs["Geometry"], go.inputs[0])
    return gn


white_objs = {}
for t, (nm, mat) in {0: ("Spray", spray_mat), 1: ("Foam", foam_mat), 2: ("Bubbles", bubble_mat)}.items():
    o = bpy.data.objects.new(nm, bpy.data.meshes.new(nm + "0"))
    o.parent = rig
    sc.collection.objects.link(o)
    o.modifiers.new("Points", "NODES").node_group = points_node_group(nm + "Points", mat)
    white_objs[t] = o

# ------------------------------------------------------------------------------ lights
def light(name, kind, loc, rot, energy, size=1.0, color=(1, 1, 1)):
    l = bpy.data.lights.new(name, kind)
    l.energy = energy
    l.color = color
    if kind == "AREA":
        l.size = size
    o = bpy.data.objects.new(name, l)
    o.location = loc
    o.rotation_euler = rot
    sc.collection.objects.link(o)
    return o, l

# low warm sun from behind-left through the "window": sharp glints on the waves
sun_o, sun = light("Sun", "SUN", (0, 0, 5), (math.radians(62), 0, math.radians(200)), 3.2,
                   color=(1.0, 0.95, 0.88))
try_set(sun, "angle", math.radians(0.8))
# soft fill from the camera side and a cool rim behind the tank
light("Key", "AREA", (LX * 0.1 - 1.2, -1.6, 1.6), (math.radians(55), 0, math.radians(-35)), 420, 1.8)
light("Rim", "AREA", (LX * 1.1 + 0.8, LY + 1.4, 1.2), (math.radians(-55), 0, math.radians(150)), 350,
      1.4, (0.88, 0.94, 1.0))

# ------------------------------------------------------------------------------ camera
cam = bpy.data.objects.new("Camera", bpy.data.cameras.new("Camera"))
cam.data.lens = 50
cam.data.sensor_width = 36
CAM0 = (LX * 0.5 - 0.62, -2.05, 0.58)
cam.location = CAM0
sc.collection.objects.link(cam)
target = bpy.data.objects.new("Target", None)
target.location = (LX * 0.5, LY * 0.45, LZ * 0.30)
sc.collection.objects.link(target)
tr = cam.constraints.new("TRACK_TO")
tr.target = target
tr.track_axis = "TRACK_NEGATIVE_Z"
tr.up_axis = "UP_Y"
sc.camera = cam
try:
    cam.data.dof.use_dof = True
    cam.data.dof.focus_object = target
    cam.data.dof.aperture_fstop = 3.5
    cam.data.dof.aperture_blades = 7
except AttributeError:
    pass


def camera_at(k):
    """slow, smooth drift (like a slider shot) so the frame never feels locked off"""
    if opts.get("--static-camera"):
        return CAM0
    s = k / max(1, NFR - 1)                  # 0 -> 1 over the clip
    e = 0.5 - 0.5 * math.cos(math.pi * s)    # ease in/out
    return (CAM0[0] + 0.22 * e, CAM0[1] + 0.10 * e, CAM0[2] - 0.05 * e)


# ------------------------------------------------------------------------------ frames
first, last = opts["--frames"] if opts["--frames"] else (0, NFR - 1)
done = []
total = (last - first) // EVERY + 1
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
    for t, o in white_objs.items():
        sel = typ == t
        old = o.data
        o.data = points_mesh(f"{o.name}{k}", xyz[sel], life[sel], BASE_RADIUS[t])
        bpy.data.meshes.remove(old)
    set_in(ripple, ["W"], k / FPS * 1.2)     # ripples evolve over time
    rig.location = (tank_x.get(k, 0.0), 0, 0)
    cam.location = camera_at(k)
    sc.frame_set(k)
    sc.render.filepath = out
    bpy.ops.render.render(write_still=True)
    done.append(out)
    print(f"rendered frame {k} ({len(done)} of {total})", flush=True)

# ------------------------------------------------------------------------------ video
if not opts.get("--no-video") and len(done) > 1:
    try:
        vs = bpy.data.scenes.new("Video")
        vs.render.resolution_x, vs.render.resolution_y = RES
        vs.render.resolution_percentage = 100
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
        try_set(vs.render.ffmpeg, "constant_rate_factor", "PERC_LOSSLESS", "HIGH")
        vs.render.filepath = os.path.join(OUT, "water.mp4")
        bpy.ops.render.render(animation=True, scene=vs.name)
        print("wrote", os.path.join(OUT, "water.mp4"))
    except Exception as e:  # noqa: BLE001
        print("Could not assemble the video inside Blender:", e)
        print("Join the PNGs with: ffmpeg -framerate 30 -i frame_%04d.png -pix_fmt yuv420p water.mp4")
