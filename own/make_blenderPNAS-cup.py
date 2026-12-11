import bpy, bmesh
from math import radians, tan, cos, sin, pi

# ------------------------- parameters -------------------------
R_MM              = 25.0    # inner radius of the arena (mm)
WALL_HEIGHT_MM    = 50.0    # height of the arena wall
WALL_THICKNESS_MM = 1.0     # wall grows outward, so the inner radius stays 25 mm
STRIPE_DEG        = 4.9     # requested angular width of each stripe (def:1.17 )
SUB               = 4       # mesh segments per stripe (smoothness)
DOT_DEG           = 3.9     # angular diameter of the dot and of the pin (def:0.98)
PIN_LENGTH_MM     = 4.0     # how far the pin protrudes inward from the wall
PIN_EMBED_MM      = 0.5     # extra pin length buried in the wall (no visible gap)
CAMERA_LOOKS_AT   = "dot"   # "dot" or "pin"
CAM_FOV_DEG       = 60
RES               = 1024
RENDER_PATH       = None    # e.g. "//arena.png" to render automatically

# ------------------------- stripe count -------------------------
# Nearest EVEN number of stripes so the black/white alternation closes around the ring
N_STRIPES = 2 * round(360.0 / STRIPE_DEG / 2)
S = 2 * pi / N_STRIPES                 # actual stripe width (rad)

# ------------------------- scene setup ------------------------
for obj in list(bpy.data.objects):
    bpy.data.objects.remove(obj, do_unlink=True)

scene = bpy.context.scene
scene.unit_settings.system = 'METRIC'
scene.unit_settings.scale_length = 0.001          # 1 Blender unit = 1 mm
scene.unit_settings.length_unit = 'MILLIMETERS'

scene.render.engine = 'CYCLES'
scene.cycles.samples = 64
scene.render.resolution_x = RES
scene.render.resolution_y = RES
scene.render.resolution_percentage = 100
scene.view_settings.view_transform = 'Standard'   # white stays white, black stays black

world = bpy.data.worlds.new("BlackWorld")
world.use_nodes = True
world.node_tree.nodes["Background"].inputs[0].default_value = (0, 0, 0, 1)
scene.world = world

def emission_material(name, color):
    """Unlit material so the pattern is independent of scene lighting."""
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    emit = nt.nodes.new("ShaderNodeEmission")
    emit.inputs["Color"].default_value = color
    emit.inputs["Strength"].default_value = 1.0
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    nt.links.new(emit.outputs["Emission"], out.inputs["Surface"])
    mat.diffuse_color = color
    return mat

white = emission_material("White", (1, 1, 1, 1))
black = emission_material("Black", (0, 0, 0, 1))

# ------------------------- striped wall -----------------------
def build_wall():
    z0, z1 = -WALL_HEIGHT_MM / 2, WALL_HEIGHT_MM / 2
    n_seg = N_STRIPES * SUB
    bm = bmesh.new()

    # Stripe i is centred on azimuth i*S, so stripe 0 (white) is centred on azimuth 0.
    bottom, top = [], []
    for m in range(n_seg):
        a = (m - SUB / 2) * S / SUB                # first vertex sits at the edge of stripe 0
        x, y = R_MM * cos(a), R_MM * sin(a)
        bottom.append(bm.verts.new((x, y, z0)))
        top.append(bm.verts.new((x, y, z1)))

    for m in range(n_seg):
        m2 = (m + 1) % n_seg
        stripe = m // SUB
        f = bm.faces.new((bottom[m], top[m], top[m2], bottom[m2]))
        f.material_index = 0 if stripe % 2 == 1 else 1  # normals point inward
        # f.material_index = 0 if stripe % 2 == 0 else 1               # 0 = white, 1 = black

    mesh = bpy.data.meshes.new("ArenaWallMesh")
    bm.to_mesh(mesh)
    bm.free()
    mesh.materials.append(black) # white
    mesh.materials.append(black)

    wall = bpy.data.objects.new("ArenaWall", mesh)
    scene.collection.objects.link(wall)

    # thickness goes opposite to the (inward) normals, i.e. outward
    mod = wall.modifiers.new("WallThickness", 'SOLIDIFY')
    mod.thickness = WALL_THICKNESS_MM
    mod.offset = -1
    return wall

wall = build_wall()

# ------------------------- dot (azimuth 0 deg, on the horizon, in white stripe 0) ----
eps = 0.005                                        # tiny offset to avoid z-fighting
r_dot = R_MM - eps
d_dot = 2 * r_dot * tan(radians(DOT_DEG) / 2)
bpy.ops.mesh.primitive_circle_add(
    vertices=64, radius=d_dot / 2, fill_type='NGON',
    location=(r_dot, 0, 0), rotation=(0, radians(90), 0))
dot = bpy.context.active_object
dot.name = "Dot"
dot.data.materials.append(white)
# dot.data.materials.append(black)

# ------------------------- pin (azimuth 180 deg, same height) -------------------------
tip_r = R_MM - PIN_LENGTH_MM                       # distance from camera to the pin's end face
d_pin = 2 * tip_r * tan(radians(DOT_DEG) / 2)      # end face then subtends DOT_DEG
length = PIN_LENGTH_MM + PIN_EMBED_MM
bpy.ops.mesh.primitive_cylinder_add(
    vertices=32, radius=d_pin / 2, depth=length,
    location=(-(tip_r + length / 2), 0, 0), rotation=(0, radians(90), 0))
pin = bpy.context.active_object
pin.name = "Pin"
pin.data.materials.append(white)
# pin.data.materials.append(black)

# ------------------------- camera at the center -------------------------
cam_data = bpy.data.cameras.new("ArenaCam")
cam_data.angle = radians(CAM_FOV_DEG)
cam_data.clip_start = 0.01
cam_data.clip_end = 200
cam = bpy.data.objects.new("ArenaCamera", cam_data)
scene.collection.objects.link(cam)
az = 0 if CAMERA_LOOKS_AT == "dot" else 180
cam.location = (0, 0, 0)
cam.rotation_euler = (radians(90), 0, radians(az - 90))   # looks horizontally toward azimuth az
scene.camera = cam

# ------------------------- report / optional render -------------------------
print(f"Stripes                  : {N_STRIPES} ({N_STRIPES // 2} white, {N_STRIPES // 2} black)")
print(f"Actual stripe width      : {S * 180 / pi:.4f} deg ({R_MM * S:.4f} mm arc at the wall)")
print(f"Dot diameter             : {d_dot:.4f} mm ({DOT_DEG} deg)")
print(f"Pin diameter             : {d_pin:.4f} mm (tip at r = {tip_r} mm)")

if RENDER_PATH:
    scene.render.filepath = RENDER_PATH
    bpy.ops.render.render(write_still=True)