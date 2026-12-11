import bpy
import numpy as np
from mathutils import Vector

# =========================
# USER PARAMETERS (mm)
# =========================
COLLECTION_NAME = "Arena_Generated"
filename = 'gapArray1to5_wPath'
save_gapPos = True

# Arena layout along +X
gap_lengths = [1.0, 1.5, 2.0, 2.5, 3, 3.5, 4.0, 4.5, 5.0]  # 6 gaps: 1..6 mm
platform_len = 5.0  # mm
platform_height = 5.0  # mm (platform top at z=1)
start_x = 0.0  # mm, arena starts here

# Arena cross-section
arena_width = 40.0  # mm (X is length, Y is width)
floor_thickness = 0.5  # mm (slab under everything)
add_walls = True
wall_thickness = 0.8  # mm
wall_height = 20.0  # mm above z=0

# Path curve
curve_name = "Fly_Path"
path_y = 0.0  # centerline at y=0
path_z_base = platform_height  # run along platform top
dip_depth = 0.5  # mm dip amount (bottom = base - dip_depth)
dip_offset = 0.1  # mm after gap start where dip begins
dip_halfwidth = 0.3  # mm controls dip "width"

# Materials (simple + smooth)
make_materials = True
roughness = 0.45
colors = {
    "Floor_Mat": (0.2, 0.2, 0.2, 1.0),
    "Platform_Mat": (0.50, 0.50, 0.50, 1.0),
    "Wall_Mat": (0.85, 0.85, 0.85, 1.0),
    "Path_Mat": (0.10, 0.60, 0.10, 1.0),  # just for visibility in Blender
}
# "Floor_Mat":    (0.12, 0.12, 0.12, 1.0)

# =========================
# SAFETY CHECKS
# =========================
min_gap = min(gap_lengths)
if dip_offset + 2 * dip_halfwidth > min_gap:
    raise ValueError(
        f"Dip doesn't fit in smallest gap ({min_gap}mm). "
        f"Need dip_offset + 2*dip_halfwidth <= {min_gap}."
    )

total_len = (len(gap_lengths) + 1) * platform_len + sum(gap_lengths)
print("Arena total length (mm):", total_len)  # should be 91.0 with defaults

gapArrayDims = np.array([[start_x, path_y - arena_width / 2, platform_height],
                         [start_x, path_y + arena_width / 2, platform_height],
                         [start_x + total_len, path_y - arena_width / 2, platform_height],
                         [start_x + total_len, path_y + arena_width / 2, platform_height]])


# =========================
# HELPERS
# =========================
def get_or_make_collection(name: str):
    col = bpy.data.collections.get(name)
    if col is None:
        col = bpy.data.collections.new(name)
        bpy.context.scene.collection.children.link(col)
    return col


def clear_collection(col):
    # remove objects in the collection from the file
    for obj in list(col.objects):
        bpy.data.objects.remove(obj, do_unlink=True)


def ensure_material(name, rgba, rough=0.45):
    mat = bpy.data.materials.get(name)
    if mat is None:
        mat = bpy.data.materials.new(name=name)
        mat.use_nodes = True
    # Simple Principled setup
    nodes = mat.node_tree.nodes
    principled = nodes.get("Principled BSDF")
    if principled:
        principled.inputs["Base Color"].default_value = rgba
        principled.inputs["Roughness"].default_value = rough
        principled.inputs["Metallic"].default_value = 0.0
    return mat


def assign_material(obj, mat):
    if obj.data.materials:
        obj.data.materials[0] = mat
    else:
        obj.data.materials.append(mat)


def add_cube(name, dims_xyz, loc_xyz, collection):
    bpy.ops.mesh.primitive_cube_add(location=loc_xyz)
    obj = bpy.context.active_object
    obj.name = name
    obj.dimensions = dims_xyz
    collection.objects.link(obj)
    # Remove from default scene collection if needed
    if obj.name in bpy.context.scene.collection.objects:
        bpy.context.scene.collection.objects.unlink(obj)
    return obj


# =========================
# CREATE / RESET COLLECTION
# =========================
col = get_or_make_collection(COLLECTION_NAME)
clear_collection(col)

# =========================
# MATERIALS
# =========================
mats = {}
if make_materials:
    for mat_name, rgba in colors.items():
        mats[mat_name] = ensure_material(mat_name, rgba, roughness)

# =========================
# BUILD FLOOR (slab under everything)
# =========================
arena_center_x = start_x + total_len / 2.0
floor_z_center = -floor_thickness / 2.0

floor = add_cube(
    name="Arena_Floor",
    dims_xyz=(total_len, arena_width, floor_thickness),
    loc_xyz=(arena_center_x, 0.0, floor_z_center),
    collection=col
)
if make_materials:
    assign_material(floor, mats["Floor_Mat"])
floor.select_set(True)
bpy.ops.object.shade_smooth()

# =========================
# BUILD PLATFORMS (7 platforms, 10mm each, height 1mm)
# =========================
platforms = []
x = start_x

for i in range(len(gap_lengths) + 1):
    # platform center
    plat_center_x = x + platform_len / 2.0
    plat_center_z = platform_height / 2.0

    plat = add_cube(
        name=f"Platform_{i + 1:02d}",
        dims_xyz=(platform_len, arena_width, platform_height),
        loc_xyz=(plat_center_x, 0.0, plat_center_z),
        collection=col
    )
    if make_materials:
        assign_material(plat, mats["Platform_Mat"])
    plat.select_set(True)
    bpy.ops.object.shade_smooth()
    platforms.append(plat)

    # advance x by platform + next gap (if any)
    x += platform_len
    if i < len(gap_lengths):
        x += float(gap_lengths[i])

# =========================
# OPTIONAL WALLS (along the sides)
# =========================
if add_walls:
    # walls sit on z=0 (their center is at wall_height/2)
    wall_center_z = wall_height / 2.0
    y_left = -arena_width / 2.0 - wall_thickness / 2.0
    y_right = arena_width / 2.0 + wall_thickness / 2.0

    left_wall = add_cube(
        name="Wall_Left",
        dims_xyz=(total_len, wall_thickness, wall_height),
        loc_xyz=(arena_center_x, y_left, wall_center_z),
        collection=col
    )
    right_wall = add_cube(
        name="Wall_Right",
        dims_xyz=(total_len, wall_thickness, wall_height),
        loc_xyz=(arena_center_x, y_right, wall_center_z),
        collection=col
    )

    #    end_wall = add_cube(
    #        name="Wall_End",
    #        dims_xyz=(wall_thickness, arena_width, wall_height),
    #        loc_xyz=(arena_center_x+total_len/2 +wall_thickness/2, (y_right +y_left)/2, wall_center_z),
    #        collection=col
    #    )
    if make_materials:
        assign_material(left_wall, mats["Wall_Mat"])
        assign_material(right_wall, mats["Wall_Mat"])
        # assign_material(end_wall, mats["Wall_Mat"])
    left_wall.select_set(True)
    right_wall.select_set(True)
    # end_wall.select_set(True)
    bpy.ops.object.shade_smooth()

# =========================
# BUILD PATH CURVE (Bezier with AUTO handles)
# =========================
# Remove old curve object if it exists anywhere
old = bpy.data.objects.get(curve_name)
if old:
    bpy.data.objects.remove(old, do_unlink=True)

points = []
x = start_x
y = path_y
z_base = path_z_base

# Start at very beginning of platform 1
points.append(Vector((x, y, z_base)))
gaps_startPos = []
gaps_endPos = []

# Build: platform1, gap1, platform2, ..., gap6, platform7
for i, gl in enumerate(gap_lengths):
    # end of current platform
    x_platform_end = x + platform_len
    points.append(Vector((x_platform_end, y, z_base)))

    gap_start = x_platform_end
    gap_end = gap_start + float(gl)

    # straight to dip start inside the gap
    dip_start_x = gap_start + dip_offset
    points.append(Vector((dip_start_x, y, z_base)))

    # dip down then back up
    points.append(Vector((dip_start_x + dip_halfwidth, y, z_base - dip_depth)))
    points.append(Vector((dip_start_x + 2 * dip_halfwidth, y, z_base)))

    # continue to end of gap
    points.append(Vector((gap_end, y, z_base)))

    gaps_startPos.append(gap_start)
    gaps_endPos.append(gap_end)

    # next platform starts at gap_end
    x = gap_end

# final platform end
points.append(Vector((x + platform_len, y, z_base)))

# Create curve datablock/object
curve_data = bpy.data.curves.new(curve_name, type='CURVE')
curve_data.dimensions = '3D'
curve_data.resolution_u = 24

spline = curve_data.splines.new(type='BEZIER')
spline.bezier_points.add(len(points) - 1)

for bp, co in zip(spline.bezier_points, points):
    bp.co = co
    bp.handle_left_type = 'AUTO'
    bp.handle_right_type = 'AUTO'

curve_obj = bpy.data.objects.new(curve_name, curve_data)
col.objects.link(curve_obj)

# Give curve a viewport-visible material (optional, for Blender only)
if make_materials and "Path_Mat" in mats:
    curve_data.materials.append(mats["Path_Mat"])

if save_gapPos:
    motionPath = np.asarray(points)
    fn = '/home/cora//Programming/blender/' + filename
    np.savez_compressed(fn, motionPath=motionPath, NrGaps=len(gap_lengths), gapArrayDims=gapArrayDims,
                        gap_lengths=np.asarray(gap_lengths), gaps_startPos=np.asarray(gaps_startPos),
                        gaps_endPos=np.asarray(gaps_endPos))
print(f"Created arena + '{curve_name}' with {len(points)} bezier points in collection '{COLLECTION_NAME}'.")
