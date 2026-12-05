extends Node3D
# Fly Brain Lab 3D: the game client. The fly's world rules and its real brain run in Python
# (server.py); this draws the arena, the fly and the brain in 3D, and sends the player's actions.
# Look: a quiet monochrome void. The only colour is the brain.

const HOST := "127.0.0.1"
var PORT := 47800          # override with the user arg  port=NNNNN
const DIRS := [Vector2(1, 0), Vector2(1, 1), Vector2(0, 1), Vector2(-1, 1), Vector2(-1, 0), Vector2(-1, -1), Vector2(0, -1), Vector2(1, -1)]
const AREA := ["#ff5a5a", "#ffa040", "#ffe040", "#50ff8a", "#40f0ff", "#5aa0ff", "#c090ff"]
const CAT := {6: "#ff8c1a", 10: "#ff3df2", 11: "#ff2e63", 12: "#ffd60a", 13: "#2ee86b"}
# real brain regions (FlyWire super classes): optic, central, sensory, visual projection, ascending,
# descending, sensory ascending, visual centrifugal, motor, endocrine, other
const REGION_COL := ["#3d6bff", "#19c2b0", "#ffb020", "#8a5cff", "#4cd964", "#ff5a4a", "#9be15d", "#b48cff", "#ff3b3b", "#ff5ad1", "#8a8a96"]
const REGION_NAME := ["optic lobes", "central brain", "sensory", "visual projection", "ascending", "descending", "sensory ascending", "visual centrifugal", "motor", "endocrine", "other"]
const INK := "#e9e9ec"       # text
const DIM := "#86868e"       # secondary text
const LINE := "#ffffff22"    # hairlines
const VOID := "#08080a"      # background

var tcp := StreamPeerTCP.new()
var acc := ""
var connected := false
var retry := 0.0
var W := 52
var H := 24
var st := {}

var cam: Camera3D
var cam_yaw := 0.5
var cam_pitch := 0.62
var cam_dist := 24.0
var orbiting := false
var follow := true       # F toggles between following the fly and the whole arena
var free_cam := false    # G: free roam camera (WASD move, Q/E down/up, Shift fast, right-drag look)
var pov := false         # V: first person, through its eyes
var eye_env: Environment
var pov_vp: SubViewport
var pov_cam: Camera3D
var look_yaw := 0.0
var look_pitch := 0.0
var arena: Node3D
var fly: Node3D
var fly_rig := {}
var male_rig := {}
var sun: DirectionalLight3D
var world_env: Environment
var male: Node3D
var hop := 0.0
var last_fly := Vector2(-1, -1)
var nodes := {}          # "kind:x:y" -> Node3D for items, glass and rocks
var shadow_disc: MeshInstance3D
var bird: Node3D
var rim: DirectionalLight3D
var grid_node: MeshInstance3D
var room: Node3D
var room_s := 0.0          # game units per metre when the fly lives in the bedroom; 0 = the plain arena
var lamps := []            # [light or material, full energy]: on at night, off by day
var surfaces := []         # [name, height, x0, y0, x1, y1] in cells: desk, bed... it can fly to and walk on
var was_flying := false
var room_boxes := []       # AABBs of the walls and furniture, in game units: the camera stops short of them

var brain_mm: MultiMesh      # every neuron: solid, dim specks
var brain_spark: MultiMesh   # firing neurons only: bright, additive, on top
const SPARKS := 20000        # ponytail: a seizure can light more than this; extra sparks just aren't drawn

# chart mode (C): command traces, feelings, regions firing, whole-brain raster. Fed by every state message.
const CMD_N := 200           # 10 s of 50 ms states
const FEEL_N := 1200         # 60 s
const CMD_MAX := 400.0       # Hz: one shared scale for every command row
const FEEL := [["pleasure", "joy", "#e24d8b"], ["pain", "hurt", "#eb6263"], ["frustration", "frus", "#d28e05"],
               ["hunger", "hunger", "#00a888"], ["sleep need", "sleep", "#9887ef"]]
const RASTER_ROWS := 180
const SENSE_MAX := 200.0     # Hz: one shared scale for every sense row
var sense_names := []
var sense_hist := []         # per sense: Array of Hz, oldest first
var cmd_names := []
var cmd_hist := []           # per command: Array of Hz, oldest first
var feel_hist := []          # per feeling: Array of 0..1+
var brain_region := PackedInt32Array()
var region_size := PackedInt32Array()
var region_rate := PackedFloat32Array()    # smoothed share of each region's cells firing
var raster_bin := PackedInt32Array()       # neuron -> raster row (rows grouped by region)
var raster_img: Image
var raster_tex: ImageTexture
var raster_col := 0
var brain_pivot: Node3D
var brain_rest := PackedColorArray()
var brain_cat := PackedInt32Array()
var brain_glow := {}     # neuron index -> glow 0..1
var brain_lit := PackedColorArray()    # each neuron's colour when it fires
var brain_cam: Camera3D
var brain_yaw := 0.0
var brain_pitch := 0.0
var brain_zoom := 2.6
var brain_touched := false
var brain_mode := false   # B: the brain fills the screen, stimulation controls on the left
var stim_buttons := {}
var fly_cam: Camera3D
var eye_vps := []         # what each eye sees (left, right): two small cameras on its head, streamed to the brain
var eye_cams := []
const EYE_PX := 64
const EYE_YAW := 0.96     # each eye looks 55 degrees out from straight ahead; 120 degrees wide
var brain_pos := PackedVector3Array()
var sel_neuron := -1
var drug_buttons := {}
var lesion_buttons := {}
var rec_hist := {}        # pinned neuron -> recent firing rates (Hz), one per 50 ms
var raster_hist := []     # recent spike patterns of the last pinned neuron's type
var raster_type := ""
const TRACE_COL := ["#ffd60a", "#19c2b0", "#ff5ad1", "#6f8dff", "#ff5a4a", "#9be15d"]
const HIST_N := 200       # 10 s of history

const TOP_BAR := 84
# the views, one at a time, switched from the top bar or by key: [name, tab label, how to move around in it]
const VIEWS := [["fly", "Fly  F", "right-drag orbit   ·   wheel zoom   ·   arrows move the fly   ·   space pause   ·   H hide panels"],
    ["room", "Room  R", "right-drag orbit   ·   pick a tool under Place, then click a surface   ·   H hide panels"],
    ["eyes", "Eyes  V", "through its eyes, in grey as its brain gets it   ·   H hide panels"],
    ["free", "Free  G", "WASD move   ·   Q / E down, up   ·   Shift fast   ·   right-drag look   ·   H hide panels"],
    ["brain", "Brain  B", "click a neuron to inspect it   ·   right-drag turn   ·   wheel zoom"],
    ["charts", "Charts  C", "every signal it sends and feels, live"]]
const VIEW_KEYS := {KEY_F: "fly", KEY_R: "room", KEY_V: "eyes", KEY_G: "free", KEY_B: "brain", KEY_C: "charts"}
var view := "fly"
var view_tabs := {}
var panels_hidden := false
var ui := {}
var tool := ""
var tool_buttons := {}
var test_mode := false
var test_t := 0.0
var test_shots := []


func _ready() -> void:
    var args := OS.get_cmdline_user_args()
    test_mode = "test" in args
    for a in args:
        if a.begins_with("shot="):
            test_shots.append(a.substr(5))
        if a.begins_with("port="):
            PORT = int(a.substr(5))
    build_world()
    fly_rig = build_rig(false)
    fly = fly_rig.root
    fly.scale = Vector3.ONE * 1.35
    male_rig = build_rig(true)                               # the courting male: smaller, dark tail end
    male = male_rig.root
    male.scale = Vector3.ONE * 1.15
    male.visible = false
    build_threat()
    build_ui()
    build_eyes()
    set_view("fly")
    tcp.connect_to_host(HOST, PORT)


# ------------------------------------------------------------------ network
func _process(delta: float) -> void:
    poll(delta)
    animate(delta)
    update_eyes()
    if test_mode and connected and not st.is_empty():
        run_test(delta)


func poll(delta: float) -> void:
    tcp.poll()
    var s := tcp.get_status()
    if s == StreamPeerTCP.STATUS_CONNECTED:
        if not connected:
            connected = true
            ui.status.text = ""
        var n := tcp.get_available_bytes()
        if n > 0:
            var r: Array = tcp.get_partial_data(n)
            if r[0] == OK:
                acc += (r[1] as PackedByteArray).get_string_from_utf8()
                var nl := acc.rfind("\n")
                if nl >= 0:
                    var chunk := acc.substr(0, nl)
                    acc = acc.substr(nl + 1)
                    var latest = null
                    for line in chunk.split("\n", false):
                        var m = JSON.parse_string(line)
                        if m == null:
                            continue
                        if m["type"] == "init":
                            on_init(m)
                        elif m["type"] == "neuron":
                            show_neuron(m)
                        else:
                            on_events(m)
                            latest = m
                    if latest != null:
                        on_state(latest)
    elif s == StreamPeerTCP.STATUS_ERROR or s == StreamPeerTCP.STATUS_NONE:
        connected = false
        retry -= delta
        if retry <= 0.0:
            retry = 1.0
            tcp = StreamPeerTCP.new()
            tcp.connect_to_host(HOST, PORT)
            ui.status.text = "waking the brain"


func send(d: Dictionary) -> void:
    if connected:
        tcp.put_data((JSON.stringify(d) + "\n").to_utf8_buffer())


# ------------------------------------------------------------------ materials and meshes
func mat(color: String, rough := 0.5, metal := 0.0, alpha := 1.0, emission := 0.0, unshaded := false) -> StandardMaterial3D:
    var m := StandardMaterial3D.new()
    var c := Color(color)
    c.a = alpha
    m.albedo_color = c
    m.roughness = rough
    m.metallic = metal
    if alpha < 1.0:
        m.transparency = BaseMaterial3D.TRANSPARENCY_ALPHA
        m.cull_mode = BaseMaterial3D.CULL_DISABLED
    if emission > 0.0:
        m.emission_enabled = true
        m.emission = Color(color)
        m.emission_energy_multiplier = emission
    if unshaded:
        m.shading_mode = BaseMaterial3D.SHADING_MODE_UNSHADED
    return m


func mesh_node(mesh: Mesh, m: Material) -> MeshInstance3D:
    var n := MeshInstance3D.new()
    n.mesh = mesh
    n.material_override = m
    return n


func sphere(r: float, segs := 32) -> SphereMesh:
    var s := SphereMesh.new()
    s.radius = r
    s.height = r * 2.0
    s.radial_segments = segs
    s.rings = segs / 2
    return s


func box(size: Vector3) -> BoxMesh:
    var b := BoxMesh.new()
    b.size = size
    return b


func cyl(r_top: float, r_bot: float, h: float) -> CylinderMesh:
    var c := CylinderMesh.new()
    c.top_radius = r_top
    c.bottom_radius = r_bot
    c.height = h
    c.radial_segments = 12
    return c


func cell_pos(x: float, y: float) -> Vector3:
    return Vector3(x - W / 2.0 + 0.5, 0.0, y - H / 2.0 + 0.5)


# ------------------------------------------------------------------ the void, the grid, the arena
func build_world() -> void:
    var env := Environment.new()
    env.background_mode = Environment.BG_COLOR
    env.background_color = Color(VOID)
    env.ambient_light_source = Environment.AMBIENT_SOURCE_COLOR
    env.ambient_light_color = Color("#9a9aa6")
    env.ambient_light_energy = 0.45
    env.fog_enabled = true
    env.fog_light_color = Color(VOID)
    env.fog_density = 0.018
    var we := WorldEnvironment.new()
    we.environment = env
    add_child(we)
    world_env = env
    var key := DirectionalLight3D.new()
    sun = key
    key.rotation_degrees = Vector3(-58, 30, 0)
    key.light_energy = 1.25
    key.shadow_enabled = true
    add_child(key)
    rim = DirectionalLight3D.new()
    rim.rotation_degrees = Vector3(-20, 200, 0)
    rim.light_energy = 0.35
    add_child(rim)
    cam = Camera3D.new()
    cam.fov = 42
    add_child(cam)
    cam.current = true
    var grid := ShaderMaterial.new()
    var sh := Shader.new()
    sh.code = """
shader_type spatial;
render_mode unshaded, cull_disabled, depth_draw_never;
varying vec3 wp;
void vertex() { wp = (MODEL_MATRIX * vec4(VERTEX, 1.0)).xyz; }
void fragment() {
    vec2 c = wp.xz;
    vec2 g = abs(fract(c - 0.5) - 0.5) / fwidth(c);
    float line = 1.0 - min(min(g.x, g.y), 1.0);
    vec2 g4 = abs(fract(c / 4.0 - 0.5) - 0.5) / fwidth(c / 4.0);
    float major = 1.0 - min(min(g4.x, g4.y), 1.0);
    float fade = exp(-length(c) * 0.035);
    ALBEDO = vec3(1.0);
    ALPHA = (line * 0.05 + major * 0.09) * fade;
}
"""
    grid.shader = sh
    var plane := PlaneMesh.new()
    plane.size = Vector2(240, 240)
    var g := mesh_node(plane, grid)
    grid_node = g
    g.position.y = -0.01
    add_child(g)
    arena = Node3D.new()
    add_child(arena)
    build_arena()


func build_arena() -> void:
    for c in arena.get_children():
        c.queue_free()
    if room_s > 0.0:                                            # the bedroom floor is the arena
        return
    var floor_m := mat("#0b0b0e", 1.0, 0.0, 1.0, 0.0, true)   # unlit: stays near-black, like empty space
    var plane := PlaneMesh.new()
    plane.size = Vector2(W, H)
    arena.add_child(mesh_node(plane, floor_m))
    var edge := mat("#ffffff", 0.5, 0.0, 0.35, 0.0, true)
    for e in [[Vector3(W, 0.02, 0.04), Vector3(0, 0.01, -H / 2.0)], [Vector3(W, 0.02, 0.04), Vector3(0, 0.01, H / 2.0)],
              [Vector3(0.04, 0.02, H), Vector3(-W / 2.0, 0.01, 0)], [Vector3(0.04, 0.02, H), Vector3(W / 2.0, 0.01, 0)]]:
        var n := mesh_node(box(e[0]), edge)
        n.position = e[1]
        arena.add_child(n)


# ------------------------------------------------------------------ the bedroom, at true scale
# Built in metres inside a node scaled to game units (1 unit = 1 cell = 2 mm), so the fly keeps its real size.
# x across the room, z from the window wall (-) to the door wall (+), origin in the middle of the floor.
# room.py holds the footprints its feet can't cross: keep the furniture here on those same spots.
const RW := 4.0
const RD := 3.6
const RH := 2.7


func arm(from: Vector3, to: Vector3) -> Vector3:
    # the camera sits at `to` looking at `from`; pull it in front of the first wall or furniture in between
    var dir := to - from
    var dist := dir.length()
    if dist < 0.001:
        return to
    dir /= dist
    var t := dist
    for b in room_boxes:
        if b.has_point(from):
            continue
        var hit = b.intersects_ray(from, dir)
        if hit != null:
            t = minf(t, from.distance_to(hit))
    return from + dir * maxf(t - 0.02 * room_s, minf(dist, 2.0))


func room_clamp(p: Vector3) -> Vector3:
    var m := 0.03 * room_s
    return Vector3(clampf(p.x, -RW / 2 * room_s + m, RW / 2 * room_s - m), clampf(p.y, 0.3, RH * room_s - m),
                   clampf(p.z, -RD / 2 * room_s + m, RD / 2 * room_s - m))


func put(mesh: Mesh, pos: Vector3, m: Material, parent: Node3D = null, shadow := true) -> MeshInstance3D:
    var n := mesh_node(mesh, m)
    n.position = pos
    if not shadow:
        n.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
    (parent if parent != null else room).add_child(n)
    return n


func round_cyl(r_top: float, r_bot: float, h: float) -> CylinderMesh:
    var c := cyl(r_top, r_bot, h)
    c.radial_segments = 32
    return c


func rod(a: Vector3, b: Vector3, r: float, m: Material, parent: Node3D = null) -> MeshInstance3D:
    var n := put(cyl(r, r, a.distance_to(b)), (a + b) / 2.0, m, parent)
    n.quaternion = Quaternion(Vector3.UP, (b - a).normalized())
    return n


func tex_mat(img: Image, rough: float, uv := Vector3.ONE) -> StandardMaterial3D:
    img.generate_mipmaps()
    var m := StandardMaterial3D.new()
    m.albedo_texture = ImageTexture.create_from_image(img)
    m.roughness = rough
    m.uv1_scale = uv
    m.texture_filter = BaseMaterial3D.TEXTURE_FILTER_LINEAR_WITH_MIPMAPS_ANISOTROPIC
    return m


func wood_img(base: Color, seed_: int) -> Image:
    var rng := RandomNumberGenerator.new()
    rng.seed = seed_
    var img := Image.create_empty(256, 256, false, Image.FORMAT_RGB8)
    img.fill(base)
    for i in 90:
        img.fill_rect(Rect2i(0, rng.randi_range(0, 255), 256, rng.randi_range(1, 2)), base.darkened(rng.randf_range(0.05, 0.22)))
    return img


func floor_img() -> Image:
    # oak planks: 14 across 2 m (about 14 cm wide), random lengths, tiles seamlessly
    var rng := RandomNumberGenerator.new()
    rng.seed = 7
    var img := Image.create_empty(1024, 1024, false, Image.FORMAT_RGB8)
    for c in 14:
        var x := c * 1024 / 14
        var wd := (c + 1) * 1024 / 14 - x
        var y := -rng.randi_range(0, 1023)
        while y < 1024:
            var length := rng.randi_range(360, 820)
            var col := Color.from_hsv(rng.randf_range(0.075, 0.1), rng.randf_range(0.32, 0.44), rng.randf_range(0.58, 0.72))
            var grain := []
            for g in 14:
                grain.append([rng.randi_range(0, wd - 1), rng.randf_range(0.04, 0.16)])
            for off in [0, 1024, -1024]:                      # wrap top and bottom so the tile repeats
                var y0: int = y + off
                img.fill_rect(Rect2i(x, y0, wd, length), col)
                for g in grain:
                    img.fill_rect(Rect2i(x + g[0], y0, 1, length), col.darkened(g[1]))
                img.fill_rect(Rect2i(x, y0, 2, length), col.darkened(0.45))
                img.fill_rect(Rect2i(x, y0, wd, 2), col.darkened(0.45))
            y += length
    return img


func grain_img() -> Image:
    # wood grain streaks along the planks, near white: multiplied over the plank colours up close
    var rng := RandomNumberGenerator.new()
    rng.seed = 11
    var img := Image.create_empty(256, 256, false, Image.FORMAT_RGB8)
    img.fill(Color.WHITE)
    for i in 160:
        var x := rng.randi_range(0, 255)
        var y := rng.randi_range(0, 255)
        var length := rng.randi_range(40, 256)
        var wd := rng.randi_range(1, 2)
        var c := Color.WHITE.darkened(rng.randf_range(0.04, 0.2))
        for off in [0, -256]:                                # wrap so the tile repeats
            img.fill_rect(Rect2i(x, y + off, wd, length), c)
    img.generate_mipmaps()
    return img


func curtain_mesh() -> ArrayMesh:
    # a linen panel gathered into folds
    var pm := PlaneMesh.new()
    pm.size = Vector2(0.42, 1.43)
    pm.orientation = PlaneMesh.FACE_Z
    pm.subdivide_width = 40
    var arr := pm.get_mesh_arrays()
    var v: PackedVector3Array = arr[Mesh.ARRAY_VERTEX]
    var nrm: PackedVector3Array = arr[Mesh.ARRAY_NORMAL]
    var k := TAU / 0.09
    for i in v.size():
        var p := v[i]
        p.z = sin(p.x * k) * 0.022
        v[i] = p
        nrm[i] = Vector3(-cos(p.x * k) * 0.022 * k, 0.0, 1.0).normalized()
    arr[Mesh.ARRAY_VERTEX] = v
    arr[Mesh.ARRAY_NORMAL] = nrm
    arr[Mesh.ARRAY_TANGENT] = null
    var m := ArrayMesh.new()
    m.add_surface_from_arrays(Mesh.PRIMITIVE_TRIANGLES, arr)
    return m


func lamp_mat(color: String, glow: float) -> StandardMaterial3D:
    var m := mat(color, 0.6, 0.0, 1.0, glow)
    m.cull_mode = BaseMaterial3D.CULL_DISABLED
    lamps.append([m, glow])
    return m


func lamp(l: Light3D, pos: Vector3, energy: float, color: String) -> void:
    l.position = pos * room_s
    l.light_color = Color(color)
    l.light_energy = energy
    lamps.append([l, energy])
    add_child(l)


func build_room(s: float) -> void:
    room_s = s
    grid_node.visible = false
    world_env.fog_enabled = false
    eye_env.fog_enabled = false                         # its eyes see the room as it is (the haze was for the empty arena)
    eye_env.ambient_light_energy = 0.6
    for c in eye_cams + [pov_cam]:                      # near planes a little out: the room is 3000 units deep and the
        c.near = 0.1                                    # depth buffer spreads its precision from near to far
        c.far = 6000.0
    cam.near = 0.5
    cam.far = 6000.0
    cam_dist = 36.0
    sun.rotation_degrees = Vector3(-32, 160, 0)         # low, in through the window
    sun.directional_shadow_max_distance = 3000.0
    rim.light_energy = 0.12
    room = Node3D.new()
    room.scale = Vector3.ONE * s
    add_child(room)
    var hx := RW / 2
    var hz := RD / 2
    var t := 0.1
    var wall := mat("#ebe7e0", 0.92)
    var trim := mat("#f4f3ef", 0.45)
    var oak := tex_mat(wood_img(Color("#c9a57c"), 11), 0.55)
    var walnut := tex_mat(wood_img(Color("#5a3d2b"), 21), 0.5)
    var white_lam := mat("#eeece7", 0.35)
    var metal := mat("#2b2c2f", 0.35, 0.85)
    var brushed := mat("#b8babd", 0.32, 0.8)
    var linen := mat("#f2efe9", 0.95)
    var duvet := mat("#8e9b8a", 0.95)
    # floor, ceiling, walls (the window wall has a 1.2 x 1.3 m opening, sill at 90 cm)
    var floor_m := tex_mat(floor_img(), 0.5, Vector3.ONE / (2.0 * s))    # one tile = 2 m, mapped by world position
    floor_m.uv1_triplanar = true
    floor_m.uv1_world_triplanar = true
    floor_m.detail_enabled = true                          # fine grain, so the floor isn't a flat smear at fly height
    floor_m.detail_albedo = ImageTexture.create_from_image(grain_img())
    floor_m.detail_blend_mode = BaseMaterial3D.BLEND_MODE_MUL
    floor_m.detail_uv_layer = BaseMaterial3D.DETAIL_UV_2
    floor_m.uv2_triplanar = true
    floor_m.uv2_world_triplanar = true
    floor_m.uv2_scale = Vector3.ONE / (0.08 * s)           # one grain tile = 8 cm
    for piece in [[Vector2(RW, 1.85), Vector3(0, 0, -0.875)], [Vector2(RW, 0.55), Vector3(0, 0, 1.525)],   # around the rug
                  [Vector2(1.25, 1.2), Vector3(-1.375, 0, 0.65)], [Vector2(1.05, 1.2), Vector3(1.475, 0, 0.65)]]:
        var fl := PlaneMesh.new()
        fl.size = piece[0]
        put(fl, piece[1], floor_m, null, false)
    put(box(Vector3(RW + 2 * t, t, RD + 2 * t)), Vector3(0, RH + t / 2, 0), mat("#f6f4f0", 0.95))
    put(box(Vector3(t, RH, RD + 2 * t)), Vector3(-hx - t / 2, RH / 2, 0), wall)
    put(box(Vector3(t, RH, RD + 2 * t)), Vector3(hx + t / 2, RH / 2, 0), wall)
    put(box(Vector3(RW + 2 * t, RH, t)), Vector3(0, RH / 2, hz + t / 2), wall)
    var wx0 := 0.3
    var wx1 := 1.5
    var wy0 := 0.9
    var wy1 := 2.2
    var wcx := (wx0 + wx1) / 2
    var ww := wx1 - wx0
    var wh := wy1 - wy0
    var bz := -hz - t / 2
    put(box(Vector3(wx0 + hx, RH, t)), Vector3((-hx + wx0) / 2, RH / 2, bz), wall)
    put(box(Vector3(hx - wx1, RH, t)), Vector3((wx1 + hx) / 2, RH / 2, bz), wall)
    put(box(Vector3(ww, wy0, t)), Vector3(wcx, wy0 / 2, bz), wall)
    put(box(Vector3(ww, RH - wy1, t)), Vector3(wcx, (RH + wy1) / 2, bz), wall)
    for e in [[Vector3(RW, 0.08, 0.012), Vector3(0, 0.04, -hz + 0.006)], [Vector3(RW, 0.08, 0.012), Vector3(0, 0.04, hz - 0.006)],
              [Vector3(0.012, 0.08, RD), Vector3(-hx + 0.006, 0.04, 0)], [Vector3(0.012, 0.08, RD), Vector3(hx - 0.006, 0.04, 0)]]:
        put(box(e[0]), e[1], trim)                                          # skirting boards
    # door and light switch
    var dx := -0.6
    put(box(Vector3(0.9, 2.05, 0.04)), Vector3(dx, 1.025, hz - 0.02), mat("#f1efea", 0.4))
    put(box(Vector3(0.07, 2.1, 0.02)), Vector3(dx - 0.485, 1.05, hz - 0.01), trim)
    put(box(Vector3(0.07, 2.1, 0.02)), Vector3(dx + 0.485, 1.05, hz - 0.01), trim)
    put(box(Vector3(1.04, 0.07, 0.02)), Vector3(dx, 2.115, hz - 0.01), trim)
    put(box(Vector3(0.13, 0.018, 0.018)), Vector3(dx + 0.32, 1.0, hz - 0.07), brushed)
    put(box(Vector3(0.08, 0.08, 0.01)), Vector3(dx + 0.62, 1.15, hz - 0.005), trim)
    # window: frame, mullion, glass, sill, curtains on a rod
    var frame := mat("#f5f5f3", 0.4)
    put(box(Vector3(ww, 0.05, 0.08)), Vector3(wcx, wy1 - 0.025, bz), frame)
    put(box(Vector3(ww, 0.05, 0.08)), Vector3(wcx, wy0 + 0.025, bz), frame)
    put(box(Vector3(0.05, wh, 0.08)), Vector3(wx0 + 0.025, (wy0 + wy1) / 2, bz), frame)
    put(box(Vector3(0.05, wh, 0.08)), Vector3(wx1 - 0.025, (wy0 + wy1) / 2, bz), frame)
    put(box(Vector3(0.045, wh, 0.07)), Vector3(wcx, (wy0 + wy1) / 2, bz), frame)
    put(box(Vector3(ww, wh, 0.004)), Vector3(wcx, (wy0 + wy1) / 2, bz), mat("#ffffff", 0.05, 0.0, 0.08), null, false)
    put(box(Vector3(ww + 0.16, 0.03, 0.17)), Vector3(wcx, wy0 - 0.015, -hz + 0.035), mat("#f4f3f0", 0.3))
    rod(Vector3(wx0 - 0.35, 2.4, -hz + 0.08), Vector3(wx1 + 0.35, 2.4, -hz + 0.08), 0.012, metal)
    var cm := mat("#d9d3c7", 0.95)
    cm.cull_mode = BaseMaterial3D.CULL_DISABLED
    for cx in [wx0 - 0.075, wx1 + 0.075]:
        put(curtain_mesh(), Vector3(cx, 2.38 - 1.43 / 2, -hz + 0.075), cm)
    # double bed, 140 x 200: walnut frame on legs (the fly can walk underneath), headboard, duvet, pillows
    var bx := -1.2
    var bzc := -hz + 0.06 + 1.02
    put(box(Vector3(1.5, 1.0, 0.06)), Vector3(bx, 0.6, -hz + 0.03), mat("#6d6a66", 0.95))
    put(box(Vector3(1.5, 0.25, 2.04)), Vector3(bx, 0.225, bzc), walnut)
    for sx in [-0.7, 0.7]:
        for sz in [-0.97, 0.97]:
            put(round_cyl(0.03, 0.025, 0.1), Vector3(bx + sx, 0.05, bzc + sz), walnut)
    put(box(Vector3(1.4, 0.22, 2.0)), Vector3(bx, 0.46, bzc - 0.01), linen)
    var dz0 := -1.2
    var dz1 := bzc + 1.04
    var dzc := (dz0 + dz1) / 2
    put(box(Vector3(1.46, 0.035, dz1 - dz0)), Vector3(bx, 0.5875, dzc), duvet)
    put(box(Vector3(0.02, 0.27, dz1 - dz0)), Vector3(bx - 0.735, 0.47, dzc), duvet)
    put(box(Vector3(0.02, 0.27, dz1 - dz0)), Vector3(bx + 0.735, 0.47, dzc), duvet)
    put(box(Vector3(1.48, 0.27, 0.02)), Vector3(bx, 0.47, dz1), duvet)
    put(box(Vector3(1.47, 0.05, 0.28)), Vector3(bx, 0.615, dz0 + 0.14), linen)
    for sx in [-0.34, 0.34]:
        var p := put(sphere(1.0, 32), Vector3(bx + sx, 0.66, -1.52), linen)
        p.scale = Vector3(0.31, 0.08, 0.2)
        p.rotation.x = -0.35
    # a print above the bed
    var art := Image.create_empty(150, 100, false, Image.FORMAT_RGB8)
    art.fill(Color("#e8e3d9"))
    for yy in 100:
        for xx in 150:
            if Vector2(xx - 97, yy - 42).length() < 28:
                art.set_pixel(xx, yy, Color("#c9a27e"))
    art.fill_rect(Rect2i(22, 48, 58, 38), Color("#5d6c70"))
    for xx in 150:
        art.fill_rect(Rect2i(xx, int(50 + sin(xx * 0.045) * 26), 1, 2), Color("#2d3134"))
    put(box(Vector3(0.94, 0.64, 0.025)), Vector3(bx, 1.6, -hz + 0.0125), metal)
    put(box(Vector3(0.88, 0.58, 0.002)), Vector3(bx, 1.6, -hz + 0.026), tex_mat(art, 0.9), null, false)
    # bedside table and lamp
    var nx := -0.18
    var nz := -hz + 0.21
    put(box(Vector3(0.44, 0.48, 0.4)), Vector3(nx, 0.26, nz), oak)
    put(box(Vector3(0.42, 0.02, 0.38)), Vector3(nx, 0.01, nz), metal)
    put(box(Vector3(0.42, 0.004, 0.003)), Vector3(nx, 0.31, nz + 0.2), mat("#3a2c20"))
    var base := put(sphere(0.07, 24), Vector3(nx, 0.58, nz - 0.03), mat("#cfc7bb", 0.3))
    base.scale.y = 1.25
    put(cyl(0.007, 0.007, 0.2), Vector3(nx, 0.74, nz - 0.03), brushed)
    var shade := round_cyl(0.1, 0.14, 0.18)
    shade.cap_top = false
    shade.cap_bottom = false
    put(shade, Vector3(nx, 0.88, nz - 0.03), lamp_mat("#efe6d6", 0.35), null, false)
    lamp(OmniLight3D.new(), Vector3(nx, 0.84, nz - 0.03), 3.5, "#ffd6a8")
    var book := put(box(Vector3(0.15, 0.025, 0.22)), Vector3(nx + 0.1, 0.5125, nz + 0.06), mat("#7a3e34"))
    book.rotation.y = 0.3
    # study desk, 120 x 60, 75 cm high, under the window
    var ddx := 0.9
    var ddz := -hz + 0.32
    put(box(Vector3(1.2, 0.03, 0.6)), Vector3(ddx, 0.735, ddz), oak)
    for sx in [-0.57, 0.57]:
        for sz in [-0.27, 0.27]:
            put(box(Vector3(0.04, 0.72, 0.04)), Vector3(ddx + sx, 0.36, ddz + sz), metal)
    put(box(Vector3(1.1, 0.06, 0.02)), Vector3(ddx, 0.68, ddz - 0.27), metal)
    # laptop, open
    var lap := Node3D.new()
    lap.position = Vector3(0.97, 0.75, -1.42)
    lap.rotation.y = -0.12
    room.add_child(lap)
    put(box(Vector3(0.32, 0.016, 0.22)), Vector3(0, 0.008, 0), brushed, lap)
    put(box(Vector3(0.28, 0.002, 0.1)), Vector3(0, 0.017, -0.025), mat("#1b1c1e"), lap)
    var hinge := Node3D.new()
    hinge.position = Vector3(0, 0.016, -0.11)
    hinge.rotation.x = -0.32
    lap.add_child(hinge)
    put(box(Vector3(0.32, 0.21, 0.008)), Vector3(0, 0.105, -0.004), brushed, hinge)
    var code := Image.create_empty(128, 84, false, Image.FORMAT_RGB8)
    code.fill(Color("#1d1f24"))
    code.fill_rect(Rect2i(0, 0, 22, 84), Color("#2a2d33"))
    var rng := RandomNumberGenerator.new()
    rng.seed = 99
    var cols := ["#c8ccd4", "#8fb3d9", "#c9a27e", "#9cc39a", "#7d828c"]
    for yy in range(4, 80, 4):
        var xx := 28 + (rng.randi_range(0, 3) * 6 if rng.randf() < 0.6 else 0)
        for w in rng.randi_range(1, 5):
            var ln := rng.randi_range(5, 18)
            code.fill_rect(Rect2i(xx, yy, ln, 2), Color(cols[rng.randi_range(0, 4)]))
            xx += ln + 2
    var scr := mat("#000000", 0.2)
    scr.emission_enabled = true
    scr.emission = Color.WHITE
    scr.emission_texture = ImageTexture.create_from_image(code)
    put(box(Vector3(0.3, 0.19, 0.001)), Vector3(0, 0.107, 0.0015), scr, hinge, false)
    # architect desk lamp, with a real spotlight
    var la := Vector3(0.42, 0.77, -1.64)
    var lb := Vector3(0.44, 1.14, -1.69)
    var lc := Vector3(0.66, 1.2, -1.5)
    var lt := Vector3(0.78, 0.75, -1.33)
    put(round_cyl(0.075, 0.08, 0.02), Vector3(la.x, 0.76, la.z), metal)
    rod(la, lb, 0.008, metal)
    rod(lb, lc, 0.008, metal)
    put(sphere(0.014, 12), lb, metal)
    var ldir := (lt - lc).normalized()
    var head_m := round_cyl(0.025, 0.07, 0.12)
    head_m.cap_bottom = false
    var hm := mat("#2b2c2f", 0.4, 0.6)
    hm.cull_mode = BaseMaterial3D.CULL_DISABLED
    var head := put(head_m, lc + ldir * 0.03, hm, null, false)
    head.quaternion = Quaternion(Vector3.DOWN, ldir)
    put(sphere(0.022, 16), lc + ldir * 0.04, lamp_mat("#fff1dc", 6.0), null, false)
    var spot := SpotLight3D.new()
    spot.spot_range = 1.3 * s
    spot.spot_angle = 42.0
    spot.spot_attenuation = 0.5
    spot.shadow_enabled = true
    lamp(spot, lc + ldir * 0.07, 12.0, "#fff1dc")
    spot.look_at_from_position(spot.position, lt * s, Vector3.UP)
    # on the desk: notebook, pen, mug, a stack of books
    var nb := put(box(Vector3(0.15, 0.008, 0.21)), Vector3(0.62, 0.754, -1.33), mat("#2f3a44"))
    nb.rotation.y = 0.2
    rod(Vector3(0.68, 0.761, -1.3), Vector3(0.7, 0.761, -1.16), 0.004, mat("#111111"))
    var mug := mat("#eae6df", 0.25)
    put(round_cyl(0.04, 0.036, 0.095), Vector3(1.36, 0.7975, -1.32), mug)
    var handle := TorusMesh.new()
    handle.inner_radius = 0.019
    handle.outer_radius = 0.033
    var hd := put(handle, Vector3(1.405, 0.8, -1.32), mug)
    hd.rotation.x = PI / 2
    var stack_y := 0.75
    var bi := 0
    for b in [["#5d6c70", 0.035], ["#c9a27e", 0.028], ["#e3ddd2", 0.04]]:
        var bk := put(box(Vector3(0.22 - bi * 0.01, b[1], 0.16)), Vector3(1.34, stack_y + b[1] / 2, -1.63), mat(b[0], 0.7))
        bk.rotation.y = 0.08 * (bi - 1)
        stack_y += b[1]
        bi += 1
    # office chair (castors are in room.py)
    var chair := Node3D.new()
    chair.position = Vector3(0.95, 0, -0.9)
    chair.rotation.y = 0.22
    room.add_child(chair)
    var fab := mat("#2f3134", 0.9)
    for a in 5:
        var arm := Node3D.new()
        arm.rotation.y = a * TAU / 5
        chair.add_child(arm)
        put(box(Vector3(0.3, 0.03, 0.04)), Vector3(0.15, 0.07, 0), metal, arm)
        put(sphere(0.025, 12), Vector3(0.29, 0.025, 0), mat("#151515", 0.5), arm)
    put(cyl(0.025, 0.025, 0.34), Vector3(0, 0.24, 0), brushed, chair)
    put(box(Vector3(0.48, 0.08, 0.46)), Vector3(0, 0.45, 0), fab, chair)
    rod(Vector3(0, 0.42, 0.18), Vector3(0, 0.62, 0.25), 0.015, metal, chair)
    var back := put(box(Vector3(0.46, 0.52, 0.06)), Vector3(0, 0.84, 0.26), fab, chair)
    back.rotation.x = 0.1
    for sx in [-0.26, 0.26]:
        put(box(Vector3(0.03, 0.2, 0.04)), Vector3(sx, 0.56, 0.04), metal, chair)
        put(box(Vector3(0.06, 0.025, 0.24)), Vector3(sx, 0.67, 0.02), mat("#1d1e20", 0.6), chair)
    # wardrobe and bookshelf against the right wall, facing into the room
    var ward := Node3D.new()
    ward.position = Vector3(hx - 0.3, 0, 0.95)
    ward.rotation.y = -PI / 2
    room.add_child(ward)
    put(box(Vector3(1.2, 2.1, 0.58)), Vector3(0, 1.05, -0.01), white_lam, ward)
    for sd in [-1.0, 1.0]:
        put(box(Vector3(0.595, 2.08, 0.02)), Vector3(sd * 0.3, 1.05, 0.29), white_lam, ward)
        put(box(Vector3(0.015, 0.3, 0.02)), Vector3(sd * 0.045, 1.1, 0.315), brushed, ward)
    var shelf := Node3D.new()
    shelf.position = Vector3(hx - 0.15, 0, -0.33)
    shelf.rotation.y = -PI / 2
    room.add_child(shelf)
    for sd in [-1.0, 1.0]:
        put(box(Vector3(0.02, 1.8, 0.3)), Vector3(sd * 0.39, 0.9, 0), oak, shelf)
    put(box(Vector3(0.8, 1.8, 0.01)), Vector3(0, 0.9, -0.145), oak, shelf)
    var levels := [0.02, 0.46, 0.9, 1.34, 1.78]
    for y in levels:
        put(box(Vector3(0.76, 0.02, 0.3)), Vector3(0, y, 0), oak, shelf)
    var book_cols := ["#5d6c70", "#8a5a44", "#c9a27e", "#2f3a44", "#9a9178", "#6b4e3d", "#d8d1c2", "#3e4a3c", "#7a3e34"]
    rng.seed = 1234
    for li in 4:
        var x := -0.37
        var stop := 0.08 if li == 2 else 0.37               # room for a plant on one shelf
        while x < stop - 0.03:
            if rng.randf() < 0.08:
                x += rng.randf_range(0.04, 0.1)
                continue
            var th := rng.randf_range(0.02, 0.045)
            var bh := rng.randf_range(0.17, 0.3)
            if x + th > stop:
                break
            put(box(Vector3(th, bh, rng.randf_range(0.17, 0.24))), Vector3(x + th / 2, levels[li] + 0.01 + bh / 2, 0.03),
                mat(book_cols[rng.randi_range(0, book_cols.size() - 1)], 0.7), shelf)
            x += th + 0.002
    put(round_cyl(0.05, 0.04, 0.09), Vector3(0.24, 0.955, 0.02), mat("#e9e6e0", 0.6), shelf)
    for i in 6:
        put(sphere(rng.randf_range(0.04, 0.06), 12), Vector3(0.24 + rng.randf_range(-0.04, 0.04), rng.randf_range(1.03, 1.08), 0.02 + rng.randf_range(-0.03, 0.03)), mat("#4f6b45", 0.8), shelf)
    # rug: flat on the floor so the fly walks over it
    var rug := Image.create_empty(256, 180, false, Image.FORMAT_RGB8)
    rug.fill(Color("#a89c8a"))                         # mid-tone: a pale rug turns to a white sheet in the sun
    for r in [[9, 3], [17, 1]]:
        var c := Color("#6c6252")
        rug.fill_rect(Rect2i(r[0], r[0], 256 - 2 * r[0], r[1]), c)
        rug.fill_rect(Rect2i(r[0], 180 - r[0] - r[1], 256 - 2 * r[0], r[1]), c)
        rug.fill_rect(Rect2i(r[0], r[0], r[1], 180 - 2 * r[0]), c)
        rug.fill_rect(Rect2i(256 - r[0] - r[1], r[0], r[1], 180 - 2 * r[0]), c)
    for xx in range(30, 226, 12):
        rug.fill_rect(Rect2i(xx, 25, 1, 130), Color("#94887a"))
    var rp := PlaneMesh.new()
    rp.size = Vector2(1.7, 1.2)
    put(rp, Vector3(0.1, 0.0, 0.65), tex_mat(rug, 1.0), null, false)
    # a plant in the corner by the door
    put(round_cyl(0.14, 0.11, 0.32), Vector3(-1.72, 0.16, 1.5), mat("#ded9d0", 0.7))
    rng.seed = 55
    for i in 14:
        var a := rng.randf() * TAU
        var rr := rng.randf() * 0.16
        put(sphere(rng.randf_range(0.08, 0.16), 14), Vector3(-1.72 + cos(a) * rr, rng.randf_range(0.45, 1.0), 1.5 + sin(a) * rr),
            mat("#5d7a4f" if i % 3 == 0 else "#4d6a43", 0.75))
    # ceiling light
    put(round_cyl(0.22, 0.22, 0.05), Vector3(0, RH - 0.025, 0), lamp_mat("#fff3e2", 3.0), null, false)
    var ceil_l := OmniLight3D.new()
    ceil_l.omni_range = 6.0 * s
    ceil_l.omni_attenuation = 0.5
    ceil_l.shadow_enabled = true
    lamp(ceil_l, Vector3(0, RH - 0.12, 0), 11.0, "#fff1de")
    for n in room.find_children("*", "MeshInstance3D", true, false):
        var b: AABB = n.global_transform * n.get_aabb()
        if b.size.y > 1.0:                                  # not the flat floor and rug
            room_boxes.append(b)
    for l in lamps:
        if l[0] is OmniLight3D and l[0] != ceil_l:
            l[0].omni_range = 2.5 * s
            l[0].omni_attenuation = 0.5


# ------------------------------------------------------------------ the fly
# ------------------------------------------------------------------ the fly's body: jointed legs that plant and step, real wings
# A rig is a Dictionary: root (Node3D), legs, wings, prob, blob, vel, still, ... Built in the fly's own frame:
# +x forward (head), +y up, +z its right. Feet are planted in world space and step in an alternating tripod
# (front and hind legs of one side with the middle leg of the other), the gait real flies use.
const LEG_HIP := [Vector3(0.13, 0.26, 0.06), Vector3(0.03, 0.25, 0.07), Vector3(-0.07, 0.25, 0.06)]   # front, middle, hind
const LEG_REST := [Vector3(0.36, 0.0, 0.23), Vector3(0.04, 0.0, 0.36), Vector3(-0.3, 0.0, 0.29)]    # where each foot stands
const FEMUR := [0.16, 0.17, 0.19]
const TIBIA := [0.15, 0.16, 0.19]
const TARSUS := 0.17
const SWING_T := 0.075        # seconds a foot spends in the air per step
const WING_OUTLINE := [Vector2(0, 0), Vector2(-0.05, 0.05), Vector2(-0.15, 0.09), Vector2(-0.3, 0.11), Vector2(-0.45, 0.11),
    Vector2(-0.56, 0.09), Vector2(-0.62, 0.045), Vector2(-0.635, 0.0), Vector2(-0.62, -0.05), Vector2(-0.55, -0.1),
    Vector2(-0.42, -0.14), Vector2(-0.28, -0.15), Vector2(-0.16, -0.12), Vector2(-0.07, -0.06), Vector2(-0.02, -0.018)]
const WING_VEINS := [[Vector2(0, 0), Vector2(-0.56, 0.09)], [Vector2(0, 0), Vector2(-0.635, 0.0)],
    [Vector2(-0.02, -0.01), Vector2(-0.6, -0.06)], [Vector2(-0.04, -0.02), Vector2(-0.5, -0.115)],
    [Vector2(-0.3, 0.012), Vector2(-0.3, -0.035)], [Vector2(-0.42, -0.045), Vector2(-0.4, -0.095)]]


func place_seg(n: Node3D, a: Vector3, b: Vector3) -> void:
    # stretch a unit-height cylinder from a to b (both in its parent's frame)
    var v := b - a
    var l := v.length()
    if l < 0.0001:
        return
    var y := v / l
    var x := y.cross(Vector3.UP if absf(y.y) < 0.95 else Vector3.RIGHT).normalized()
    n.transform = Transform3D(Basis(x, y * l, x.cross(y)), (a + b) * 0.5)


func build_rig(is_male: bool) -> Dictionary:
    var root := Node3D.new()
    add_child(root)
    var r := {"root": root, "legs": [], "wings": [], "vel": Vector3.ZERO, "still": 0.0, "last_group": 1,
              "grooming": false, "prob_out": 0.0, "fresh": true, "alt": 0.0, "catch": false}
    var shell := mat("#17171b", 0.35, 0.25)                 # a black fly: glossy charcoal shell
    var shell2 := mat("#26262c", 0.4, 0.2)
    var band := mat("#0c0c0f", 0.35, 0.25)
    var dark := mat("#050506", 0.3, 0.3)
    var leg_m := mat("#1c1c21", 0.45, 0.15)
    var bristle := mat("#000000", 0.6)
    var thorax := mesh_node(sphere(0.19), shell)
    thorax.scale = Vector3(1.25, 0.95, 1.0)
    thorax.position = Vector3(0.02, 0.33, 0)
    root.add_child(thorax)
    var scut := mesh_node(sphere(0.07), shell2)                # scutellum, the bump behind the thorax
    scut.scale = Vector3(1.2, 0.6, 1.3)
    scut.position = Vector3(-0.16, 0.45, 0)
    root.add_child(scut)
    for k in range(8):                                       # the big bristles on its back
        var bz := (0.05 + 0.03 * (k % 2)) * (1 if k < 4 else -1)
        var bx := -0.12 + 0.08 * float(k % 4)
        var b := mesh_node(cyl(0.001, 0.0025, 1.0), bristle)
        root.add_child(b)
        place_seg(b, Vector3(bx, 0.49, bz), Vector3(bx - 0.07, 0.52, bz * 1.3))
    var head := mesh_node(sphere(0.12), shell)
    head.scale = Vector3(0.8, 0.9, 1.15)
    head.position = Vector3(0.28, 0.35, 0)
    root.add_child(head)
    var eye_m := mat("#8a1616", 0.9, 0.0)                   # red compound eyes, velvety
    for side in [-1, 1]:
        var eye := mesh_node(sphere(0.08), eye_m)
        eye.scale = Vector3(0.85, 1.1, 0.6)
        eye.position = Vector3(0.29, 0.37, 0.07 * side)
        root.add_child(eye)
        var ant := mesh_node(cyl(0.008, 0.012, 1.0), shell2)
        root.add_child(ant)
        place_seg(ant, Vector3(0.37, 0.4, 0.03 * side), Vector3(0.41, 0.45, 0.05 * side))
        var arista := mesh_node(cyl(0.002, 0.003, 1.0), bristle)   # the feathery arista
        root.add_child(arista)
        place_seg(arista, Vector3(0.41, 0.45, 0.05 * side), Vector3(0.48, 0.52, 0.1 * side))
    # abdomen: shell segments with dark bands; a male's tail end is solid black
    var segs := [[-0.17, 0.155], [-0.29, 0.15], [-0.4, 0.13], [-0.5, 0.105], [-0.58, 0.075]]
    if is_male:
        segs = [[-0.17, 0.15], [-0.28, 0.14], [-0.38, 0.12], [-0.46, 0.095]]
    for k in range(segs.size()):
        var m: StandardMaterial3D = shell if k % 2 == 0 else band
        if is_male and k >= segs.size() - 2:
            m = dark
        var s := mesh_node(sphere(segs[k][1]), m)
        s.scale = Vector3(0.9, 0.85, 1.0)
        s.position = Vector3(segs[k][0], 0.32 + segs[k][0] * 0.06, 0)
        root.add_child(s)
    # wings: a real Drosophila wing outline with its veins, hinged on the thorax
    var st_ := SurfaceTool.new()
    st_.begin(Mesh.PRIMITIVE_TRIANGLES)
    var c := Vector3(-0.32, 0, -0.01)
    for k in range(WING_OUTLINE.size()):
        var p0: Vector2 = WING_OUTLINE[k]
        var p1: Vector2 = WING_OUTLINE[(k + 1) % WING_OUTLINE.size()]
        for v in [c, Vector3(p0.x, 0, p0.y), Vector3(p1.x, 0, p1.y)]:
            st_.set_normal(Vector3.UP)
            st_.add_vertex(v)
    var wing_mesh := st_.commit()
    var wing_m := mat("#dfe8ef", 0.1, 0.0, 0.2)
    var vein_m := mat("#6b5a48", 0.5, 0.0, 0.55)
    for side in [-1, 1]:
        var pivot := Node3D.new()
        pivot.position = Vector3(0.0, 0.47, 0.05 * side)
        var blade := Node3D.new()
        blade.scale = Vector3(1, 1, side)                   # the left wing is the right one mirrored
        pivot.add_child(blade)
        blade.add_child(mesh_node(wing_mesh, wing_m))
        for vn in WING_VEINS:
            var vseg := mesh_node(cyl(0.0035, 0.0035, 1.0), vein_m)
            blade.add_child(vseg)
            place_seg(vseg, Vector3(vn[0].x, 0.002, vn[0].y), Vector3(vn[1].x, 0.002, vn[1].y))
        root.add_child(pivot)
        r.wings.append({"pivot": pivot, "side": float(side)})
    # legs: coxa, femur, tibia, tarsus, with ball joints at knee and ankle
    for i in range(3):
        for side in [-1, 1]:
            var L := {"i": i, "side": float(side), "group": (i + (1 if side > 0 else 0)) % 2,
                      "hip": Vector3(LEG_HIP[i].x, LEG_HIP[i].y, LEG_HIP[i].z * side),
                      "rest": Vector3(LEG_REST[i].x, 0.0, LEG_REST[i].z * side),
                      "plant": Vector3.ZERO, "from": Vector3.ZERO, "want": Vector3.ZERO, "t": -1.0, "err": 0.0,
                      "foot": Vector3.ZERO, "parts": []}
            for spec in [[0.026, 0.032], [0.022, 0.028], [0.013, 0.017], [0.007, 0.01]]:
                var n := mesh_node(cyl(spec[0], spec[1], 1.0), leg_m)
                root.add_child(n)
                L.parts.append(n)
            for jr in [0.025, 0.015]:
                var ball := mesh_node(sphere(jr, 10), leg_m)
                root.add_child(ball)
                L.parts.append(ball)
            r.legs.append(L)
    var prob := mesh_node(cyl(0.014, 0.02, 1.0), shell2)      # proboscis, folded away until it feeds
    root.add_child(prob)
    r.prob = prob
    var soft := GradientTexture2D.new()                      # a soft contact shadow: dark under the body, fading out
    soft.fill = GradientTexture2D.FILL_RADIAL
    soft.fill_from = Vector2(0.5, 0.5)
    soft.fill_to = Vector2(0.5, 0.0)
    soft.gradient = Gradient.new()
    soft.gradient.colors = PackedColorArray([Color(0, 0, 0, 0.5), Color(0, 0, 0, 0)])
    var blob_m := mat("#ffffff", 1.0, 0.0, 0.99, 0.0, true)
    blob_m.albedo_texture = soft
    var blob_p := PlaneMesh.new()
    blob_p.size = Vector2(0.95, 0.6)
    var blob := mesh_node(blob_p, blob_m)
    blob.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
    blob.position.y = 0.015
    root.add_child(blob)
    r.blob = blob
    return r


func pose_leg(L: Dictionary, foot: Vector3) -> void:
    # two-bone IK in the rig's frame: femur and tibia reach the ankle, knee bends up and out, tarsus lies on the floor
    var side: float = L.side
    var hip: Vector3 = L.hip
    var coxa_end := hip + Vector3(0.0, -0.05, 0.03 * side)
    var out := Vector3(foot.x - coxa_end.x, 0.0, foot.z - coxa_end.z)
    out = out.normalized() if out.length() > 0.001 else Vector3(0, 0, side)
    var ankle := foot - out * TARSUS * 0.9 + Vector3(0, TARSUS * 0.44, 0)
    var l1: float = FEMUR[L.i]
    var l2: float = TIBIA[L.i]
    var d := ankle - coxa_end
    var dl := clampf(d.length(), absf(l1 - l2) + 0.01, l1 + l2 - 0.005)
    var u := d.normalized()
    var a := (l1 * l1 - l2 * l2 + dl * dl) / (2.0 * dl)
    var h := sqrt(maxf(0.0, l1 * l1 - a * a))
    var pole := Vector3.UP + out * 0.8                        # knees up and out to the side
    var n := (pole - u * pole.dot(u)).normalized()
    var knee := coxa_end + u * a + n * h
    var ank := coxa_end + u * dl                              # out of reach: the foot follows the stretched leg
    var p: Array = L.parts
    place_seg(p[0], hip, coxa_end)
    place_seg(p[1], coxa_end, knee)
    place_seg(p[2], knee, ank)
    place_seg(p[3], ank, ank + (foot - ankle))
    p[4].position = knee
    p[5].position = ank


func drive_rig(r: Dictionary, target: Vector3, yaw: float, lift: float, groom: bool, delta: float, flying := false) -> void:
    # glide toward where the brain put it (no grid hops), turn smoothly, then move the feet.
    # target.y is the height of what it stands on (floor, desk, bed), or its height in the air while flying
    var root: Node3D = r.root
    var ground := target.y
    target.y = 0.0
    var flat := Vector3(root.position.x, 0.0, root.position.z)
    if flying:
        r.catch = true                                        # after landing, catch up instead of jumping there
    var fast: bool = flying or r.catch
    if r.fresh or (not fast and (target - flat).length() > 8.0):
        flat = target                                         # appears, or was teleported by a new scene
        r.fresh = true
        r.alt = ground
    var want_v := (target - flat) * (12.0 if fast else 7.0)
    var cap := 4000.0 if fast else 16.0
    if want_v.length() > cap:
        want_v = want_v.normalized() * cap
    r.vel = (r.vel as Vector3).lerp(want_v, clampf(delta * (14.0 if fast else 10.0), 0.0, 1.0))
    flat += (r.vel as Vector3) * delta
    if r.catch and not flying and (target - flat).length() < 0.5:
        r.catch = false
    r.alt = lerpf(r.alt, ground, clampf(delta * 12.0, 0.0, 1.0)) if fast else ground
    var bob := 0.0
    for L in r.legs:
        if L.t >= 0.0:
            bob = 0.012                                       # the body rises a little as a tripod swings
    root.position = Vector3(flat.x, float(r.alt) + lift + bob, flat.z)
    root.rotation.y = lerp_angle(root.rotation.y, yaw, clampf(delta * 7.0, 0.0, 1.0))
    r.still = 0.0 if (r.vel as Vector3).length() > 0.3 else float(r.still) + delta
    var airborne: bool = lift > 0.05 or flying or r.catch
    var stride := clampf((r.vel as Vector3).length() * 0.09, 0.18, 0.55)
    var swinging := false
    var need := [0.0, 0.0]
    for L in r.legs:
        var w: Vector3 = root.to_global(L.rest)
        w.y = float(r.alt)
        L.want = w + (r.vel as Vector3) * 0.06                # step a little ahead of where it is going
        if r.fresh:
            L.plant = L.want
            L.t = -1.0
        L.err = (L.plant as Vector3).distance_to(L.want)
        if L.t >= 0.0:
            swinging = true
        else:
            need[L.group] = maxf(need[L.group], L.err)
    r.fresh = false
    if not airborne and not swinging:
        var g := -1
        if need[0] > stride and need[1] > stride:
            g = 1 - int(r.last_group)
        elif need[0] > stride:
            g = 0
        elif need[1] > stride:
            g = 1
        elif float(r.still) > 0.25 and maxf(need[0], need[1]) > 0.06:
            g = 0 if need[0] >= need[1] else 1                 # stopped: shuffle the feet back into a neat stance
        if g >= 0:
            r.last_group = g
            for L in r.legs:
                if L.group == g and L.err > 0.03:
                    L.from = L.plant
                    L.t = 0.0
    for L in r.legs:
        var foot_w: Vector3
        if airborne:
            foot_w = root.to_global(L.rest * 0.5 + Vector3(0, 0.14, 0))   # legs tucked in during a jump
            L.plant = L.want
            L.t = -1.0
        elif L.t >= 0.0:
            L.t += delta / SWING_T
            var k := minf(L.t, 1.0)
            foot_w = (L.from as Vector3).lerp(L.want, k) + Vector3(0, sin(k * PI) * 0.12, 0)
            if L.t >= 1.0:
                L.plant = L.want
                L.t = -1.0
        else:
            foot_w = L.plant
        var foot := root.to_local(foot_w)
        if L.i == 0 and groom:                                 # grooming: the front legs rub together in front of its head
            var tt := Time.get_ticks_msec() * 0.016
            foot = Vector3(0.4 + 0.03 * sin(tt + L.side), 0.2 + 0.025 * sin(tt * 1.3), 0.035 * L.side)
            L.plant = L.want
            L.t = -1.0
        elif L.i == 0 and r.grooming:                          # done grooming: step the front feet back down
            L.from = root.to_global(Vector3(0.4, 0.2, 0.035 * L.side))
            L.t = 0.0
        pose_leg(L, foot)
    r.grooming = groom


func pose_wings(r: Dictionary, mode: String, delta: float) -> void:
    # rest: folded flat over the back, tips just overlapping; flap: spread and beating; sing: one wing out, vibrating
    var ms := Time.get_ticks_msec()
    for w in r.wings:
        var pv: Node3D = w.pivot
        var side: float = w.side
        var goal := Vector3(0.0, -0.06 * side, 0.08)
        if mode == "flap":
            var s := sin(ms * 0.09)
            pv.rotation = Vector3(0.3 * s * side, side * (0.95 + 0.55 * s), -0.15)
            continue
        if mode == "sing" and side > 0:
            goal = Vector3(0.0, 1.45 + 0.05 * sin(ms * 0.25), 0.0)
        pv.rotation = pv.rotation.lerp(goal, clampf(delta * 12.0, 0.0, 1.0))


func pose_prob(r: Dictionary, out: bool, delta: float) -> void:
    r.prob_out = lerpf(r.prob_out, 1.0 if out else 0.0, clampf(delta * 10.0, 0.0, 1.0))
    var k: float = r.prob_out
    if out:
        k *= 1.0 + 0.12 * sin(Time.get_ticks_msec() * 0.02)   # pumping while it feeds
    var base := Vector3(0.3, 0.26, 0.0)
    place_seg(r.prob, base, base + Vector3(0.03 + 0.08 * k, -0.04 - 0.16 * k, 0.0))


func build_threat() -> void:
    shadow_disc = mesh_node(cyl(1.0, 1.0, 0.01), mat("#000000", 1.0, 0.0, 0.6, 0.0, true))
    shadow_disc.visible = false
    add_child(shadow_disc)
    bird = Node3D.new()
    var body := mesh_node(sphere(0.6), mat("#050507", 0.6))
    body.scale = Vector3(1.6, 0.45, 0.9)
    bird.add_child(body)
    for side in [-1, 1]:
        var wing := mesh_node(sphere(1.0, 16), mat("#050507", 0.6))
        wing.scale = Vector3(0.7, 0.04, 1.6)
        wing.position = Vector3(-0.2, 0, 1.4 * side)
        bird.add_child(wing)
    bird.visible = false
    add_child(bird)


# ------------------------------------------------------------------ messages
func on_init(m: Dictionary) -> void:
    W = int(m["w"])
    H = int(m["h"])
    surfaces = m.get("surfaces", [])
    if m.has("cell_m"):
        build_room(1.0 / float(m["cell_m"]))
    build_arena()
    build_brain(m["pos"], m["cat"], m["region"])
    build_stim(m["stim"], m["drugs"], m["lesions"])


func on_events(m: Dictionary) -> void:
    if test_mode and not m["events"].is_empty():
        print("%.1f s  %s  %s" % [float(m["t"]), str(m["events"]), str(m["doing"])])
    if "escape" in m["events"]:
        hop = 1.0
    for title in m["new_missions"]:
        celebrate(title)


func on_state(m: Dictionary) -> void:
    st = m
    send_eyes()
    if m.get("vision") == null:
        ui.eyes_btn.text = "no eye model on the server"
    else:
        ui.eyes_btn.text = "close its eyes" if m["vision"] else "open its eyes"
    sync_things(m)
    for i in m["lit"]:
        brain_glow[int(i)] = 1.0
    charts_push(m)
    update_ui(m)


func push_hist(h: Array, v: float, keep: int) -> void:
    h.append(v)
    if h.size() > keep:
        h.pop_front()


func charts_push(m: Dictionary) -> void:
    if raster_img == null:
        return
    if cmd_hist.is_empty():
        for c in m["cmds"]:
            cmd_names.append(c[0])
            cmd_hist.append([])
        for f in FEEL:
            feel_hist.append([])
    for k in range(cmd_hist.size()):
        push_hist(cmd_hist[k], float(m["cmds"][k][1]), CMD_N)
    for k in range(FEEL.size()):
        push_hist(feel_hist[k], float(m[FEEL[k][1]]), FEEL_N)
    if sense_names.is_empty():
        for k in m["senses"].keys():
            sense_names.append(k)
            sense_hist.append([])
    for k in range(sense_names.size()):
        push_hist(sense_hist[k], float(m["senses"].get(sense_names[k], 0)), CMD_N)
    var cnt := PackedInt32Array()
    cnt.resize(region_size.size())
    cnt.fill(0)
    for r in range(RASTER_ROWS):                          # the raster: a new column for this 50 ms
        raster_img.set_pixel(raster_col, r, Color(0, 0, 0, 0))
    var bins := {}                                        # raster row -> [cells firing, region]
    for i in m["lit"]:                                    # ponytail: per-neuron loop; a seizure (tens of thousands lit) costs a few ms
        var j := int(i)
        var r := brain_region[j]
        cnt[r] += 1
        var b := raster_bin[j]
        bins[b] = [bins[b][0] + 1 if bins.has(b) else 1, r]
    var per_row := float(brain_region.size()) / RASTER_ROWS
    for b in bins:                                        # brightness = share of the row's cells firing (full at 10%)
        var col := Color(REGION_COL[bins[b][1]])
        col.a = clampf(bins[b][0] / (per_row * 0.10), 0.12, 1.0)
        raster_img.set_pixel(raster_col, b, col)
    raster_col = (raster_col + 1) % CMD_N
    raster_tex.update(raster_img)
    for r in range(cnt.size()):
        if region_size[r] > 0:
            region_rate[r] = lerpf(region_rate[r], float(cnt[r]) / region_size[r], 0.3)
    if ui.has("charts") and ui.charts.visible:
        ui.charts.queue_redraw()


func sync_things(m: Dictionary) -> void:
    var want := {}
    for it in m["items"]:
        want["item:%d:%d:%s" % [int(it[0]), int(it[1]), it[2]]] = it
    for g in m["glass"]:
        want["glass:%d:%d" % [int(g[0]), int(g[1])]] = g
    for r in m["rocks"]:
        want["rock:%d:%d" % [int(r[0]), int(r[1])]] = r
    for t in m["temps"]:
        want["temp:%d:%d:%s" % [int(t[0]), int(t[1]), t[2]]] = t
    for t in m.get("smells", []):
        want["smell:%d:%d:%s" % [int(t[0]), int(t[1]), t[2]]] = t
    for key in nodes.keys():
        if not want.has(key):
            nodes[key].queue_free()
            nodes.erase(key)
    for key in want.keys():
        var v = want[key]
        if not nodes.has(key):
            nodes[key] = make_thing(key, v)
            add_child(nodes[key])
        if key.begins_with("item:") and v[2] != "bitter":
            var s := clampf(float(v[3]) / 80.0, 0.35, 1.0)
            nodes[key].get_child(0).scale = Vector3.ONE * s


func make_thing(key: String, v: Array) -> Node3D:
    var root := Node3D.new()
    root.position = cell_pos(v[0], v[1])
    if key.begins_with("item:") and v.size() > 4:
        root.position.y = float(v[4])                       # on the desk, the bed...
    if key.begins_with("glass:"):
        var g := mesh_node(box(Vector3(1.0, 1.0, 1.0)), mat("#ffffff", 0.05, 0.0, 0.06))
        g.position.y = 0.5
        root.add_child(g)
        var top := mesh_node(box(Vector3(1.0, 0.01, 1.0)), mat("#ffffff", 0.3, 0.0, 0.25, 0.0, true))
        top.position.y = 1.0
        root.add_child(top)
    elif key.begins_with("temp:"):
        var hot: bool = v[2] == "heat"
        var col := "#ff7a2e" if hot else "#7fc8ff"
        var core := mesh_node(cyl(0.22, 0.28, 0.12), mat(col, 0.4, 0.0, 1.0, 1.4))
        core.position.y = 0.06
        root.add_child(core)
        for k in range(3):                                   # rings showing how far it reaches
            var ring := mesh_node(cyl(1.2 + k * 1.3, 1.2 + k * 1.3, 0.004), mat(col, 1.0, 0.0, 0.05 - k * 0.012, 0.0, true))
            ring.position.y = 0.01 + k * 0.002
            root.add_child(ring)
    elif key.begins_with("smell:"):                        # a drop of vinegar: a small pale puddle and its scent
        var drop := mesh_node(cyl(0.3, 0.34, 0.04), mat("#d8cf8a", 0.15, 0.0, 0.85))
        drop.position.y = 0.02
        root.add_child(drop)
        for k in range(2):
            var ring := mesh_node(cyl(1.4 + k * 1.6, 1.4 + k * 1.6, 0.004), mat("#d8cf8a", 1.0, 0.0, 0.035 - k * 0.012, 0.0, true))
            ring.position.y = 0.01 + k * 0.002
            root.add_child(ring)
    elif key.begins_with("rock:"):
        var r := mesh_node(sphere(0.5, 10), mat("#1f1f24", 0.95))
        r.scale = Vector3(1.0, 0.7, 0.9)
        r.rotation.y = float(int(v[0]) * 7 + int(v[1]) * 3)
        r.position.y = 0.3
        root.add_child(r)
    else:
        var kind: String = v[2]
        var n: MeshInstance3D
        if kind == "sugar":
            n = mesh_node(box(Vector3(0.42, 0.42, 0.42)), mat("#f4f4f6", 0.35, 0.0, 1.0, 0.35))
            n.position.y = 0.21
        elif kind == "salt":
            n = mesh_node(box(Vector3(0.3, 0.3, 0.3)), mat("#c9c9cf", 0.6))
            n.position.y = 0.15
        elif kind == "bitter":
            n = mesh_node(sphere(0.26), mat("#050506", 0.08, 0.6))
            n.position.y = 0.26
            var ring := mesh_node(cyl(0.34, 0.34, 0.005), mat("#ffffff", 0.3, 0.0, 0.5, 0.0, true))
            ring.position.y = 0.01
            root.add_child(ring)
        else:
            n = mesh_node(sphere(0.22), mat("#e8f0f8", 0.02, 0.0, 0.25))
            n.position.y = 0.22
        root.add_child(n)
        root.move_child(n, 0)
        if kind == "sugar" or kind == "bitter":             # faint smell haze
            var haze := mesh_node(cyl(2.2, 2.2, 0.005), mat("#ffffff", 1.0, 0.0, 0.012, 0.0, true))
            haze.position.y = 0.02
            root.add_child(haze)
    return root


# ------------------------------------------------------------------ animation
func animate(delta: float) -> void:
    if not st.is_empty():
        var f: Array = st["fly"]
        var air: Array = st.get("air", [f[0], f[1], 0.0, 0.0])
        var flying: bool = st.get("flying", false)
        var dir: Vector2 = DIRS[int(st["heading"])]
        if not flying and not was_flying and Vector2(f[0], f[1]).distance_to(last_fly) > 3.0:
            hop = max(hop, 0.6)
        was_flying = flying
        last_fly = Vector2(f[0], f[1])
        hop = max(0.0, hop - delta * 1.6)
        var lift := sin(hop * PI) * 2.2 if hop > 0.0 else (-0.07 if st["asleep"] else 0.0)   # asleep: resting low
        var flutter: bool = flying or float(st["shadow"]) >= 0.0 or int(st["escaped"]) > 0 or hop > 0.0
        var groom: bool = float(fly_rig.still) > 2.0 and not (st["eating"] or st["probing"] or st["asleep"] or flutter)
        drive_rig(fly_rig, cell_pos(air[0], air[1]) + Vector3(0, float(air[2]), 0),
                  -float(air[3]) if flying else -atan2(dir.y, dir.x), lift, groom, delta, flying)
        pose_wings(fly_rig, "flap" if flutter else "rest", delta)
        pose_prob(fly_rig, st["eating"] or st["probing"], delta)
        fly_rig.blob.visible = hop <= 0.0 and not fly_rig.catch
        var hh := float(st["clock"])                        # lights fade at dusk and come up at dawn
        var light := clampf(minf(hh - 5.5, 20.5 - hh), 0.0, 1.0)
        if test_mode and "night" in OS.get_cmdline_user_args():
            light = 0.0
        sun.light_energy = lerpf(0.18, 1.25, light) * (0.75 if room_s > 0.0 else 1.0)
        world_env.ambient_light_energy = lerpf(0.1, 0.45, light) * (1.6 if room_s > 0.0 else 1.0)   # walls bounce light round a room
        if room_s > 0.0:                                     # the sky in the window, and the lamps at night
            world_env.background_color = Color("#0b1020").lerp(Color("#a9c8e6"), light)
            for l in lamps:
                if l[0] is Light3D:
                    l[0].light_energy = l[1] * (1.0 - light)
                else:
                    l[0].emission_energy_multiplier = l[1] * (1.0 - light)
        var mv: Array = st["male"]
        if mv.is_empty():
            male.visible = false
            male_rig.fresh = true
        else:
            male.visible = true
            var md: Vector2 = DIRS[int(mv[2])]
            drive_rig(male_rig, cell_pos(mv[0], mv[1]) + Vector3(0, float(mv[4]) if mv.size() > 4 else 0.0, 0), -atan2(md.y, md.x), 0.0, false, delta)
            pose_wings(male_rig, "sing" if mv[3] else "rest", delta)
            pose_prob(male_rig, false, delta)
        var loom := float(st["shadow"])
        shadow_disc.visible = loom >= 0.0
        bird.visible = loom >= 0.0
        if loom >= 0.0:
            var r := 1.0 + 6.0 * loom
            shadow_disc.position = Vector3(fly.position.x, float(fly_rig.alt) + 0.02, fly.position.z)
            shadow_disc.scale = Vector3(r, 1, r)
            shadow_disc.material_override.albedo_color.a = 0.25 + 0.45 * loom
            bird.position = Vector3(fly.position.x - 2.0 + 2.0 * loom, 10.0 - 8.0 * loom, fly.position.z)
    if pov:                                            # first person: from its head, looking where it faces
        pov_cam.global_transform = (fly.global_transform * Transform3D(Basis(Vector3.UP, -PI / 2), Vector3(0.36, 0.38, 0.0))).orthonormalized()
    if free_cam:                                     # free roam: fly the camera anywhere
        var move := Vector3.ZERO
        var fwd := Vector3(-sin(look_yaw), 0.0, -cos(look_yaw))     # walk across the ground, like most games
        var side := Vector3(cos(look_yaw), 0.0, -sin(look_yaw))
        if Input.is_key_pressed(KEY_W): move += fwd
        if Input.is_key_pressed(KEY_S): move -= fwd
        if Input.is_key_pressed(KEY_A): move -= side
        if Input.is_key_pressed(KEY_D): move += side
        if Input.is_key_pressed(KEY_E): move += Vector3.UP
        if Input.is_key_pressed(KEY_Q): move -= Vector3.UP
        var speed := (24.0 if Input.is_key_pressed(KEY_SHIFT) else 8.0) * (12.0 if room_s > 0.0 else 1.0)
        if move.length() > 0.0:
            cam.position += move.normalized() * speed * delta
        cam.position.y = maxf(cam.position.y, 0.35)       # glide along the floor, never through it
        if room_s > 0.0:
            cam.position = room_clamp(cam.position)
        cam.rotation = Vector3(look_pitch, look_yaw, 0.0)
    else:
        var target_c := Vector3(fly.position.x, fly.position.y + 0.3, fly.position.z) if follow else Vector3.ZERO
        var d := cam_dist * (0.42 if follow else 1.35)
        if room_s > 0.0 and not follow:                     # F: the whole bedroom, from high by the door
            target_c = Vector3(0.0, 0.5 * room_s, 0.0)
            d = 2.4 * room_s
        var p := cam_pitch
        var want := target_c + Vector3(sin(cam_yaw) * cos(p), sin(p), cos(cam_yaw) * cos(p)) * d
        if room_s > 0.0:
            var a := arm(target_c, want)
            while follow and a.distance_to(target_c) < 0.6 * d and p < 1.45:   # furniture in the way: rise over it
                p = minf(p + 0.15, 1.45)
                a = arm(target_c, target_c + Vector3(sin(cam_yaw) * cos(p), sin(p), cos(cam_yaw) * cos(p)) * d)
            want = a
        cam.fov = 42.0 if follow or room_s <= 0.0 else 62.0      # the room view needs a wider lens
        cam.position = want if follow and fly_rig.catch else cam.position.lerp(want, clampf(delta * 4.0, 0.0, 1.0))   # in flight: stay on it
        if room_s > 0.0:
            cam.position = room_clamp(cam.position)
        cam.look_at(target_c, Vector3.UP)
    if brain_mm != null:
        var sway := 0.0 if brain_touched else sin(Time.get_ticks_msec() * 0.00035) * 0.5
        brain_pivot.rotation = Vector3(brain_pitch, brain_yaw + sway, 0.0)
        brain_cam.position = Vector3(0, 0.08, brain_zoom)
        brain_cam.look_at(Vector3.ZERO, Vector3.UP)
        var fade := pow(0.05, delta)
        var k := 0                                           # firing neurons go on the spark layer, drawn over everything
        for i in brain_glow.keys():
            var g: float = brain_glow[i] * fade
            if g < 0.05:
                brain_glow.erase(i)
            else:
                brain_glow[i] = g
                if k < SPARKS:
                    brain_spark.set_instance_transform(k, Transform3D(Basis(), brain_pos[i]))
                    brain_spark.set_instance_color(k, brain_lit[i] * g)
                    k += 1
        if sel_neuron >= 0 and k < SPARKS and Time.get_ticks_msec() % 600 < 400:   # the neuron you picked blinks white
            brain_spark.set_instance_transform(k, Transform3D(Basis().scaled(Vector3.ONE * 1.6), brain_pos[sel_neuron]))
            brain_spark.set_instance_color(k, Color(1, 1, 1))
            k += 1
        brain_spark.visible_instance_count = k
    if fly_cam != null and (brain_mode or ui.charts_panel.visible):
        fly_cam.position = fly.position + Vector3(2.6, 2.2, 2.6)
        fly_cam.look_at(fly.position + Vector3(0, 0.3, 0), Vector3.UP)


func _unhandled_input(event: InputEvent) -> void:
    if event is InputEventMouseButton:
        if event.button_index == MOUSE_BUTTON_RIGHT:
            orbiting = event.pressed
        elif event.button_index == MOUSE_BUTTON_WHEEL_UP and event.pressed:
            if brain_mode:
                brain_zoom = max(0.9, brain_zoom * 0.9)
            else:
                cam_dist = max(6.0, cam_dist * (0.8 if room_s > 0.0 else 0.9))
        elif event.button_index == MOUSE_BUTTON_WHEEL_DOWN and event.pressed:
            if brain_mode:
                brain_zoom = min(5.0, brain_zoom * 1.1)
            else:
                cam_dist = min(4.5 * room_s if room_s > 0.0 else 80.0, cam_dist * (1.25 if room_s > 0.0 else 1.1))
        elif event.button_index == MOUSE_BUTTON_LEFT and event.pressed and brain_mode:
            pick_neuron(event.position)
        elif event.button_index == MOUSE_BUTTON_LEFT and event.pressed and tool != "":
            var o := cam.project_ray_origin(event.position)  # the nearest of the floor, the desk, the bed... under the cursor
            var dv := cam.project_ray_normal(event.position)
            var best := [INF, 0, 0, 0]
            for lv in range(surfaces.size() + 1):
                var hit = Plane(Vector3.UP, 0.0 if lv == 0 else float(surfaces[lv - 1][1])).intersects_ray(o, dv)
                if hit == null:
                    continue
                var cx := int(floor(hit.x + W / 2.0))
                var cy := int(floor(hit.z + H / 2.0))
                if lv > 0:
                    var sf: Array = surfaces[lv - 1]
                    if not (cx >= int(sf[2]) and cx < int(sf[4]) and cy >= int(sf[3]) and cy < int(sf[5])):
                        continue
                if o.distance_to(hit) < best[0]:
                    best = [o.distance_to(hit), cx, cy, lv]
            if best[0] < INF:
                send({"cmd": "place", "kind": tool, "x": best[1], "y": best[2], "level": best[3]})
    elif event is InputEventMouseMotion and orbiting:
        if brain_mode:
            brain_touched = true
            brain_yaw += event.relative.x * 0.006
            brain_pitch = clampf(brain_pitch + event.relative.y * 0.006, -1.4, 1.4)
        elif free_cam:
            look_yaw -= event.relative.x * 0.005
            look_pitch = clampf(look_pitch - event.relative.y * 0.005, -1.5, 1.5)
        else:
            cam_yaw -= event.relative.x * 0.006
            cam_pitch = clampf(cam_pitch + event.relative.y * 0.006, 0.15, 1.5)
    elif event is InputEventKey and event.pressed and not event.echo:
        var moves := {KEY_UP: [0, -1], KEY_DOWN: [0, 1], KEY_LEFT: [-1, 0], KEY_RIGHT: [1, 0]}
        if moves.has(event.keycode):
            send({"cmd": "move", "dx": moves[event.keycode][0], "dy": moves[event.keycode][1]})
        elif VIEW_KEYS.has(event.keycode):
            set_view(VIEW_KEYS[event.keycode])
        elif event.keycode == KEY_H:
            panels_hidden = not panels_hidden
            show_panels()
        elif event.keycode == KEY_I:
            ui.eyes_frame.visible = not ui.eyes_frame.visible
        elif event.keycode == KEY_SPACE:
            send({"cmd": "action", "name": "pause"})


# ------------------------------------------------------------------ the brain: the only colour
func build_brain(pos: Array, cats: Array, regions: Array) -> void:
    # a ghost brain: every neuron a faint point tinted by its real region, added together like light;
    # firing neurons glow bright in their circuit's colour and fade like calcium imaging
    var vp := SubViewport.new()
    vp.size = Vector2i(1280, 900)
    vp.own_world_3d = true
    vp.msaa_3d = Viewport.MSAA_4X
    vp.render_target_update_mode = SubViewport.UPDATE_ALWAYS
    add_child(vp)
    var env := Environment.new()
    env.background_mode = Environment.BG_COLOR
    env.background_color = Color("#050507")
    env.glow_enabled = true                        # a tight glow on firing neurons only: no bloom haze
    env.glow_intensity = 0.8
    env.glow_bloom = 0.0
    env.glow_hdr_threshold = 0.6
    for lv in range(7):
        env.set_glow_level(lv, 1.0 if lv <= 1 else 0.0)
    var we := WorldEnvironment.new()
    we.environment = env
    vp.add_child(we)
    brain_cam = Camera3D.new()
    brain_cam.fov = 36
    vp.add_child(brain_cam)
    brain_cam.current = true
    brain_pivot = Node3D.new()
    vp.add_child(brain_pivot)
    var n := cats.size()
    brain_mm = MultiMesh.new()
    brain_mm.transform_format = MultiMesh.TRANSFORM_3D
    brain_mm.use_colors = true
    brain_mm.mesh = box(Vector3(0.008, 0.008, 0.008))
    brain_mm.instance_count = n
    brain_rest.resize(n)
    brain_pos.resize(n)
    brain_lit.resize(n)
    brain_cat.resize(n)
    for i in range(n):
        brain_pos[i] = Vector3(pos[i * 3], -float(pos[i * 3 + 1]), pos[i * 3 + 2])
        brain_mm.set_instance_transform(i, Transform3D(Basis(), brain_pos[i]))
        var rc := Color(REGION_COL[int(regions[i])])
        var rest := rc * 0.22                          # solid specks, depth-sorted: crisp, not fog
        rest.a = 1.0
        brain_rest[i] = rest
        var c := int(cats[i])
        brain_cat[i] = c
        var lit := Color(CAT[c]) if CAT.has(c) else rc.lightened(0.45)
        lit.a = 1.0
        brain_lit[i] = lit
        brain_mm.set_instance_color(i, rest)
    var mmi := MultiMeshInstance3D.new()
    mmi.multimesh = brain_mm
    var m := StandardMaterial3D.new()
    m.shading_mode = BaseMaterial3D.SHADING_MODE_UNSHADED
    m.vertex_color_use_as_albedo = true
    mmi.material_override = m
    brain_pivot.add_child(mmi)
    brain_spark = MultiMesh.new()
    brain_spark.transform_format = MultiMesh.TRANSFORM_3D
    brain_spark.use_colors = true
    brain_spark.mesh = box(Vector3(0.012, 0.012, 0.012))
    brain_spark.instance_count = SPARKS
    brain_spark.visible_instance_count = 0
    var smi := MultiMeshInstance3D.new()
    smi.multimesh = brain_spark
    var sm := StandardMaterial3D.new()
    sm.shading_mode = BaseMaterial3D.SHADING_MODE_UNSHADED
    sm.vertex_color_use_as_albedo = true
    sm.blend_mode = BaseMaterial3D.BLEND_MODE_ADD
    sm.no_depth_test = true                            # activity deep inside still shows
    sm.render_priority = 1
    smi.material_override = sm
    brain_pivot.add_child(smi)
    ui.brain_view.texture = vp.get_texture()
    ui.big_brain.texture = vp.get_texture()
    ui.chart_brain.texture = vp.get_texture()
    # charts: each neuron's region, and its raster row (all neurons, sorted by region, binned into rows)
    brain_region.resize(n)
    region_size.resize(REGION_COL.size())
    region_size.fill(0)
    region_rate.resize(REGION_COL.size())
    region_rate.fill(0.0)
    for i in range(n):
        brain_region[i] = int(regions[i])
        region_size[brain_region[i]] += 1
    var start := PackedInt32Array()
    start.resize(region_size.size())
    var total := 0
    for r in range(region_size.size()):
        start[r] = total
        total += region_size[r]
    raster_bin.resize(n)
    for i in range(n):
        var r := brain_region[i]
        raster_bin[i] = int(start[r] * RASTER_ROWS / n)
        start[r] += 1
    raster_img = Image.create(CMD_N, RASTER_ROWS, false, Image.FORMAT_RGBA8)
    raster_tex = ImageTexture.create_from_image(raster_img)
    # a small live camera on the fly, shown inside Brain mode
    var fvp := SubViewport.new()
    fvp.size = Vector2i(600, 400)
    fvp.world_3d = get_viewport().world_3d
    fvp.msaa_3d = Viewport.MSAA_4X
    fvp.render_target_update_mode = SubViewport.UPDATE_ALWAYS
    add_child(fvp)
    fly_cam = Camera3D.new()
    fly_cam.fov = 45
    fvp.add_child(fly_cam)
    fly_cam.current = true
    ui.fly_view.texture = fvp.get_texture()
    ui.chart_fly.texture = fvp.get_texture()


# ------------------------------------------------------------------ its eyes
func build_eyes() -> void:
    # its eyes see a lit lab: a bright sky above and a pale haze in the distance, so objects stand out dark
    # against it (the game's black void is for us). Same arena, same lights otherwise.
    var env: Environment = world_env.duplicate()
    env.background_color = Color("#8e8e94")
    env.fog_light_color = Color("#8e8e94")
    env.ambient_light_energy = 1.1
    eye_env = env
    pov_vp = SubViewport.new()                                 # first person (V): same eyes, one wide forward view
    pov_vp.world_3d = get_viewport().world_3d
    pov_vp.msaa_3d = Viewport.MSAA_4X
    pov_vp.render_target_update_mode = SubViewport.UPDATE_DISABLED
    add_child(pov_vp)
    pov_cam = Camera3D.new()
    pov_cam.fov = 75.0
    pov_cam.near = 0.02
    pov_cam.environment = env
    pov_cam.cull_mask = 1
    pov_vp.add_child(pov_cam)
    pov_cam.current = true
    ui.pov_view.texture = pov_vp.get_texture()
    for n in fly.find_children("*", "VisualInstance3D", true, false):
        n.layers = 2
    for k in 2:
        var vp := SubViewport.new()
        vp.size = Vector2i(EYE_PX, EYE_PX)
        vp.world_3d = get_viewport().world_3d
        vp.render_target_update_mode = SubViewport.UPDATE_ALWAYS
        add_child(vp)
        var cam := Camera3D.new()
        cam.fov = 120
        cam.near = 0.02
        cam.far = 80.0
        cam.environment = env
        cam.cull_mask = 1                                      # not its own body (layer 2): its legs would fill the lower view
        vp.add_child(cam)
        cam.current = true
        eye_vps.append(vp)
        eye_cams.append(cam)
        ui.eye_views[k].texture = vp.get_texture()


func update_eyes() -> void:
    for k in 2:
        var side := -1.0 if k == 0 else 1.0                    # +z is its right
        var local := Transform3D(Basis(Vector3.UP, -(PI / 2 + side * EYE_YAW)), Vector3(0.34, 0.38, side * 0.07))
        eye_cams[k].global_transform = (fly.global_transform * local).orthonormalized()


func send_eyes() -> void:
    # one picture per eye for each 50 ms brain step, whatever the frame rate, so a slow brain doesn't see
    # bigger jumps between pictures than its own time allows
    if not st.get("vision", false):
        return
    var pics := []
    for vp in eye_vps:
        var img: Image = vp.get_texture().get_image()
        img.convert(Image.FORMAT_L8)                           # its eyes see brightness, not colour
        pics.append(Marshalls.raw_to_base64(img.get_data()))
    send({"cmd": "eyes", "w": EYE_PX, "h": EYE_PX, "l": pics[0], "r": pics[1]})


# ------------------------------------------------------------------ UI: quiet, monochrome
func flat(bg: String, border := "", radius := 2, pad := 8) -> StyleBoxFlat:
    var s := StyleBoxFlat.new()
    s.bg_color = Color(bg)
    s.set_corner_radius_all(radius)
    s.set_content_margin_all(pad)
    if border != "":
        s.border_color = Color(border)
        s.set_border_width_all(1)
    return s


func glass_panel() -> PanelContainer:
    var p := PanelContainer.new()
    p.add_theme_stylebox_override("panel", flat("#0c0c10d0", LINE, 4, 14))
    return p


func label(text: String, color := INK, size := 14) -> Label:
    var l := Label.new()
    l.text = text
    l.add_theme_color_override("font_color", Color(color))
    l.add_theme_font_size_override("font_size", size)
    return l


func caps(text: String) -> Label:
    var l := label(text.to_upper(), DIM, 11)
    return l


func rich(size := 13) -> RichTextLabel:
    var r := RichTextLabel.new()
    r.bbcode_enabled = true
    r.fit_content = true
    r.scroll_active = false
    r.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
    r.add_theme_font_size_override("normal_font_size", size)
    r.add_theme_font_size_override("bold_font_size", size)
    r.add_theme_color_override("default_color", Color(INK))
    return r


func button(text: String, on_press: Callable) -> Button:
    var b := Button.new()
    b.text = text
    b.add_theme_stylebox_override("normal", flat("#00000000", LINE, 3, 7))
    b.add_theme_stylebox_override("hover", flat("#ffffff12", "#ffffff40", 3, 7))
    b.add_theme_stylebox_override("pressed", flat("#ffffff24", "#ffffff60", 3, 7))
    b.add_theme_stylebox_override("focus", flat("#00000000", "#ffffff40", 3, 7))
    b.add_theme_color_override("font_color", Color(INK))
    b.add_theme_color_override("font_hover_color", Color("#ffffff"))
    b.add_theme_font_size_override("font_size", 13)
    b.alignment = HORIZONTAL_ALIGNMENT_LEFT
    b.pressed.connect(on_press)
    return b


func meter() -> ProgressBar:
    var p := ProgressBar.new()
    p.show_percentage = false
    p.custom_minimum_size = Vector2(0, 3)
    p.add_theme_stylebox_override("background", flat("#ffffff14", "", 0, 0))
    p.add_theme_stylebox_override("fill", flat("#f2f2f4", "", 0, 0))
    return p


func build_ui() -> void:
    var layer := CanvasLayer.new()
    add_child(layer)
    var root := Control.new()
    root.set_anchors_preset(Control.PRESET_FULL_RECT)
    root.mouse_filter = Control.MOUSE_FILTER_IGNORE
    layer.add_child(root)
    # first person (V): its view fills the screen behind the panels (the texture comes from build_eyes)
    ui.pov_view = TextureRect.new()
    ui.pov_view.set_anchors_preset(Control.PRESET_FULL_RECT)
    ui.pov_view.offset_top = TOP_BAR
    ui.pov_view.expand_mode = TextureRect.EXPAND_IGNORE_SIZE
    ui.pov_view.mouse_filter = Control.MOUSE_FILTER_IGNORE
    ui.pov_view.visible = false
    root.add_child(ui.pov_view)
    # the top bar: title left, the views in the middle, numbers right. Dark, so it reads over any scene.
    var bar := ColorRect.new()
    bar.color = Color("#08080af2")
    bar.set_anchors_preset(Control.PRESET_TOP_WIDE)
    bar.offset_bottom = TOP_BAR
    bar.mouse_filter = Control.MOUSE_FILTER_IGNORE
    root.add_child(bar)
    var hair := ColorRect.new()
    hair.color = Color(LINE)
    hair.set_anchors_preset(Control.PRESET_TOP_WIDE)
    hair.offset_top = TOP_BAR
    hair.offset_bottom = TOP_BAR + 1
    hair.mouse_filter = Control.MOUSE_FILTER_IGNORE
    root.add_child(hair)
    var tabs := HBoxContainer.new()
    tabs.anchor_left = 0.5
    tabs.anchor_right = 0.5
    tabs.grow_horizontal = Control.GROW_DIRECTION_BOTH
    tabs.offset_top = 16
    tabs.add_theme_constant_override("separation", 4)
    root.add_child(tabs)
    for v in VIEWS:
        var key: String = v[0]
        var tb := button(v[1], func(): set_view(key))
        tb.alignment = HORIZONTAL_ALIGNMENT_CENTER
        tb.custom_minimum_size = Vector2(78, 0)
        tabs.add_child(tb)
        view_tabs[key] = tb
    ui.hint = label("", DIM, 11)
    ui.hint.anchor_left = 0.5
    ui.hint.anchor_right = 0.5
    ui.hint.grow_horizontal = Control.GROW_DIRECTION_BOTH
    ui.hint.horizontal_alignment = HORIZONTAL_ALIGNMENT_CENTER
    ui.hint.offset_top = 56
    root.add_child(ui.hint)
    var title := VBoxContainer.new()
    title.position = Vector2(28, 16)
    title.add_child(label("Fly Brain Lab", "#ffffff", 22))
    title.add_child(label("138,639 neurons, wired as in a real fruit fly", DIM, 12))
    root.add_child(title)
    ui.score = label("0", "#ffffff", 22)
    ui.score.horizontal_alignment = HORIZONTAL_ALIGNMENT_RIGHT
    ui.score.position = Vector2(1372, 20)
    ui.score.size = Vector2(200, 30)
    root.add_child(ui.score)
    ui.clock = label("", DIM, 12)
    ui.clock.horizontal_alignment = HORIZONTAL_ALIGNMENT_RIGHT
    ui.clock.position = Vector2(1072, 52)
    ui.clock.size = Vector2(500, 20)
    root.add_child(ui.clock)
    # left: controls
    var left := glass_panel()
    left.position = Vector2(24, 96)
    left.size = Vector2(230, 780)
    root.add_child(left)
    ui.left = left
    var scroll := ScrollContainer.new()
    scroll.horizontal_scroll_mode = ScrollContainer.SCROLL_MODE_DISABLED
    left.add_child(scroll)
    var lbox := VBoxContainer.new()
    lbox.size_flags_horizontal = Control.SIZE_EXPAND_FILL
    lbox.add_theme_constant_override("separation", 4)
    var holder := VBoxContainer.new()
    holder.size_flags_horizontal = Control.SIZE_EXPAND_FILL
    scroll.add_child(holder)
    holder.add_child(lbox)
    ui.lbox = lbox
    ui.sbox = VBoxContainer.new()
    ui.sbox.size_flags_horizontal = Control.SIZE_EXPAND_FILL
    ui.sbox.add_theme_constant_override("separation", 4)
    ui.sbox.visible = false
    holder.add_child(ui.sbox)
    var sim_row := HBoxContainer.new()                     # the simulation itself: walking, speed, pause
    sim_row.add_theme_constant_override("separation", 4)
    for s in [["walk", "walk"], ["speed", "speed"], ["pause", "pause"]]:
        var nm: String = s[1]
        var sb := button(s[0], func(): send({"cmd": "action", "name": nm}))
        sb.alignment = HORIZONTAL_ALIGNMENT_CENTER
        sb.size_flags_horizontal = Control.SIZE_EXPAND_FILL
        sim_row.add_child(sb)
    lbox.add_child(sim_row)
    lbox.add_child(spacer(10))
    var pages := tabbed(lbox, ["Act", "Scenes", "Place"])
    var actions := [["Give sugar", "sugar"], ["Give salt", "salt"], ["Give water", "water"], ["Give bitter poison", "bitter"],
                    ["Scare once", "scare"], ["Keep scaring", "keep"], ["Cover its mouth", "mouth"], ["Glass in front of food", "glass"],
                    ["Take the food away", "take"], ["Forget what it learned", "forget"],
                    ["Bring in a male / send him away", "male"], ["Keep it awake on / off", "awake"]]
    for a in actions:
        var nm: String = a[1]
        pages[0].add_child(button(a[0], func(): send({"cmd": "action", "name": nm})))
    for sc in [["Free roam", "roam"], ["Obstacle course", "obstacles"], ["Pain zone", "pain"], ["Constant threat", "threat"],
               ["Glass maze", "maze"], ["Mixed buffet", "feast"], ["Frustration test", "frustrate"], ["Learning test", "learn"]]:
        var name: String = sc[1]
        pages[1].add_child(button(sc[0], func(): send({"cmd": "scene", "name": name})))
    var place_note := label("Pick one, then click the floor or a piece of furniture. Pick it again to stop.", DIM, 11)
    place_note.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
    place_note.custom_minimum_size.x = 190
    pages[2].add_child(place_note)
    var tools := HFlowContainer.new()
    for kind in ["rock", "glass", "sugar", "bitter", "vinegar", "heat", "cold", "erase"]:
        var k: String = kind
        var tb := button(kind, func(): pick_tool(k))
        tb.custom_minimum_size = Vector2(62, 0)
        tool_buttons[kind] = tb
        tools.add_child(tb)
    pages[2].add_child(tools)
    # right: the brain (the only colour), then missions and memory
    var right := glass_panel()
    right.position = Vector2(1236, 96)
    right.size = Vector2(340, 780)
    root.add_child(right)
    ui.right = right
    var rbox := VBoxContainer.new()
    rbox.add_theme_constant_override("separation", 6)
    var rscroll := ScrollContainer.new()
    rscroll.horizontal_scroll_mode = ScrollContainer.SCROLL_MODE_DISABLED
    right.add_child(rscroll)
    rbox.size_flags_horizontal = Control.SIZE_EXPAND_FILL
    rscroll.add_child(rbox)
    rbox.add_child(caps("Its brain, live"))
    ui.brain_view = TextureRect.new()
    ui.brain_view.custom_minimum_size = Vector2(312, 240)
    ui.brain_view.expand_mode = TextureRect.EXPAND_IGNORE_SIZE
    ui.brain_view.stretch_mode = TextureRect.STRETCH_KEEP_ASPECT_CENTERED
    rbox.add_child(ui.brain_view)
    # Brain mode: the brain fills the centre, with a live view of the fly in the corner
    ui.big_brain = TextureRect.new()
    ui.big_brain.position = Vector2(274, 96)
    ui.big_brain.size = Vector2(942, 648)
    ui.big_brain.expand_mode = TextureRect.EXPAND_IGNORE_SIZE
    ui.big_brain.stretch_mode = TextureRect.STRETCH_KEEP_ASPECT_CENTERED
    ui.big_brain.mouse_filter = Control.MOUSE_FILTER_IGNORE
    ui.big_brain.visible = false
    root.add_child(ui.big_brain)
    # chart mode (C): the fly and its brain on the left, every brain signal charted on the right
    ui.chart_bg = ColorRect.new()                      # hides the arena behind, below the title
    ui.chart_bg.color = Color("#050507")
    ui.chart_bg.set_anchors_preset(Control.PRESET_FULL_RECT)
    ui.chart_bg.offset_top = TOP_BAR
    ui.chart_bg.mouse_filter = Control.MOUSE_FILTER_IGNORE
    ui.chart_bg.visible = false
    root.add_child(ui.chart_bg)
    ui.charts_panel = glass_panel()
    ui.charts_panel.add_theme_stylebox_override("panel", flat("#0c0c10f2", LINE, 4, 14))
    ui.charts_panel.position = Vector2(450, 96)
    ui.charts_panel.size = Vector2(1126, 654)
    ui.charts_panel.visible = false
    root.add_child(ui.charts_panel)
    ui.charts = Control.new()
    ui.charts.draw.connect(draw_charts)
    ui.charts_panel.add_child(ui.charts)
    ui.chart_side = VBoxContainer.new()
    ui.chart_side.position = Vector2(24, 96)
    ui.chart_side.size = Vector2(410, 654)
    ui.chart_side.add_theme_constant_override("separation", 6)
    ui.chart_side.visible = false
    root.add_child(ui.chart_side)
    ui.chart_side.add_child(caps("What it does"))
    var ff := PanelContainer.new()
    ff.add_theme_stylebox_override("panel", flat("#0c0c10", LINE, 3, 2))
    ui.chart_side.add_child(ff)
    ui.chart_fly = TextureRect.new()
    ui.chart_fly.expand_mode = TextureRect.EXPAND_IGNORE_SIZE
    ui.chart_fly.stretch_mode = TextureRect.STRETCH_KEEP_ASPECT_COVERED
    ui.chart_fly.custom_minimum_size = Vector2(406, 270)
    ff.add_child(ui.chart_fly)
    ui.chart_side.add_child(spacer(6))
    ui.chart_side.add_child(caps("Its brain"))
    var bf := PanelContainer.new()
    bf.add_theme_stylebox_override("panel", flat("#050507", LINE, 3, 2))
    bf.size_flags_vertical = Control.SIZE_EXPAND_FILL
    ui.chart_side.add_child(bf)
    ui.chart_brain = TextureRect.new()
    ui.chart_brain.expand_mode = TextureRect.EXPAND_IGNORE_SIZE
    ui.chart_brain.stretch_mode = TextureRect.STRETCH_KEEP_ASPECT_COVERED
    bf.add_child(ui.chart_brain)
    ui.big_legend = rich(11)
    ui.big_legend.position = Vector2(290, 150)
    ui.big_legend.size = Vector2(900, 40)
    ui.big_legend.visible = false
    var regions_txt := ""
    for k in [0, 1, 2, 3, 5]:
        regions_txt += "[color=%s]●[/color] %s    " % [REGION_COL[k], REGION_NAME[k]]
    ui.big_legend.text = regions_txt + "\n[color=#ff3df2]●[/color] pleasure    [color=#ff2e63]●[/color] pain    [color=#ff8c1a]●[/color] senses    [color=#2ee86b]●[/color] memory    [color=#ffd60a]●[/color] decisions   (when firing)"
    root.add_child(ui.big_legend)
    # the neuron inspector: who it is, what it does now, who it talks to
    ui.inspector = PanelContainer.new()
    ui.inspector.add_theme_stylebox_override("panel", flat("#0c0c10ee", LINE, 3, 12))
    ui.inspector.position = Vector2(880, 102)
    ui.inspector.custom_minimum_size = Vector2(320, 0)
    ui.inspector.visible = false
    root.add_child(ui.inspector)
    var ibox := VBoxContainer.new()
    ibox.add_theme_constant_override("separation", 6)
    ui.inspector.add_child(ibox)
    ui.neuron = rich(11)
    ui.neuron.custom_minimum_size = Vector2(296, 0)
    ibox.add_child(ui.neuron)
    var irow := HBoxContainer.new()
    ui.lesion_btn = button("silence this neuron", func(): send({"cmd": "lesion", "i": sel_neuron}))
    ui.lesion_btn.size_flags_horizontal = Control.SIZE_EXPAND_FILL
    irow.add_child(ui.lesion_btn)
    ui.pin_btn = button("record", func(): send({"cmd": "pin", "i": sel_neuron}))
    irow.add_child(ui.pin_btn)
    irow.add_child(button("close", func(): close_neuron()))
    ibox.add_child(irow)
    # electrodes: live firing traces of pinned neurons and a raster of the last one's cell type
    ui.rec = PanelContainer.new()
    ui.rec.add_theme_stylebox_override("panel", flat("#0c0c10ee", LINE, 3, 10))
    ui.rec.position = Vector2(604, 520)
    ui.rec.custom_minimum_size = Vector2(596, 0)
    ui.rec.visible = false
    root.add_child(ui.rec)
    var rv := VBoxContainer.new()
    rv.add_theme_constant_override("separation", 4)
    ui.rec.add_child(rv)
    var rhead := HBoxContainer.new()
    rhead.add_child(caps("Electrodes   (last 10 s)"))
    var rgap := Control.new()
    rgap.size_flags_horizontal = Control.SIZE_EXPAND_FILL
    rhead.add_child(rgap)
    rhead.add_child(button("save CSV", func(): send({"cmd": "export"})))
    rv.add_child(rhead)
    ui.traces = Control.new()
    ui.traces.custom_minimum_size = Vector2(572, 104)
    rv.add_child(ui.traces)
    ui.raster_lbl = label("", DIM, 10)
    rv.add_child(ui.raster_lbl)
    ui.raster = TextureRect.new()
    ui.raster.custom_minimum_size = Vector2(572, 48)
    ui.raster.expand_mode = TextureRect.EXPAND_IGNORE_SIZE
    ui.raster.stretch_mode = TextureRect.STRETCH_SCALE
    ui.raster.texture_filter = CanvasItem.TEXTURE_FILTER_NEAREST
    rv.add_child(ui.raster)
    ui.fly_frame = PanelContainer.new()
    ui.fly_frame.add_theme_stylebox_override("panel", flat("#0c0c10", LINE, 3, 2))
    ui.fly_frame.position = Vector2(288, 540)
    ui.fly_frame.size = Vector2(304, 204)
    ui.fly_frame.visible = false
    root.add_child(ui.fly_frame)
    ui.fly_view = TextureRect.new()
    ui.fly_view.expand_mode = TextureRect.EXPAND_IGNORE_SIZE
    ui.fly_view.stretch_mode = TextureRect.STRETCH_KEEP_ASPECT_COVERED
    ui.fly_view.custom_minimum_size = Vector2(300, 200)
    ui.fly_frame.add_child(ui.fly_view)
    var legend := rich(11)
    legend.text = "[color=#ff3df2]●[/color] pleasure   [color=#ff2e63]●[/color] pain   [color=#ff8c1a]●[/color] senses   [color=#2ee86b]●[/color] memory   [color=#ffd60a]●[/color] decisions"
    rbox.add_child(legend)
    ui.small_legend = legend
    rbox.add_child(spacer(8))
    rbox.add_child(caps("Commands to its body"))
    ui.cmds = rich(11)
    rbox.add_child(ui.cmds)
    rbox.add_child(spacer(8))
    var rpages := tabbed(rbox, ["Missions", "Learned", "Events"])
    ui.missions = rich(12)
    rpages[0].add_child(ui.missions)
    ui.memory = rich(12)
    rpages[1].add_child(ui.memory)
    ui.log = rich(11)
    ui.log.add_theme_color_override("default_color", Color("#a4a4ac"))
    rpages[2].add_child(ui.log)
    # bottom: five quiet meters and one line of explanation
    var bottom := glass_panel()
    ui.bottom = bottom
    bottom.position = Vector2(274, 760)
    bottom.size = Vector2(942, 116)
    root.add_child(bottom)
    var bbox := VBoxContainer.new()
    bbox.add_theme_constant_override("separation", 8)
    bottom.add_child(bbox)
    var meters := HBoxContainer.new()
    meters.add_theme_constant_override("separation", 22)
    bbox.add_child(meters)
    for mt in [["Eat", "eat"], ["Run", "run"], ["Pleasure", "joy"], ["Pain", "hurt"], ["Frustration", "frus"], ["Hunger", "hunger"], ["Sleep need", "sleep"]]:
        var col := VBoxContainer.new()
        col.size_flags_horizontal = Control.SIZE_EXPAND_FILL
        col.add_theme_constant_override("separation", 4)
        var row := HBoxContainer.new()
        row.add_child(caps(mt[0]))
        var gap := Control.new()
        gap.size_flags_horizontal = Control.SIZE_EXPAND_FILL
        row.add_child(gap)
        var val := label("", INK, 12)
        row.add_child(val)
        col.add_child(row)
        var b := meter()
        col.add_child(b)
        meters.add_child(col)
        ui["bar_" + mt[1]] = b
        ui["val_" + mt[1]] = val
    ui.why = rich(13)
    ui.why.add_theme_color_override("default_color", Color("#c4c4ca"))
    bbox.add_child(ui.why)
    # what its eyes see (I): the two pictures sent to its optic lobes, in grey like the brain gets them
    ui.eyes_frame = glass_panel()
    ui.eyes_frame.add_theme_stylebox_override("panel", flat("#0c0c10f2", LINE, 4, 10))
    ui.eyes_frame.position = Vector2(274, 520)
    ui.eyes_frame.visible = false
    root.add_child(ui.eyes_frame)
    var ev := VBoxContainer.new()
    ev.add_theme_constant_override("separation", 6)
    ui.eyes_frame.add_child(ev)
    ev.add_child(caps("What its eyes see"))
    var eh := HBoxContainer.new()
    ev.add_child(eh)
    var grey := ShaderMaterial.new()
    grey.shader = Shader.new()
    grey.shader.code = "shader_type canvas_item; void fragment() { float l = dot(texture(TEXTURE, UV).rgb, vec3(0.299, 0.587, 0.114)); COLOR = vec4(vec3(l), 1.0); }"
    ui.pov_view.material = grey
    ui.eye_views = []
    for k in 2:
        var t := TextureRect.new()
        t.expand_mode = TextureRect.EXPAND_IGNORE_SIZE
        t.custom_minimum_size = Vector2(160, 160)
        t.texture_filter = CanvasItem.TEXTURE_FILTER_NEAREST
        t.material = grey
        eh.add_child(t)
        ui.eye_views.append(t)
    ui.eyes_btn = button("close its eyes", func(): send({"cmd": "vision"}))
    ev.add_child(ui.eyes_btn)
    # centre: status and a quiet mission notice
    ui.status = label("waking the brain", DIM, 16)
    ui.status.horizontal_alignment = HORIZONTAL_ALIGNMENT_CENTER
    ui.status.position = Vector2(500, 420)
    ui.status.size = Vector2(600, 30)
    root.add_child(ui.status)
    ui.banner = label("", "#ffffff", 18)
    ui.banner.add_theme_constant_override("outline_size", 6)    # readable on the bright first-person sky too
    ui.banner.add_theme_color_override("font_outline_color", Color("#000000"))
    ui.banner.horizontal_alignment = HORIZONTAL_ALIGNMENT_CENTER
    ui.banner.position = Vector2(400, 100)
    ui.banner.size = Vector2(800, 30)
    ui.banner.modulate.a = 0.0
    root.add_child(ui.banner)
    ui.sparks = CPUParticles2D.new()
    ui.sparks.position = Vector2(800, 116)
    ui.sparks.emitting = false
    ui.sparks.one_shot = true
    ui.sparks.amount = 70
    ui.sparks.explosiveness = 0.9
    ui.sparks.lifetime = 1.6
    ui.sparks.emission_shape = CPUParticles2D.EMISSION_SHAPE_RECTANGLE
    ui.sparks.emission_rect_extents = Vector2(260, 4)
    ui.sparks.direction = Vector2(0, -1)
    ui.sparks.spread = 40
    ui.sparks.initial_velocity_min = 30
    ui.sparks.initial_velocity_max = 90
    ui.sparks.gravity = Vector2(0, -10)
    ui.sparks.scale_amount_min = 1.5
    ui.sparks.scale_amount_max = 2.5
    var fadeout := Gradient.new()
    fadeout.colors = PackedColorArray([Color(1, 1, 1, 0.9), Color(1, 1, 1, 0.0)])
    ui.sparks.color_ramp = fadeout
    root.add_child(ui.sparks)


# ------------------------------------------------------------------ chart mode (C)
func toggle_charts() -> void:
    var on: bool = not ui.charts_panel.visible
    if on and brain_mode:
        toggle_brain_mode()
    ui.charts_panel.visible = on
    ui.chart_side.visible = on
    ui.chart_bg.visible = on
    ui.banner.visible = not on                         # the mission banner would sit on the chart titles
    ui.left.visible = not on
    ui.right.visible = not on
    ui.charts.queue_redraw()


func chart_text(c: Control, pos: Vector2, text: String, color := DIM, size := 11, right := false) -> void:
    var f := ThemeDB.fallback_font
    if right:
        pos.x -= f.get_string_size(text, HORIZONTAL_ALIGNMENT_LEFT, -1, size).x
    c.draw_string(f, pos, text, HORIZONTAL_ALIGNMENT_LEFT, -1, size, Color(color))


func sparkline(c: Control, r: Rect2, h: Array, keep: int, top: float, color: Color) -> void:
    # one row of a small multiple: oldest on the left, newest at the right edge; a shared scale 0..top
    c.draw_line(Vector2(r.position.x, r.end.y), Vector2(r.end.x, r.end.y), Color(LINE), 1.0)
    if h.size() < 2:
        return
    var pts := PackedVector2Array()
    var dx := r.size.x / float(keep - 1)
    var x0 := r.end.x - dx * (h.size() - 1)
    for k in range(h.size()):
        var v := clampf(float(h[k]) / top, 0.0, 1.0)
        pts.append(Vector2(x0 + dx * k, r.end.y - v * r.size.y))
    c.draw_polyline(pts, color, 2.0, true)


func draw_charts() -> void:
    var c: Control = ui.charts
    if cmd_hist.is_empty():
        chart_text(c, Vector2(0, 20), "waiting for the brain...")
        return
    var w := c.size.x
    var half := (w - 28) / 2.0
    var col2 := half + 28
    # top left: commands to its body, last 10 s, one shared Hz scale
    chart_text(c, Vector2(0, 12), "COMMANDS TO ITS BODY   last 10 s, 0-%d Hz" % int(CMD_MAX))
    var rh := 26.0
    for k in range(cmd_hist.size()):
        var y := 26 + k * rh
        var now := float(cmd_hist[k][-1]) if cmd_hist[k].size() > 0 else 0.0
        chart_text(c, Vector2(0, y + 15), cmd_names[k], INK if now > 0 else DIM)
        sparkline(c, Rect2(150, y, half - 210, rh - 6), cmd_hist[k], CMD_N, CMD_MAX, Color(CAT[12]))
        chart_text(c, Vector2(half, y + 15), "%d Hz" % int(now), INK if now > 0 else DIM, 11, true)
    # top right: feelings, last 60 s, one shared 0-100% scale
    chart_text(c, Vector2(col2, 12), "FEELINGS   last 60 s, 0-100%")
    var fh := 36.0
    for k in range(FEEL.size()):
        var y := 26 + k * fh
        var now := float(feel_hist[k][-1]) if feel_hist[k].size() > 0 else 0.0
        chart_text(c, Vector2(col2, y + 20), FEEL[k][0], INK)
        sparkline(c, Rect2(col2 + 90, y, half - 150, fh - 8), feel_hist[k], FEEL_N, 1.0, Color(FEEL[k][2]))
        chart_text(c, Vector2(w, y + 20), "%d%%" % int(round(now * 100)), INK, 11, true)
    # bottom left: share of each region's cells firing (smoothed), scale fits the busiest region
    var by := 230.0
    var top := 0.01
    for r in range(region_rate.size()):
        top = maxf(top, region_rate[r])
    chart_text(c, Vector2(0, by), "REGIONS FIRING   share of each region's cells, 0-%.1f%%" % (top * 100))
    var bh := 16.0
    var row := 0
    for r in range(region_rate.size()):
        if region_size[r] == 0:
            continue
        var y := by + 12 + row * bh
        chart_text(c, Vector2(0, y + 11), REGION_NAME[r], INK)
        var bw := (half - 210) * region_rate[r] / top
        c.draw_rect(Rect2(150, y + 3, half - 210, bh - 6), Color("#ffffff0a"))
        if bw >= 1.0:
            c.draw_rect(Rect2(150, y + 3, bw, bh - 6), Color(REGION_COL[r]))
        chart_text(c, Vector2(half, y + 11), "%.2f%%" % (region_rate[r] * 100), INK, 11, true)
        row += 1
    # under the regions: what it senses, last 10 s, one shared Hz scale
    var sy := by + 12 + row * bh + 18
    chart_text(c, Vector2(0, sy), "SENSES   receptor firing, last 10 s, 0-%d Hz" % int(SENSE_MAX))
    var sh := minf(22.0, (c.size.y - sy - 12) / maxf(1.0, sense_names.size()))
    for k in range(sense_names.size()):
        var y := sy + 8 + k * sh
        var now := float(sense_hist[k][-1]) if sense_hist[k].size() > 0 else 0.0
        chart_text(c, Vector2(0, y + sh - 6), sense_names[k], INK if now > 0 else DIM)
        sparkline(c, Rect2(150, y + 2, half - 210, sh - 6), sense_hist[k], CMD_N, SENSE_MAX, Color(CAT[6]))
        chart_text(c, Vector2(half, y + sh - 6), "%d Hz" % int(now), INK if now > 0 else DIM, 11, true)
    # bottom right: whole-brain raster, last 10 s; rows = every neuron, grouped by region; newest on the right
    chart_text(c, Vector2(col2, by), "WHOLE BRAIN   all 138,639 neurons by region, last 10 s")
    var rr := Rect2(col2, by + 12, half, c.size.y - by - 14)
    c.draw_rect(rr, Color("#ffffff06"))
    var split := float(raster_col) / CMD_N                    # ring buffer: oldest column first
    var sw := rr.size.x * (1.0 - split)
    c.draw_texture_rect_region(raster_tex, Rect2(rr.position, Vector2(sw, rr.size.y)),
        Rect2(raster_col, 0, CMD_N - raster_col, RASTER_ROWS))
    if raster_col > 0:
        c.draw_texture_rect_region(raster_tex, Rect2(rr.position + Vector2(sw, 0), Vector2(rr.size.x - sw, rr.size.y)),
            Rect2(0, 0, raster_col, RASTER_ROWS))


func spacer(h: float) -> Control:
    var c := Control.new()
    c.custom_minimum_size = Vector2(0, h)
    return c


func pick_neuron(at: Vector2) -> void:
    # find the neuron under the mouse in the big brain view; firing neurons win over quiet ones
    var r: Rect2 = ui.big_brain.get_global_rect()
    var vs := Vector2(1280, 900)
    var sc := minf(r.size.x / vs.x, r.size.y / vs.y)
    var p := (at - r.position - (r.size - vs * sc) * 0.5) / sc
    if p.x < 0 or p.y < 0 or p.x > vs.x or p.y > vs.y:
        return
    var xf := brain_pivot.global_transform
    var best := -1
    var bd := 18.0 * 18.0
    for i in brain_glow.keys():
        var d := brain_cam.unproject_position(xf * brain_pos[i]).distance_squared_to(p)
        if d < bd:
            bd = d
            best = i
    if best < 0:
        bd = 8.0 * 8.0
        for i in range(brain_pos.size()):
            var d := brain_cam.unproject_position(xf * brain_pos[i]).distance_squared_to(p)
            if d < bd:
                bd = d
                best = i
    if best >= 0:
        if sel_neuron >= 0:
            brain_mm.set_instance_color(sel_neuron, brain_rest[sel_neuron])
        sel_neuron = best
        send({"cmd": "inspect", "i": best})


func show_neuron(m: Dictionary) -> void:
    if int(m["i"]) != sel_neuron:
        return
    var t := "[font_size=15][color=#ffffff]%s[/color][/font_size]\n" % m["label"]
    var where := [str(m["region"]).replace("_", " ")]
    if str(m["class"]) != "":
        where.append(str(m["class"]).replace("_", " "))
    if str(m["side"]) != "":
        where.append(str(m["side"]) + " side")
    t += "[color=%s]%s\nchemical: %s      FlyWire %s[/color]\n\n" % [DIM, "   ".join(where), m["nt"] if m["nt"] != "" else "unknown", m["id"]]
    t += ("[color=#ff5a4a]silenced by you[/color]\n\n" if m["silenced"] else "firing now: [color=#ffd60a]%d Hz[/color]\n\n" % int(m["rate"]))
    t += "[color=%s]STRONGEST INPUTS   (%d synapses in)[/color]\n" % [DIM, int(m["n_in"])]
    for row in m["in"]:
        t += "%s   [color=%s]%d syn, %s[/color]\n" % [row[0], DIM, int(row[1]), row[2]]
    t += "\n[color=%s]STRONGEST OUTPUTS   (%d synapses out)[/color]\n" % [DIM, int(m["n_out"])]
    for row in m["out"]:
        t += "%s   [color=%s]%d syn, %s[/color]\n" % [row[0], DIM, int(row[1]), row[2]]
    ui.neuron.text = t
    ui.lesion_btn.text = "restore this neuron" if m["silenced"] else "silence this neuron"
    ui.pin_btn.text = "stop recording" if m["pinned"] else "record"
    ui.inspector.visible = brain_mode
    ui.inspector.reset_size()


func update_recorder(m: Dictionary) -> void:
    var rec: Array = m["rec"]
    ui.rec.visible = brain_mode and rec.size() > 0
    var keep := {}
    for r in rec:
        var i := int(r[0])
        keep[i] = true
        if not rec_hist.has(i):
            rec_hist[i] = []
        rec_hist[i].append(float(r[2]))
        if rec_hist[i].size() > HIST_N:
            rec_hist[i].pop_front()
    for i in rec_hist.keys():
        if not keep.has(i):
            rec_hist.erase(i)
    for c in ui.traces.get_children():
        c.queue_free()
    if rec.is_empty():
        return
    var w := 572.0
    var lane := 104.0 / rec.size()
    for k in range(rec.size()):
        var h: Array = rec_hist[int(rec[k][0])]
        var top := 50.0
        for x in h:
            top = maxf(top, x)
        var line := Line2D.new()
        line.width = 1.4
        line.default_color = Color(TRACE_COL[k % TRACE_COL.size()])
        for x in range(h.size()):
            line.add_point(Vector2(w - (h.size() - 1 - x) * w / (HIST_N - 1), lane * (k + 1) - 2.0 - h[x] / top * (lane - 14.0)))
        ui.traces.add_child(line)
        var name_l := label("%s   %d Hz" % [rec[k][1], int(rec[k][2])], TRACE_COL[k % TRACE_COL.size()], 10)
        name_l.position = Vector2(0, lane * k - 2.0)
        ui.traces.add_child(name_l)
    var ras: Dictionary = m["raster"]
    if ras.is_empty():
        return
    if ras["type"] != raster_type:
        raster_type = ras["type"]
        raster_hist.clear()
    raster_hist.append(ras["spk"])
    if raster_hist.size() > HIST_N:
        raster_hist.pop_front()
    var rows: int = String(ras["spk"]).length()
    ui.raster_lbl.text = "raster: %d of the %d %s cells, one row each, a dot per 50 ms with spikes" % [rows, int(ras["n"]), raster_type]
    var img := Image.create(HIST_N, max(rows, 1), false, Image.FORMAT_RGBA8)
    img.fill(Color("#0c0c10"))
    var x0 := HIST_N - raster_hist.size()
    for x in range(raster_hist.size()):
        var s: String = raster_hist[x]
        for y in range(min(rows, s.length())):
            if s[y] == "1":
                img.set_pixel(x0 + x, y, Color(1, 1, 1))
    ui.raster.texture = ImageTexture.create_from_image(img)


func close_neuron() -> void:
    ui.inspector.visible = false
    if sel_neuron >= 0:
        brain_mm.set_instance_color(sel_neuron, brain_rest[sel_neuron])
    sel_neuron = -1


func build_stim(groups: Array, drugs: Array, lesions: Array) -> void:
    var sb: VBoxContainer = ui.sbox
    sb.add_child(caps("Drugs"))
    for d in drugs:
        var key: String = d[0]
        var b := button(d[1], func(): send({"cmd": "drug", "name": key}))
        sb.add_child(b)
        var what := label(d[2], DIM, 10)
        what.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
        what.custom_minimum_size.x = 200
        sb.add_child(what)
        drug_buttons[key] = b
    sb.add_child(spacer(8))
    sb.add_child(caps("Lesions"))
    for l in lesions:
        var key: String = l[0]
        var b := button(l[1], func(): send({"cmd": "lesion_region", "name": key}))
        sb.add_child(b)
        lesion_buttons[key] = b
    sb.add_child(spacer(8))
    sb.add_child(caps("Stimulate its brain"))
    sb.add_child(label("Switch real neuron groups on, or silence\nthem, and watch what spreads and what\nthe fly does. This is optogenetics.", DIM, 11))
    var section := ""
    for grp in groups:
        var key: String = grp[0]
        if grp[2] != section:
            section = grp[2]
            sb.add_child(spacer(6))
            sb.add_child(caps(section))
        var name_l := label(grp[1], INK, 12)
        name_l.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
        name_l.custom_minimum_size.x = 200
        sb.add_child(name_l)
        var row := HBoxContainer.new()
        var on_b := button("activate", func(): send({"cmd": "stim", "name": key, "mode": "on"}))
        var off_b := button("silence", func(): send({"cmd": "stim", "name": key, "mode": "silenced"}))
        on_b.size_flags_horizontal = Control.SIZE_EXPAND_FILL
        off_b.size_flags_horizontal = Control.SIZE_EXPAND_FILL
        row.add_child(on_b)
        row.add_child(off_b)
        sb.add_child(row)
        stim_buttons[key] = [on_b, off_b]


func toggle_brain_mode() -> void:
    if not brain_mode and ui.charts_panel.visible:
        toggle_charts()
    brain_mode = not brain_mode
    ui.big_brain.visible = brain_mode
    ui.big_legend.visible = brain_mode
    ui.fly_frame.visible = brain_mode
    if not brain_mode:
        close_neuron()
    ui.lbox.visible = not brain_mode
    ui.sbox.visible = brain_mode
    ui.brain_view.visible = not brain_mode          # the big brain replaces the small one
    ui.small_legend.visible = not brain_mode


func set_view(v: String) -> void:
    # one view at a time; the key or tab of the view you're already in goes back to the fly
    if v == view and v != "fly":
        v = "fly"
    if pov != (v == "eyes"):
        toggle_pov()
    if free_cam != (v == "free"):
        toggle_free_cam()
    if brain_mode != (v == "brain"):
        toggle_brain_mode()
    if ui.charts_panel.visible != (v == "charts"):
        toggle_charts()
    follow = v != "room"
    view = v
    for k in view_tabs.keys():
        set_active(view_tabs[k], k == v)
    for row in VIEWS:
        if row[0] == v:
            ui.hint.text = row[2]
    show_panels()


func show_panels() -> void:
    # H hides the panels to see the 3D scene whole; chart mode has its own layout
    ui.left.visible = not panels_hidden and view != "charts"
    ui.right.visible = not panels_hidden and view != "charts"
    ui.bottom.visible = not panels_hidden


func tabbed(parent: VBoxContainer, names: Array) -> Array:
    # a row of tabs over pages, one page showing at a time; returns the pages to fill
    var row := HBoxContainer.new()
    row.add_theme_constant_override("separation", 4)
    parent.add_child(row)
    var pages := []
    var tabs := []
    var pick := func(k: int) -> void:
        for j in pages.size():
            pages[j].visible = j == k
            set_active(tabs[j], j == k)
    for k in names.size():
        var t := button(names[k], pick.bind(k))
        t.alignment = HORIZONTAL_ALIGNMENT_CENTER
        t.size_flags_horizontal = Control.SIZE_EXPAND_FILL
        row.add_child(t)
        tabs.append(t)
    parent.add_child(spacer(6))
    for k in names.size():
        var page := VBoxContainer.new()
        page.add_theme_constant_override("separation", 4)
        parent.add_child(page)
        pages.append(page)
    pick.call(0)
    return pages


func set_active(b: Button, active: bool) -> void:
    b.add_theme_stylebox_override("normal", flat("#f2f2f4" if active else "#00000000", "#ffffff" if active else LINE, 3, 7))
    b.add_theme_color_override("font_color", Color("#0b0b0e" if active else INK))


func toggle_pov() -> void:
    # what it sees: the lit lab its eyes get, in grey (brightness is all its eyes send the brain), without its own body
    pov = not pov
    if pov:
        free_cam = false
        if brain_mode:
            toggle_brain_mode()
        if ui.charts_panel.visible:
            toggle_charts()
    pov_vp.size = Vector2i(get_viewport().get_visible_rect().size) - Vector2i(0, TOP_BAR)   # the same shape as where it is shown
    pov_vp.render_target_update_mode = SubViewport.UPDATE_ALWAYS if pov else SubViewport.UPDATE_DISABLED
    ui.pov_view.visible = pov


func toggle_free_cam() -> void:
    if pov:
        toggle_pov()
    free_cam = not free_cam
    if free_cam:                     # start from where the camera is now
        look_yaw = cam.rotation.y
        look_pitch = clampf(cam.rotation.x, -0.45, 0.0)   # level out to a comfortable view
        cam.position.y = clampf(cam.position.y, 1.5, 6.0)


func pick_tool(kind: String) -> void:
    tool = "" if tool == kind else kind
    for k in tool_buttons.keys():
        tool_buttons[k].add_theme_stylebox_override("normal", flat("#ffffff24" if k == tool else "#00000000", "#ffffff80" if k == tool else LINE, 3, 7))


func celebrate(title: String) -> void:
    ui.banner.text = "mission complete  —  " + title
    ui.banner.modulate.a = 1.0
    ui.sparks.restart()
    ui.sparks.emitting = true
    var tw := create_tween()
    tw.tween_interval(2.5)
    tw.tween_property(ui.banner, "modulate:a", 0.0, 1.2)


func update_ui(m: Dictionary) -> void:
    ui.score.text = "%d" % int(m["score"])
    var slow := float(m["slow"])
    var hh := float(m["clock"])
    ui.clock.text = "day %d  %02d:%02d %s   ·   " % [int(m["day"]), int(hh), int(fmod(hh, 1.0) * 60.0), "night" if m["night"] else "day"] + "%.1f s   ·   %s   ·   %d firing   ·   %s" % [float(m["t"]), "real time" if slow < 1.15 else "%.1fx slower" % slow, int(m["firing"]), str(m["speed"])]
    var eat := float(m["eat"])
    var run := float(m["run"])
    ui.bar_eat.value = clampf(eat / 1.5, 0, 100)
    ui.val_eat.text = ("yes  " if eat >= 20 else "") + "%d Hz" % int(eat)
    ui.bar_run.value = clampf(run / 2.0, 0, 100)
    ui.val_run.text = ("yes  " if run >= 60 else "") + "%d Hz" % int(run)
    var cm := ""
    for c in m["cmds"]:
        var hz := int(c[1])
        cm += "[color=%s]%4d Hz[/color]   %s\n" % ["#ffd60a" if hz >= 30 else ("#e9e9ec" if hz > 0 else "#5c5c64"), hz, c[0]]
    ui.cmds.text = cm
    for k in ["joy", "hurt", "frus", "hunger", "sleep"]:
        ui["bar_" + k].value = float(m[k]) * 100.0
        ui["val_" + k].text = "%d%%" % int(float(m[k]) * 100.0)
    ui.why.text = str(m["why"])
    var ms := ""
    for row in m["missions"]:
        var done: bool = row[4]
        if done:
            ms += "[color=#ffffff]●  %s[/color]   [color=%s]%d[/color]\n" % [row[1], DIM, int(row[3])]
        else:
            ms += "[color=%s]○  %s   %d[/color]\n[color=#5c5c64]    %s[/color]\n" % [DIM, row[1], int(row[3]), row[2]]
    ui.missions.text = ms
    var mem := ""
    for odor in [["fruity", "fruity"], ["musty", "musty"], ["vinegar", "vinegar"], ["cva", "male cVA"]]:
        var v := float(m["values"].get(odor[0], 0.0))
        var meaning := "means food" if v >= 0.12 else ("means pain" if v <= -0.12 else "nothing yet")
        mem += "%s smell   [color=%s]%+d%%  %s[/color]\n" % [odor[1], "#ffffff" if absf(v) >= 0.12 else DIM, int(v * 100), meaning]
    mem += "[color=%s]CO2 and mould (geosmin) are hard-wired: they never reach its mushroom body[/color]\n" % DIM
    var teach: Array = m["teach"]
    mem += "[color=%s]teaching: %s[/color]" % [DIM, "reward dopamine" if teach[0] > 0 else ("punishment dopamine" if teach[1] > 0 else "none")]
    ui.memory.text = mem
    ui.log.text = "\n".join(m["log"])
    for k in drug_buttons.keys():
        set_active(drug_buttons[k], m["drugs"].get(k, false))
    for k in lesion_buttons.keys():
        set_active(lesion_buttons[k], m["lesions"].get(k, false))
    update_recorder(m)
    var stims: Dictionary = m["stims"]
    for k in stim_buttons.keys():
        set_active(stim_buttons[k][0], stims.get(k, "off") == "on")
        set_active(stim_buttons[k][1], stims.get(k, "off") == "silenced")


# ------------------------------------------------------------------ automated screenshot test
func run_test(delta: float) -> void:
    test_t += delta
    if "brainclip" in OS.get_cmdline_user_args():   # frames of the brain alone: sugar, then bitter, then a looming threat
        var seq := [[1.0, ""], [1.5, "sugar_n"], [5.0, "sugar_n"], [5.0, "bitter_n"], [8.5, "bitter_n"], [8.5, "loom_n"], [12.0, "loom_n"]]
        for s in seq:
            if test_t - delta < s[0] and test_t >= s[0]:
                if s[1] == "":
                    set_view("brain")
                else:
                    send({"cmd": "stim", "name": s[1], "mode": "on"})   # a second "on" turns it off
        var f := int((test_t - 1.2) / 0.1)
        if test_t >= 1.2 and f != int((test_t - delta - 1.2) / 0.1) and test_shots.size() > 0:
            ui.big_brain.texture.get_image().save_png("%s/f%03d.png" % [test_shots[0], f])
        if test_t >= 13.0:
            get_tree().quit()
        return
    if "flyclip" in OS.get_cmdline_user_args():     # close-up frames of the fly walking to sugar, eating, then escaping
        cam_dist = 7.0
        cam_pitch = 0.35
        cam_yaw += delta * 0.15                     # a slow orbit, to see the legs from every side
        if test_t - delta < 0.5 and test_t >= 0.5:
            send({"cmd": "place", "kind": "sugar", "x": int(st["fly"][0]) + 4, "y": int(st["fly"][1])})
        if test_t - delta < 7.0 and test_t >= 7.0:
            send({"cmd": "action", "name": "scare"})
        var f := int((test_t - 0.5) / 0.05)
        if test_t >= 0.5 and f != int((test_t - delta - 0.5) / 0.05) and test_shots.size() > 0:
            get_viewport().get_texture().get_image().save_png("%s/f%03d.png" % [test_shots[0], f])
        if test_t >= 10.0:
            get_tree().quit()
        return
    if "chartclip" in OS.get_cmdline_user_args():   # frames of chart mode: sugar, then a scare, then the male
        if test_t - delta < 0.5 and test_t >= 0.5:
            set_view("charts")
        for s in [[1.5, "sugar"], [6.5, "scare"], [9.0, "male"]]:
            if test_t - delta < s[0] and test_t >= s[0]:
                send({"cmd": "action", "name": s[1]})
        var f := int((test_t - 1.0) / 0.1)
        if test_t >= 1.0 and f != int((test_t - delta - 1.0) / 0.1) and test_shots.size() > 0:
            get_viewport().get_texture().get_image().save_png("%s/c%03d.png" % [test_shots[0], f])
        if test_t >= 14.0:
            get_tree().quit()
        return
    if "eyesbrain" in OS.get_cmdline_user_args():       # Brain mode with its eyes open: a male walks around it
        if test_t - delta < 0.5 and test_t >= 0.5:
            set_view("brain")
            ui.eyes_frame.visible = true
            send({"cmd": "action", "name": "male"})
        if test_t - delta < 7.0 and test_t >= 7.0 and test_shots.size() > 0:
            get_viewport().get_texture().get_image().save_png(test_shots[0])
        if test_t >= 7.5:
            get_tree().quit()
        return
    if "brainmode" in OS.get_cmdline_user_args():
        if test_t - delta < 1.0 and test_t >= 1.0:
            set_view("brain")
            send({"cmd": "stim", "name": "sugar_n", "mode": "on"})
            send({"cmd": "stim", "name": "heat_n", "mode": "on"})
            send({"cmd": "stim", "name": "mdn", "mode": "on"})
        if test_t - delta < 1.45 and test_t >= 1.45 and test_shots.size() > 2:   # whole brain, before the inspector opens
            get_viewport().get_texture().get_image().save_png(test_shots[2])
        if test_t - delta < 1.5 and test_t >= 1.5:
            pick_neuron(ui.big_brain.get_global_rect().get_center() + Vector2(0, 60))
        if test_t - delta < 1.8 and test_t >= 1.8 and sel_neuron >= 0:
            send({"cmd": "pin", "i": sel_neuron})
            send({"cmd": "drug", "name": "octopamine"})
            send({"cmd": "lesion_region", "name": "mb"})
        if test_t - delta < 4.0 and test_t >= 4.0 and test_shots.size() > 0:
            get_viewport().get_texture().get_image().save_png(test_shots[0])
            send({"cmd": "stim", "name": "gf", "mode": "on"})
        if test_t - delta < 5.2 and test_t >= 5.2 and test_shots.size() > 1:
            get_viewport().get_texture().get_image().save_png(test_shots[1])
        if test_t >= 5.5:
            get_tree().quit()
        return
    if "freecam" in OS.get_cmdline_user_args():       # free camera: press C, hold W for 2 s, screenshot
        var key := InputEventKey.new()
        key.keycode = KEY_W
        if test_t - delta < 1.0 and test_t >= 1.0:
            set_view("free")
            key.pressed = true
            Input.parse_input_event(key)
        if test_t - delta < 3.0 and test_t >= 3.0:
            key.pressed = false
            Input.parse_input_event(key)
            print("free camera moved to ", cam.position)
        if test_t >= 3.5:
            if test_shots.size() > 0:
                get_viewport().get_texture().get_image().save_png(test_shots[0])
            get_tree().quit()
        return
    if "pov" in OS.get_cmdline_user_args() and test_t - delta < 0.3 and test_t >= 0.3:
        set_view("eyes")
    if "eyes" in OS.get_cmdline_user_args() and test_t - delta < 0.3 and test_t >= 0.3:
        ui.eyes_frame.visible = true
    if "roomclip" in OS.get_cmdline_user_args():       # orbit the whole room, frames 0.1 s apart: check for flicker
        follow = false
        cam_yaw += delta * 0.25
        var rf := int(test_t / 0.1)
        if test_t > 2.0 and rf != int((test_t - delta) / 0.1) and test_shots.size() > 0:
            get_viewport().get_texture().get_image().save_png("%s/r%03d.png" % [test_shots[0], rf])
        if test_t >= 5.0:
            get_tree().quit()
        return
    if "overview" in OS.get_cmdline_user_args():       # the whole bedroom (F)
        follow = false
    if "zoomout" in OS.get_cmdline_user_args():        # the fly small on the floor, the room around it
        cam_dist = 260.0
        cam_pitch = 0.4
    if "close" in OS.get_cmdline_user_args():          # a low close-up on the fly, to see its legs and wings
        cam_dist = 6.0
        cam_pitch = 0.3
    var steps := [[1.0, {"cmd": "action", "name": "sugar"}], [9.0, {"cmd": "action", "name": "scare"}]]
    if "charts" in OS.get_cmdline_user_args() and test_t - delta < 0.5 and test_t >= 0.5:
        set_view("charts")
    if "male" in OS.get_cmdline_user_args() and test_t - delta < 1.5 and test_t >= 1.5:
        send({"cmd": "action", "name": "male"})
    if "heatlamp" in OS.get_cmdline_user_args() and test_t - delta < 1.5 and test_t >= 1.5 and not st.is_empty():
        send({"cmd": "place", "kind": "heat", "x": int(st["fly"][0]) + 3, "y": int(st["fly"][1]) - 2})
        send({"cmd": "place", "kind": "cold", "x": int(st["fly"][0]) - 4, "y": int(st["fly"][1]) + 2})
        send({"cmd": "place", "kind": "vinegar", "x": int(st["fly"][0]) - 2, "y": int(st["fly"][1]) - 3})
    for s in steps:
        if test_t - delta < s[0] and test_t >= s[0]:
            send(s[1])
    if test_t - delta < 7.0 and test_t >= 7.0 and test_shots.size() > 0:
        get_viewport().get_texture().get_image().save_png(test_shots[0])
        for k in eye_vps.size():
            eye_vps[k].get_texture().get_image().save_png(test_shots[0].replace(".png", "_eye%d.png" % k))
    if test_t - delta < 10.3 and test_t >= 10.3 and test_shots.size() > 1:
        get_viewport().get_texture().get_image().save_png(test_shots[1])
    if test_t >= 11.0:
        print("test done: brain ran %.1fx slower than real time, eyes %s" % [float(st["slow"]), str(st.get("vision"))])
        get_tree().quit()
