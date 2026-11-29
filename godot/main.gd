extends Node3D
# Fly Brain Lab 3D: the game client. The fly's world rules and its real brain run in Python
# (server.py); this draws the arena, the fly and the brain in 3D, and sends the player's actions.

const HOST := "127.0.0.1"
const PORT := 47800
const DIRS := [Vector2(1, 0), Vector2(1, 1), Vector2(0, 1), Vector2(-1, 1), Vector2(-1, 0), Vector2(-1, -1), Vector2(0, -1), Vector2(1, -1)]
const AREA := ["#ff5a5a", "#ffa040", "#ffe040", "#50ff8a", "#40f0ff", "#5aa0ff", "#c090ff"]
const CAT := {6: "#ff8c1a", 10: "#ff3df2", 11: "#ff2e63", 12: "#ffd60a", 13: "#2ee86b"}
const FOOD_COLOR := {"sugar": "#ff9a2e", "salt": "#f4f4ff", "bitter": "#d02cff", "water": "#3d8bff"}

var tcp := StreamPeerTCP.new()
var acc := ""
var connected := false
var retry := 0.0
var W := 52
var H := 24
var st := {}

var cam: Camera3D
var cam_yaw := 0.0
var cam_pitch := 0.95
var cam_dist := 26.0
var orbiting := false
var follow := true       # F toggles between following the fly and the whole arena
var arena: Node3D
var fly: Node3D
var parts := {}
var legs := []
var wings := []
var hop := 0.0
var walk_phase := 0.0
var last_fly := Vector2(-1, -1)
var nodes := {}          # "kind:x:y" -> Node3D for items, glass, rocks and smell clouds
var shadow_disc: MeshInstance3D
var bird: Node3D

var brain_mm: MultiMesh
var brain_pivot: Node3D
var brain_rest := PackedColorArray()
var brain_cat := PackedInt32Array()
var brain_glow := {}     # neuron index -> glow 0..1

var ui := {}
var tool := ""
var test_mode := false
var test_t := 0.0
var test_shots := []


func _ready() -> void:
    var args := OS.get_cmdline_user_args()
    test_mode = "test" in args
    for a in args:
        if a.begins_with("shot="):
            test_shots.append(a.substr(5))
    build_world()
    build_fly()
    build_threat()
    build_ui()
    tcp.connect_to_host(HOST, PORT)


# ------------------------------------------------------------------ network
func _process(delta: float) -> void:
    poll(delta)
    animate(delta)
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
            ui.status.text = "Waking the brain... (start it with:  python play3d.py)"


func send(d: Dictionary) -> void:
    if connected:
        tcp.put_data((JSON.stringify(d) + "\n").to_utf8_buffer())


# ------------------------------------------------------------------ world
func mat(color: String, emission := 0.0, alpha := 1.0, unshaded := false) -> StandardMaterial3D:
    var m := StandardMaterial3D.new()
    var c := Color(color)
    c.a = alpha
    m.albedo_color = c
    if alpha < 1.0:
        m.transparency = BaseMaterial3D.TRANSPARENCY_ALPHA
    if emission > 0.0:
        m.emission_enabled = true
        m.emission = Color(color)
        m.emission_energy_multiplier = emission
    if unshaded:
        m.shading_mode = BaseMaterial3D.SHADING_MODE_UNSHADED
    m.roughness = 0.6
    return m


func mesh_node(mesh: Mesh, m: Material) -> MeshInstance3D:
    var n := MeshInstance3D.new()
    n.mesh = mesh
    n.material_override = m
    return n


func sphere(r: float) -> SphereMesh:
    var s := SphereMesh.new()
    s.radius = r
    s.height = r * 2.0
    return s


func box(size: Vector3) -> BoxMesh:
    var b := BoxMesh.new()
    b.size = size
    return b


func cyl(r: float, h: float) -> CylinderMesh:
    var c := CylinderMesh.new()
    c.top_radius = r
    c.bottom_radius = r
    c.height = h
    return c


func cell_pos(x: float, y: float) -> Vector3:
    return Vector3(x - W / 2.0 + 0.5, 0.0, y - H / 2.0 + 0.5)


func build_world() -> void:
    var env := Environment.new()
    env.background_mode = Environment.BG_COLOR
    env.background_color = Color("#070b1c")
    env.ambient_light_source = Environment.AMBIENT_SOURCE_COLOR
    env.ambient_light_color = Color("#8a96d8")
    env.ambient_light_energy = 0.7
    env.glow_enabled = true
    var we := WorldEnvironment.new()
    we.environment = env
    add_child(we)
    var sun := DirectionalLight3D.new()
    sun.rotation_degrees = Vector3(-55, 35, 0)
    sun.light_energy = 1.1
    sun.shadow_enabled = true
    add_child(sun)
    cam = Camera3D.new()
    cam.fov = 50
    add_child(cam)
    cam.current = true
    arena = Node3D.new()
    add_child(arena)
    build_arena()


func build_arena() -> void:
    for c in arena.get_children():
        c.queue_free()
    var img := Image.create(2, 2, false, Image.FORMAT_RGB8)
    img.set_pixel(0, 0, Color("#16224a"))
    img.set_pixel(1, 1, Color("#16224a"))
    img.set_pixel(1, 0, Color("#101a3a"))
    img.set_pixel(0, 1, Color("#101a3a"))
    var floor_mat := StandardMaterial3D.new()
    floor_mat.albedo_texture = ImageTexture.create_from_image(img)
    floor_mat.texture_filter = BaseMaterial3D.TEXTURE_FILTER_NEAREST
    floor_mat.uv1_scale = Vector3(W / 2.0, H / 2.0, 1)
    var plane := PlaneMesh.new()
    plane.size = Vector2(W, H)
    arena.add_child(mesh_node(plane, floor_mat))
    var walls := [["#2ee86b", Vector3(W + 0.6, 0.5, 0.3), Vector3(0, 0.25, -H / 2.0 - 0.15)],
                  ["#ff3df2", Vector3(W + 0.6, 0.5, 0.3), Vector3(0, 0.25, H / 2.0 + 0.15)],
                  ["#00e5ff", Vector3(0.3, 0.5, H), Vector3(-W / 2.0 - 0.15, 0.25, 0)],
                  ["#ffd60a", Vector3(0.3, 0.5, H), Vector3(W / 2.0 + 0.15, 0.25, 0)]]
    for w in walls:
        var n := mesh_node(box(w[1]), mat(w[0], 1.5))
        n.position = w[2]
        arena.add_child(n)


func build_fly() -> void:
    fly = Node3D.new()
    fly.scale = Vector3.ONE * 1.4
    add_child(fly)
    var body := mesh_node(sphere(0.2), mat("#c97b2a"))
    body.scale = Vector3(1.3, 0.9, 1.0)
    body.position = Vector3(0, 0.3, 0)
    fly.add_child(body)
    parts.body = body
    var head := mesh_node(sphere(0.14), mat("#6a4420"))
    head.position = Vector3(0.32, 0.32, 0)
    fly.add_child(head)
    for side in [-1, 1]:
        var eye := mesh_node(sphere(0.09), mat("#ff2020", 1.2))
        eye.position = Vector3(0.36, 0.36, 0.1 * side)
        fly.add_child(eye)
    var stripes := [["#ffd60a", -0.22, 0.17], ["#2a1a00", -0.36, 0.155], ["#ffd60a", -0.48, 0.13], ["#2a1a00", -0.58, 0.09]]
    for s in stripes:
        var seg := mesh_node(sphere(s[2]), mat(s[0]))
        seg.position = Vector3(s[1], 0.29, 0)
        fly.add_child(seg)
    for side in [-1, 1]:
        var pivot := Node3D.new()
        pivot.position = Vector3(-0.05, 0.42, 0.08 * side)
        var wing := mesh_node(box(Vector3(0.6, 0.01, 0.22)), mat("#cfeeff", 0.3, 0.45))
        wing.position = Vector3(-0.28, 0, 0.1 * side)
        wing.rotation.y = 0.35 * side
        pivot.add_child(wing)
        fly.add_child(pivot)
        wings.append([pivot, side])
    var leg_x := [0.18, 0.0, -0.16]
    for i in range(3):
        for side in [-1, 1]:
            var pivot := Node3D.new()
            pivot.position = Vector3(leg_x[i], 0.24, 0.12 * side)
            var leg := mesh_node(cyl(0.018, 0.42), mat("#2a1d10"))
            leg.position = Vector3(0, -0.08, 0.16 * side)
            leg.rotation.x = -1.05 * side
            pivot.add_child(leg)
            fly.add_child(pivot)
            legs.append([pivot, side, i])
    var prob := mesh_node(cyl(0.025, 0.22), mat("#ff8c1a", 1.0))
    prob.position = Vector3(0.44, 0.2, 0)
    prob.rotation.z = 0.9
    prob.visible = false
    fly.add_child(prob)
    parts.prob = prob


func build_threat() -> void:
    shadow_disc = mesh_node(cyl(1.0, 0.02), mat("#000000", 0.0, 0.55))
    shadow_disc.visible = false
    add_child(shadow_disc)
    bird = Node3D.new()
    var b := mesh_node(sphere(0.6), mat("#120a2a", 0.4))
    b.scale = Vector3(1.6, 0.5, 1.0)
    bird.add_child(b)
    for side in [-1, 1]:
        var wing := mesh_node(box(Vector3(1.0, 0.06, 2.4)), mat("#1d1240", 0.4))
        wing.position = Vector3(-0.2, 0, 1.3 * side)
        wing.rotation.x = 0.2 * side
        bird.add_child(wing)
    bird.visible = false
    add_child(bird)


# ------------------------------------------------------------------ messages
func on_init(m: Dictionary) -> void:
    W = int(m["w"])
    H = int(m["h"])
    build_arena()
    build_brain(m["pos"], m["cat"])


func on_events(m: Dictionary) -> void:
    if "escape" in m["events"]:
        hop = 1.0
    for title in m["new_missions"]:
        celebrate(title)


func on_state(m: Dictionary) -> void:
    st = m
    sync_things(m)
    for i in m["lit"]:
        brain_glow[int(i)] = 1.0
    update_ui(m)


func sync_things(m: Dictionary) -> void:
    var want := {}
    for it in m["items"]:
        var key := "item:%d:%d:%s" % [int(it[0]), int(it[1]), it[2]]
        want[key] = it
    for g in m["glass"]:
        want["glass:%d:%d" % [int(g[0]), int(g[1])]] = g
    for r in m["rocks"]:
        want["rock:%d:%d" % [int(r[0]), int(r[1])]] = r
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
    if key.begins_with("glass:"):
        var g := mesh_node(box(Vector3(1.0, 1.1, 1.0)), mat("#7fe8ff", 0.4, 0.22))
        g.position.y = 0.55
        root.add_child(g)
    elif key.begins_with("rock:"):
        var r := mesh_node(sphere(0.55), mat("#7a82b8"))
        r.scale = Vector3(1.0, 0.75, 0.9)
        r.position.y = 0.35
        root.add_child(r)
    else:
        var kind: String = v[2]
        var n: MeshInstance3D
        if kind == "sugar":
            n = mesh_node(box(Vector3(0.5, 0.5, 0.5)), mat(FOOD_COLOR[kind], 0.8))
            n.position.y = 0.25
        elif kind == "salt":
            n = mesh_node(box(Vector3(0.4, 0.4, 0.4)), mat(FOOD_COLOR[kind], 0.4))
            n.position.y = 0.2
        elif kind == "bitter":
            n = mesh_node(sphere(0.3), mat(FOOD_COLOR[kind], 1.2))
            n.position.y = 0.25
        else:
            n = mesh_node(sphere(0.3), mat(FOOD_COLOR[kind], 0.6, 0.7))
            n.position.y = 0.25
        root.add_child(n)
        if kind == "sugar" or kind == "bitter":            # smell cloud
            var cloud := mesh_node(cyl(2.2, 0.02), mat("#2ee86b" if kind == "sugar" else "#c8b84a", 0.6, 0.07, true))
            cloud.position.y = 0.02
            root.add_child(cloud)
    return root


# ------------------------------------------------------------------ animation
func animate(delta: float) -> void:
    if not st.is_empty():
        var f: Array = st["fly"]
        var target := cell_pos(f[0], f[1])
        var dir: Vector2 = DIRS[int(st["heading"])]
        var yaw := -atan2(dir.y, dir.x)
        var moving := fly.position.distance_to(Vector3(target.x, fly.position.y, target.z)) > 0.03
        if Vector2(f[0], f[1]).distance_to(last_fly) > 3.0:
            hop = max(hop, 0.6)
        last_fly = Vector2(f[0], f[1])
        var p := fly.position.lerp(target, clampf(delta * 9.0, 0.0, 1.0))
        hop = max(0.0, hop - delta * 1.6)
        p.y = sin(hop * PI) * 2.2 if hop > 0.0 else 0.0
        fly.position = p
        fly.rotation.y = lerp_angle(fly.rotation.y, yaw, clampf(delta * 10.0, 0.0, 1.0))
        if moving:
            walk_phase += delta * 22.0
        for l in legs:
            var tri := 1.0 if (l[2] + (1 if l[1] > 0 else 0)) % 2 == 0 else -1.0
            l[0].rotation.y = sin(walk_phase) * 0.45 * tri if moving else 0.0
        var flutter: bool = float(st["shadow"]) >= 0.0 or int(st["escaped"]) > 0 or hop > 0.0
        for wg in wings:
            wg[0].rotation.x = (sin(Time.get_ticks_msec() * 0.06) * 0.6 * wg[1]) if flutter else 0.12 * wg[1]
        parts.prob.visible = st["eating"]
        if st["eating"]:
            parts.prob.scale.y = 1.0 + 0.3 * sin(Time.get_ticks_msec() * 0.02)
        var body_m: StandardMaterial3D = parts.body.material_override
        var joy := float(st["joy"])
        var hurt := float(st["hurt"])
        body_m.emission_enabled = true
        if st["eating"]:
            body_m.emission = Color("#ff8c1a")
        elif joy - hurt > 0.25:
            body_m.emission = Color("#ff3df2")
        elif hurt - joy > 0.25:
            body_m.emission = Color("#ff2e63")
        else:
            body_m.emission = Color("#000000")
        body_m.emission_energy_multiplier = 0.8
        var loom := float(st["shadow"])
        shadow_disc.visible = loom >= 0.0
        bird.visible = loom >= 0.0
        if loom >= 0.0:
            var r := 1.0 + 6.0 * loom
            shadow_disc.position = Vector3(fly.position.x, 0.03, fly.position.z)
            shadow_disc.scale = Vector3(r, 1, r)
            bird.position = Vector3(fly.position.x - 2.0 + 2.0 * loom, 9.0 - 7.0 * loom, fly.position.z)
    # camera: orbit (right-drag), zoom (wheel), follow the fly (F)
    var target_c := Vector3(fly.position.x, 0, fly.position.z) if follow else Vector3.ZERO
    var d := cam_dist * (0.4 if follow else 1.4)
    cam.position = target_c + Vector3(sin(cam_yaw) * cos(cam_pitch), sin(cam_pitch), cos(cam_yaw) * cos(cam_pitch)) * d
    cam.look_at(target_c, Vector3.UP)
    # brain: slow spin, firing neurons glow and fade
    if brain_mm != null:
        brain_pivot.rotation.y = sin(Time.get_ticks_msec() * 0.0004) * 0.6   # sway around the front view
        var fade := pow(0.04, delta)
        for i in brain_glow.keys():
            var g: float = brain_glow[i] * fade
            if g < 0.06:
                brain_mm.set_instance_color(i, brain_rest[i])
                brain_glow.erase(i)
            else:
                brain_glow[i] = g
                var c = brain_cat[i]
                var lit_col := Color(CAT[c]) if CAT.has(c) else brain_rest[i] * 4.0
                brain_mm.set_instance_color(i, brain_rest[i].lerp(lit_col, g))


func _unhandled_input(event: InputEvent) -> void:
    if event is InputEventMouseButton:
        if event.button_index == MOUSE_BUTTON_RIGHT:
            orbiting = event.pressed
        elif event.button_index == MOUSE_BUTTON_WHEEL_UP and event.pressed:
            cam_dist = max(8.0, cam_dist * 0.9)
        elif event.button_index == MOUSE_BUTTON_WHEEL_DOWN and event.pressed:
            cam_dist = min(80.0, cam_dist * 1.1)
        elif event.button_index == MOUSE_BUTTON_LEFT and event.pressed and tool != "":
            var hit = Plane(Vector3.UP, 0).intersects_ray(cam.project_ray_origin(event.position), cam.project_ray_normal(event.position))
            if hit != null:
                send({"cmd": "place", "kind": tool, "x": int(floor(hit.x + W / 2.0)), "y": int(floor(hit.z + H / 2.0))})
    elif event is InputEventMouseMotion and orbiting:
        cam_yaw -= event.relative.x * 0.006
        cam_pitch = clampf(cam_pitch + event.relative.y * 0.006, 0.25, 1.5)
    elif event is InputEventKey and event.pressed and not event.echo:
        var moves := {KEY_UP: [0, -1], KEY_DOWN: [0, 1], KEY_LEFT: [-1, 0], KEY_RIGHT: [1, 0]}
        if moves.has(event.keycode):
            send({"cmd": "move", "dx": moves[event.keycode][0], "dy": moves[event.keycode][1]})
        elif event.keycode == KEY_F:
            follow = not follow
        elif event.keycode == KEY_SPACE:
            send({"cmd": "action", "name": "pause"})


# ------------------------------------------------------------------ the 3D brain
func build_brain(pos: Array, cats: Array) -> void:
    var vp := SubViewport.new()
    vp.size = Vector2i(560, 360)
    vp.own_world_3d = true
    vp.transparent_bg = true
    vp.render_target_update_mode = SubViewport.UPDATE_ALWAYS
    add_child(vp)
    var bcam := Camera3D.new()
    bcam.position = Vector3(0, 0.25, 3.2)
    bcam.fov = 40
    vp.add_child(bcam)
    bcam.look_at(Vector3.ZERO, Vector3.UP)
    bcam.current = true
    brain_pivot = Node3D.new()
    vp.add_child(brain_pivot)
    var n := cats.size()
    brain_mm = MultiMesh.new()
    brain_mm.transform_format = MultiMesh.TRANSFORM_3D
    brain_mm.use_colors = true
    brain_mm.mesh = box(Vector3(0.012, 0.012, 0.012))
    brain_mm.instance_count = n
    brain_rest.resize(n)
    brain_cat.resize(n)
    for i in range(n):
        var x: float = pos[i * 3]
        var y: float = pos[i * 3 + 1]
        var z: float = pos[i * 3 + 2]
        brain_mm.set_instance_transform(i, Transform3D(Basis(), Vector3(x, -y, z)))
        var band := clampi(int((x + 1.0) * 0.5 * AREA.size()), 0, AREA.size() - 1)
        var rest := Color(AREA[band]) * 0.42
        rest.a = 1.0
        brain_rest[i] = rest
        brain_cat[i] = int(cats[i])
        brain_mm.set_instance_color(i, rest)
    var mmi := MultiMeshInstance3D.new()
    mmi.multimesh = brain_mm
    var m := StandardMaterial3D.new()
    m.shading_mode = BaseMaterial3D.SHADING_MODE_UNSHADED
    m.vertex_color_use_as_albedo = true
    mmi.material_override = m
    brain_pivot.add_child(mmi)
    ui.brain_view.texture = vp.get_texture()


# ------------------------------------------------------------------ UI
func style(bg: String, radius := 6) -> StyleBoxFlat:
    var s := StyleBoxFlat.new()
    s.bg_color = Color(bg)
    s.set_corner_radius_all(radius)
    s.set_content_margin_all(6)
    return s


func panel(color: String, border: String) -> PanelContainer:
    var p := PanelContainer.new()
    var s := style(color, 10)
    s.border_color = Color(border)
    s.set_border_width_all(2)
    p.add_theme_stylebox_override("panel", s)
    return p


func label(text: String, color := "#f4f4ff", size := 15) -> Label:
    var l := Label.new()
    l.text = text
    l.add_theme_color_override("font_color", Color(color))
    l.add_theme_font_size_override("font_size", size)
    return l


func rich(size := 15) -> RichTextLabel:
    var r := RichTextLabel.new()
    r.bbcode_enabled = true
    r.fit_content = true
    r.scroll_active = false
    r.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
    r.add_theme_font_size_override("normal_font_size", size)
    r.add_theme_font_size_override("bold_font_size", size)
    return r


func button(text: String, bg: String, fg: String, on_press: Callable) -> Button:
    var b := Button.new()
    b.text = text
    b.add_theme_stylebox_override("normal", style(bg))
    b.add_theme_stylebox_override("hover", style(Color(bg).lightened(0.25).to_html()))
    b.add_theme_stylebox_override("pressed", style(Color(bg).darkened(0.2).to_html()))
    b.add_theme_color_override("font_color", Color(fg))
    b.add_theme_color_override("font_hover_color", Color(fg))
    b.add_theme_font_size_override("font_size", 15)
    b.alignment = HORIZONTAL_ALIGNMENT_LEFT
    b.pressed.connect(on_press)
    return b


func bar(color: String) -> ProgressBar:
    var p := ProgressBar.new()
    p.show_percentage = false
    p.custom_minimum_size = Vector2(0, 14)
    p.add_theme_stylebox_override("background", style("#1c2550", 4))
    p.add_theme_stylebox_override("fill", style(color, 4))
    return p


func build_ui() -> void:
    var layer := CanvasLayer.new()
    add_child(layer)
    var root := Control.new()
    root.set_anchors_preset(Control.PRESET_FULL_RECT)
    root.mouse_filter = Control.MOUSE_FILTER_IGNORE
    layer.add_child(root)
    # top bar
    var top := panel("#1a1250", "#ff3df2")
    top.set_anchors_preset(Control.PRESET_TOP_WIDE)
    top.offset_bottom = 46
    root.add_child(top)
    var topbox := HBoxContainer.new()
    top.add_child(topbox)
    var title := rich(22)
    title.fit_content = true
    title.custom_minimum_size = Vector2(420, 0)
    var t := ""
    var word := "FLY BRAIN LAB 3D"
    var rb := ["#ff3b3b", "#ff8c1a", "#ffd60a", "#2ee86b", "#00e5ff", "#3d8bff", "#9b5cff", "#ff3df2"]
    for i in range(word.length()):
        t += "[color=%s][b]%s[/b][/color]" % [rb[i % rb.size()], word[i]]
    title.text = t
    topbox.add_child(title)
    ui.score = label("SCORE 0", "#ffd60a", 20)
    topbox.add_child(ui.score)
    var spacer := Control.new()
    spacer.size_flags_horizontal = Control.SIZE_EXPAND_FILL
    topbox.add_child(spacer)
    ui.clock = label("", "#8f9bd0", 15)
    topbox.add_child(ui.clock)
    # left: actions, scenes, drawing tools
    var left := panel("#121a3d", "#3d8bff")
    left.position = Vector2(8, 54)
    left.size = Vector2(250, 838)
    root.add_child(left)
    var scroll := ScrollContainer.new()
    left.add_child(scroll)
    var lbox := VBoxContainer.new()
    lbox.add_theme_constant_override("separation", 5)
    scroll.add_child(lbox)
    lbox.add_child(label("DO SOMETHING", "#00e5ff", 15))
    var actions := [["Give it sugar", "sugar", "#ff8c1a", "#1a0b00"], ["Give it salt", "salt", "#ffd60a", "#1a1500"],
                    ["Give it water", "water", "#3d8bff", "#ffffff"], ["Give it bitter poison", "bitter", "#ff3b3b", "#ffffff"],
                    ["Scare it once", "scare", "#9b5cff", "#ffffff"], ["Keep scaring it", "keep", "#ff3df2", "#1a0018"],
                    ["Cover its mouth", "mouth", "#00e5ff", "#00181c"], ["Glass in front of food", "glass", "#00c2a8", "#001a16"],
                    ["Take the food away", "take", "#2ee86b", "#001a08"], ["Forget what it learned", "forget", "#8a93c8", "#0b1026"]]
    for a in actions:
        var nm: String = a[1]
        lbox.add_child(button(a[0], a[2], a[3], func(): send({"cmd": "action", "name": nm})))
    lbox.add_child(label("SCENES", "#00e5ff", 15))
    var scenes := [["Free roam", "roam"], ["Obstacle course", "obstacles"], ["Pain zone", "pain"], ["Constant threat", "threat"],
                   ["Glass maze", "maze"], ["Mixed buffet", "feast"], ["Frustration test", "frustrate"], ["Learning test", "learn"]]
    var scols := ["#2ee86b", "#ff8c1a", "#ff3b3b", "#9b5cff", "#00e5ff", "#ffd60a", "#ff8c1a", "#2ee86b"]
    for i in range(scenes.size()):
        var sc: String = scenes[i][1]
        lbox.add_child(button(scenes[i][0], scols[i], "#0b1026", func(): send({"cmd": "scene", "name": sc})))
    lbox.add_child(label("DRAW (pick, then click the floor)", "#00e5ff", 13))
    var tools := HFlowContainer.new()
    for tl in [["rock", "#8a93c8"], ["glass", "#00c2a8"], ["sugar", "#ff8c1a"], ["bitter", "#ff3b3b"], ["erase", "#d0d4f0"]]:
        var kind: String = tl[0]
        var tb := button(kind, tl[1], "#0b1026", func(): pick_tool(kind))
        tb.custom_minimum_size = Vector2(70, 0)
        tools.add_child(tb)
    lbox.add_child(tools)
    lbox.add_child(button("Walk on/off", "#3d8bff", "#ffffff", func(): send({"cmd": "action", "name": "walk"})))
    lbox.add_child(button("Speed", "#ffd60a", "#1a1500", func(): send({"cmd": "action", "name": "speed"})))
    lbox.add_child(label("Right-drag: turn camera   Wheel: zoom\nF: follow the fly   Arrows: move it", "#8f9bd0", 12))
    # right: missions, memory, brain
    var right := panel("#0f2238", "#ffd60a")
    right.position = Vector2(1262, 54)
    right.size = Vector2(330, 838)
    root.add_child(right)
    var rbox := VBoxContainer.new()
    rbox.add_theme_constant_override("separation", 6)
    right.add_child(rbox)
    rbox.add_child(label("MISSIONS", "#ffd60a", 17))
    ui.missions = rich(14)
    rbox.add_child(ui.missions)
    rbox.add_child(label("WHAT IT HAS LEARNED", "#2ee86b", 15))
    ui.memory = rich(14)
    rbox.add_child(ui.memory)
    rbox.add_child(label("ITS BRAIN, LIVE (138,639 neurons)", "#00e5ff", 14))
    ui.brain_view = TextureRect.new()
    ui.brain_view.custom_minimum_size = Vector2(310, 200)
    ui.brain_view.expand_mode = TextureRect.EXPAND_IGNORE_SIZE
    ui.brain_view.stretch_mode = TextureRect.STRETCH_KEEP_ASPECT_CENTERED
    rbox.add_child(ui.brain_view)
    var legend := rich(12)
    legend.text = "[color=#ff3df2]■[/color] pleasure [color=#ff2e63]■[/color] pain [color=#ff8c1a]■[/color] senses [color=#2ee86b]■[/color] memory [color=#ffd60a]■[/color] decisions"
    rbox.add_child(legend)
    # bottom: the five meters and the explanation
    var bottom := panel("#121a3d", "#2ee86b")
    bottom.position = Vector2(266, 742)
    bottom.size = Vector2(988, 150)
    root.add_child(bottom)
    var bbox := VBoxContainer.new()
    bottom.add_child(bbox)
    var meters := HBoxContainer.new()
    meters.add_theme_constant_override("separation", 10)
    bbox.add_child(meters)
    for mt in [["EAT?", "eat", "#ff8c1a"], ["RUN?", "run", "#ff3b3b"], ["PLEASURE", "joy", "#ff3df2"], ["PAIN", "hurt", "#ff2e63"], ["FRUSTRATION", "frus", "#ffd60a"]]:
        var col := VBoxContainer.new()
        col.size_flags_horizontal = Control.SIZE_EXPAND_FILL
        var head := label(mt[0], mt[2], 14)
        col.add_child(head)
        var b := bar(mt[2])
        col.add_child(b)
        var val := label("", "#f4f4ff", 14)
        col.add_child(val)
        meters.add_child(col)
        ui["bar_" + mt[1]] = b
        ui["val_" + mt[1]] = val
    ui.why = rich(14)
    bbox.add_child(ui.why)
    # centre: status, mission banner, confetti
    ui.status = label("Waking the brain...", "#00e5ff", 24)
    ui.status.position = Vector2(560, 400)
    root.add_child(ui.status)
    ui.banner = label("", "#ffd60a", 30)
    ui.banner.position = Vector2(420, 90)
    ui.banner.modulate.a = 0.0
    root.add_child(ui.banner)
    ui.confetti = CPUParticles2D.new()
    ui.confetti.position = Vector2(760, 160)
    ui.confetti.emitting = false
    ui.confetti.one_shot = true
    ui.confetti.amount = 160
    ui.confetti.explosiveness = 1.0
    ui.confetti.lifetime = 2.2
    ui.confetti.direction = Vector2(0, -1)
    ui.confetti.spread = 180
    ui.confetti.initial_velocity_min = 250
    ui.confetti.initial_velocity_max = 650
    ui.confetti.gravity = Vector2(0, 700)
    ui.confetti.scale_amount_min = 4
    ui.confetti.scale_amount_max = 8
    var rainbow := Gradient.new()
    rainbow.offsets = PackedFloat32Array([0.0, 0.17, 0.33, 0.5, 0.67, 0.83, 1.0])
    rainbow.colors = PackedColorArray([Color("#ff3b3b"), Color("#ff8c1a"), Color("#ffd60a"), Color("#2ee86b"), Color("#00e5ff"), Color("#3d8bff"), Color("#ff3df2")])
    ui.confetti.color_initial_ramp = rainbow
    root.add_child(ui.confetti)


func pick_tool(kind: String) -> void:
    tool = "" if tool == kind else kind


func celebrate(title: String) -> void:
    ui.banner.text = "MISSION COMPLETE:  " + title
    ui.banner.modulate.a = 1.0
    ui.confetti.restart()
    ui.confetti.emitting = true
    var tw := create_tween()
    tw.tween_interval(2.5)
    tw.tween_property(ui.banner, "modulate:a", 0.0, 1.0)


func update_ui(m: Dictionary) -> void:
    ui.score.text = "   SCORE %d" % int(m["score"])
    var slow := float(m["slow"])
    ui.clock.text = "brain time %.1f s   %s   %d neurons firing   %s" % [float(m["t"]), "real time" if slow < 1.15 else "%.1fx slow motion" % slow, int(m["firing"]), "speed: " + str(m["speed"])]
    var eat := float(m["eat"])
    var run := float(m["run"])
    ui.bar_eat.value = clampf(eat / 1.5, 0, 100)
    ui.val_eat.text = ("YES" if eat >= 20 else "no") + "  %d Hz" % int(eat)
    ui.bar_run.value = clampf(run / 2.0, 0, 100)
    ui.val_run.text = ("YES" if run >= 60 else "no") + "  %d Hz" % int(run)
    for k in ["joy", "hurt", "frus"]:
        ui["bar_" + k].value = float(m[k]) * 100.0
        ui["val_" + k].text = "%d%%" % int(float(m[k]) * 100.0)
    ui.why.text = "[b]" + str(m["why"]) + "[/b]"
    var ms := ""
    for row in m["missions"]:
        var done: bool = row[4]
        ms += "[color=%s]%s %s[/color]  [color=#8f9bd0]+%d[/color]\n[color=#8f9bd0]   %s[/color]\n" % ["#2ee86b" if done else "#f4f4ff", "■" if done else "□", row[1], int(row[3]), row[2]]
    ui.missions.text = ms
    var mem := ""
    for odor in ["fruity", "musty"]:
        var v := float(m["values"].get(odor, 0.0))
        var meaning := "means food" if v >= 0.12 else ("means pain" if v <= -0.12 else "no memory yet")
        mem += "[color=%s]%s smell: %+d%%  %s[/color]\n" % ["#2ee86b" if v > 0 else ("#ff2e63" if v < 0 else "#8f9bd0"), odor, int(v * 100), meaning]
    var teach: Array = m["teach"]
    mem += "teaching now: " + ("[color=#2ee86b]reward dopamine[/color]" if teach[0] > 0 else ("[color=#ff2e63]punishment dopamine[/color]" if teach[1] > 0 else "none"))
    ui.memory.text = mem


# ------------------------------------------------------------------ automated screenshot test
func run_test(delta: float) -> void:
    test_t += delta
    var steps := [[1.0, {"cmd": "action", "name": "sugar"}], [9.0, {"cmd": "action", "name": "scare"}]]
    for s in steps:
        if test_t - delta < s[0] and test_t >= s[0]:
            send(s[1])
    if test_t - delta < 7.0 and test_t >= 7.0 and test_shots.size() > 0:
        get_viewport().get_texture().get_image().save_png(test_shots[0])
    if test_t - delta < 10.3 and test_t >= 10.3 and test_shots.size() > 1:
        get_viewport().get_texture().get_image().save_png(test_shots[1])
    if test_t >= 11.0:
        get_tree().quit()
