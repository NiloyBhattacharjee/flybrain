"""The bedroom the 3D game's fly lives in, at true scale: 1 cell = 2 mm, so a ~2.7 mm fly walks a 4 x 3.6 m floor.

Only what blocks its feet is here: things that stand on the floor. It can walk under the bed, the desk and the chair.
godot/main.gd build_room() draws the room and puts the furniture on these same footprints.
Metres; x across the room, z from the window wall (-z) to the door wall (+z), origin in the middle of the floor.
"""
import math

from lab import World

CELL_M = 0.002
ROOM_W, ROOM_D = 4.0, 3.6

CHAIR, CHAIR_YAW = (0.95, -0.9), 0.22

BLOCKS = [
    (-2.0, -1.8, 2.0, -1.788), (-2.0, 1.788, 2.0, 1.8),          # skirting boards
    (-2.0, -1.8, -1.988, 1.8), (1.988, -1.8, 2.0, 1.8),
    (-0.40, -1.79, 0.04, -1.39),                                 # bedside table
    (1.40, 0.35, 2.0, 1.55),                                     # wardrobe
    (1.70, -0.73, 2.0, 0.07),                                    # bookshelf
    (-1.86, 1.36, -1.58, 1.64),                                  # plant pot
]
BLOCKS += [(x - 0.03, z - 0.03, x + 0.03, z + 0.03) for x in (-1.9, -0.5) for z in (-1.69, 0.25)]    # bed legs
BLOCKS += [(x - 0.02, z - 0.02, x + 0.02, z + 0.02) for x in (0.33, 1.47) for z in (-1.75, -1.21)]  # desk legs
for k in range(5):                                                                                # chair castors
    a = CHAIR_YAW + k * 2 * math.pi / 5
    x, z = CHAIR[0] + 0.29 * math.cos(a), CHAIR[1] - 0.29 * math.sin(a)
    BLOCKS.append((x - 0.025, z - 0.025, x + 0.025, z + 0.025))

# Raised places it can fly to and walk on: name, height (m), top (x0, z0, x1, z1), things standing on it.
SURFACES = [
    ('desk', 0.75, (0.30, -1.78, 1.50, -1.18), [(0.80, -1.56, 1.14, -1.30),     # laptop
                                                 (0.34, -1.72, 0.50, -1.56),     # lamp base
                                                 (1.31, -1.37, 1.44, -1.27),     # mug
                                                 (1.22, -1.72, 1.46, -1.54)]),   # books
    ('bed', 0.605, (-1.93, -1.20, -0.47, 0.32), []),
    ('bedside table', 0.50, (-0.40, -1.79, 0.04, -1.39), [(-0.26, -1.70, -0.10, -1.54)]),   # lamp base
    ('windowsill', 0.90, (0.22, -1.80, 1.58, -1.69), []),
    ('wardrobe top', 2.10, (1.41, 0.36, 2.0, 1.54), []),
    ('bookshelf top', 1.79, (1.70, -0.73, 2.0, 0.07), []),
]


def cell(x, z):
    return (x + ROOM_W / 2) / CELL_M, (z + ROOM_D / 2) / CELL_M


def world():
    w = World(round(ROOM_W / CELL_M), round(ROOM_D / CELL_M))
    w.solid = [rect(r) for r in BLOCKS]
    w.surfaces = [{'name': n, 'z': z / CELL_M, 'rect': rect(top, inner=True), 'solid': [rect(r) for r in on]}
                  for n, z, top, on in SURFACES]
    return w


def rect(r, inner=False):
    """Metres to cells. Blocks round outward; a surface's top rounds inward so its edge stays under the fly."""
    (a, b), (c, d) = cell(r[0], r[1]), cell(r[2], r[3])
    lo, hi = (math.ceil, math.floor) if inner else (math.floor, math.ceil)
    return lo(a), lo(b), hi(c), hi(d)


if __name__ == '__main__':
    w = world()
    assert (w.w, w.h) == (2000, 1800) and not w.blocked(*w.fly), w.fly
    assert w.blocked(*map(int, cell(1.7, 1.0))) and not w.blocked(*map(int, cell(-1.2, -0.7))), 'wardrobe / under the bed'
    w.scene('maze')
    assert abs(w.fly[0] - w.w // 2) < 30 and w.glass and not w.blocked(*w.fly), w.fly
    for _ in range(300):
        w.jump()
        assert not w.blocked(*w.fly)
    w.bring_male()
    assert w.male, 'male found a spot'
    w.scene('roam')
    landed = set()
    for _ in range(40):                                   # fly around the room: every landing is a free spot
        assert w.take_off()
        for _ in range(2000):
            assert 0 <= w.flight['z'] <= 1300 if w.flight else True
            if w.fly_step(0.05):
                break
        assert w.flight is None and not w.blocked(*w.fly), (w.fly, w.level)
        landed.add(w.place_name())
    print('landed on:', sorted(landed))
    assert len(landed) >= 4, landed
    print('room OK:', w.w, 'x', w.h, 'cells,', len(w.solid), 'footprints')
