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


def cell(x, z):
    return (x + ROOM_W / 2) / CELL_M, (z + ROOM_D / 2) / CELL_M


def world():
    w = World(round(ROOM_W / CELL_M), round(ROOM_D / CELL_M))
    for x0, z0, x1, z1 in BLOCKS:
        (a, b), (c, d) = cell(x0, z0), cell(x1, z1)
        w.solid.append((math.floor(a), math.floor(b), math.ceil(c), math.ceil(d)))
    return w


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
    print('room OK:', w.w, 'x', w.h, 'cells,', len(w.solid), 'footprints')
