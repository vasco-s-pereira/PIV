"""NBA floor geometry in feet, exported in metres. Blueprints use x along court length."""
from pathlib import Path
import numpy as np
from scipy.io import savemat


def build():
    points, names, lines = [], [], []

    def point(name, x, y):
        names.append(name)
        points.append((x, y))

    def line(x, y):
        lines.append(np.column_stack(np.broadcast_arrays(x, y)) * 0.3048)

    line([0, 94, 94, 0, 0], [0, 0, 50, 50, 0])
    line(47, [0, 50])
    t = np.linspace(0, 2*np.pi, 181)
    line(47 + 6*np.cos(t), 25 + 6*np.sin(t))
    for y in (0, 19, 31, 50):
        point(f"midcourt y={y}", 47, y)
    for side in ("left", "right"):
        def x(d):
            return d if side == "left" else 94 - np.asarray(d)

        join = 5.25 + np.sqrt(23.75**2 - 22**2)
        for y in (0, 50, 17, 33, 3, 47):
            point(f"{side} baseline y={y}", x(0), y)
        for y in (17, 33, 19, 31):
            point(f"{side} free throw y={y}", x(19), y)
        for y in (17, 33):
            line(x(np.array([0, 19])), y)
        line(x(19), [17, 33])
        line(x(19 + 6*np.cos(t)), 25 + 6*np.sin(t))
        for y in (3, 47):
            line(x(np.array([0, join])), y)
            point(f"{side} three-point join y={y}", x(join), y)
        a = np.arcsin(22/23.75)
        angle = np.linspace(-a, a, 101)
        line(x(5.25 + 23.75*np.cos(angle)), 25 + 23.75*np.sin(angle))
        angle = np.linspace(-np.pi/2, np.pi/2, 101)
        line(x(5.25 + 4*np.cos(angle)), 25 + 4*np.sin(angle))
        for y in (21, 29):
            line(x(np.array([4, 5.25])), y)
    curves = np.empty(len(lines), dtype=object)
    curves[:] = lines
    savemat(Path(__file__).with_name("courtmodel.mat"),
            dict(pts=np.array(points)*0.3048, names=np.array(names,dtype=object), lines=curves))


if __name__ == "__main__":
    build()
