"""A crowded scene as an assembly file: turned molecules, close to each other without touching.

  celula.py <output> <molecules per side> <spacing> <molecule file> [seed]

Every molecule goes near a point of a body-centred lattice, with a random turn and a small shift.
<spacing> is the side of the lattice cube; it holds two molecules."""
import sys
import numpy as np

out, side, spacing, molecule = sys.argv[1], int(sys.argv[2]), float(sys.argv[3]), sys.argv[4]
rng = np.random.default_rng(int(sys.argv[5]) if len(sys.argv) > 5 else 1)
grid = np.stack(np.meshgrid(*[np.arange(side)] * 3, indexing="ij"), -1).reshape(-1, 3).astype(float)
points = np.concatenate([grid, grid + 0.5]) * spacing
points += rng.uniform(-0.01, 0.01, points.shape) * spacing
turns = rng.normal(size=(len(points), 4))
turns /= np.linalg.norm(turns, axis=1, keepdims=True)
with open(out, "w", newline="\n") as f:
    f.write(f"# {len(points)} molecules\nmolecule {molecule}\n")
    for p, q in zip(points, turns):
        f.write("place 0 %.2f %.2f %.2f %.5f %.5f %.5f %.5f\n" % (*p, *q))
print(len(points), "molecules")
