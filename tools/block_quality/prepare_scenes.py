"""Converts mmCIF files into the .bin atom files read by block_quality.

Each atom becomes 4 float32 values (x, y, z, van der Waals radius). A synthetic regular grid
scene can also be written, which is useful as a uniform-density reference.

Example:
    python prepare_scenes.py 4V6X.cif.gz 3J3Q.cif.gz --grid --out-dir scenes
"""

import argparse
import gzip
import os

import numpy as np

# Radius in angstroms per element; any other element gets DEFAULT_RADIUS.
ELEMENT_RADIUS = {'C': 1.7, 'N': 1.55, 'O': 1.52, 'S': 1.8, 'P': 1.8, 'H': 1.1}
DEFAULT_RADIUS = 1.8
GRID_POINTS_PER_AXIS = 82
GRID_SPACING = 2.0
GRID_RADIUS = 0.5


def open_text(path):
    """Opens a .cif or .cif.gz file for reading text."""
    if path.endswith('.gz'):
        return gzip.open(path, 'rt')
    return open(path, 'rt')


def read_atoms(path):
    """Returns an (n, 4) float32 array of x, y, z, radius for the first atom_site loop."""
    columns = []
    atoms = []
    in_atom_rows = False
    wanted = ('Cartn_x', 'Cartn_y', 'Cartn_z', 'type_symbol')
    with open_text(path) as lines:
        for line in lines:
            if line.startswith('_atom_site.'):
                columns.append(line.split('.')[1].strip())
            elif line.startswith(('ATOM', 'HETATM')):
                if not in_atom_rows:
                    in_atom_rows = True
                    index = [columns.index(name) for name in wanted]
                fields = line.split()
                x, y, z = (float(fields[i]) for i in index[:3])
                radius = ELEMENT_RADIUS.get(fields[index[3]], DEFAULT_RADIUS)
                atoms.append((x, y, z, radius))
            elif in_atom_rows:
                break
    return np.array(atoms, np.float32)


def scene_name(path):
    """File name without the .cif or .cif.gz extension."""
    name = os.path.basename(path)
    for suffix in ('.gz', '.cif'):
        if name.endswith(suffix):
            name = name[:-len(suffix)]
    return name


def make_grid():
    """Atoms of equal radius on a regular cubic grid."""
    axis = np.arange(GRID_POINTS_PER_AXIS) * GRID_SPACING
    points = np.stack(np.meshgrid(axis, axis, axis, indexing='ij'), -1).reshape(-1, 3)
    radii = np.full((len(points), 1), GRID_RADIUS, np.float32)
    return np.hstack([points.astype(np.float32), radii])


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('inputs', nargs='*', help='.cif or .cif.gz files')
    parser.add_argument('--grid', action='store_true', help='also write grid.bin')
    parser.add_argument('--out-dir', default='.', help='folder for the .bin files')
    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    for path in args.inputs:
        atoms = read_atoms(path)
        name = scene_name(path)
        atoms.tofile(os.path.join(args.out_dir, name + '.bin'))
        print(name, len(atoms), atoms.min(0), atoms.max(0))
    if args.grid:
        make_grid().tofile(os.path.join(args.out_dir, 'grid.bin'))


if __name__ == '__main__':
    main()
