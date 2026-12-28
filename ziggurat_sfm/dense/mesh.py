"""A closed 3D surface from the dense cloud: walls, statues and rooms, not only ground from above.

The points are thinned, given normals that face the cameras that saw them, and joined by Poisson
reconstruction (in pycolmap). Poisson closes every hole, so whatever it adds away from the points is
cut off again: a gap in the mesh means that nothing was seen there.

On some clouds, mostly on Apple processors, that Poisson code ends the whole program ("Failed to close
loop"). It therefore runs in a program of its own, and join() here takes over when it fails."""
import pathlib
import subprocess
import sys
import tempfile

import numpy as np

MAX_POINTS = 1_000_000
NEIGHBOURS = 16


def view_poses(rec):
    """[(R, centre, fx, fy, cx, cy, width, height)] of the placed images, lens distortion ignored."""
    out = []
    for i in sorted(rec.reg_image_ids()):
        image = rec.image(i)
        cam = rec.cameras[image.camera_id]
        K = cam.calibration_matrix()
        out.append((image.cam_from_world().rotation.matrix(), image.projection_center(),
                    K[0, 0], K[1, 1], K[0, 2], K[1, 2], cam.width, cam.height))
    return out


def thin(points, colors, cell):
    """Mean position and colour of the points in every cube of size cell, and how many there were."""
    key = np.floor((points - points.min(axis=0)) / cell).astype(np.int64)
    span = key.max(axis=0) + 1
    _, index, count = np.unique((key[:, 0] * span[1] + key[:, 1]) * span[2] + key[:, 2],
                                return_inverse=True, return_counts=True)
    index = index.ravel()
    mean = [np.bincount(index, v, len(count)) / count for v in (*points.T, *colors.T.astype(np.float64))]
    return np.stack(mean[:3], axis=1), np.stack(mean[3:], axis=1), count


def cell_size(points, most=MAX_POINTS):
    """The smallest cube size that leaves at most this many points."""
    sample = points if len(points) <= 400_000 else points[np.random.default_rng(0).choice(len(points), 400_000, False)]
    from scipy.spatial import cKDTree

    near = cKDTree(sample).query(sample[:: max(1, len(sample) // 20_000)], k=2, workers=-1)[0][:, 1]
    cell = max(float(np.median(near)) * np.sqrt(len(sample) / len(points)), 1e-9)
    for _ in range(40):
        key = np.floor((points - points.min(axis=0)) / cell).astype(np.int64)
        span = key.max(axis=0) + 1
        if len(np.unique((key[:, 0] * span[1] + key[:, 1]) * span[2] + key[:, 2])) <= most:
            break
        cell *= 1.15
    return cell


def near_scene(points, poses, reach=4.0):
    """False for points much farther from every camera than the scene is: sky, and noise behind it."""
    from scipy.spatial import cKDTree

    distance = cKDTree(np.array([p[1] for p in poses])).query(points, workers=-1)[0]
    return distance <= reach * np.median(distance)


def facing(points, normals, poses, grid=200):
    """Turn every normal towards the cameras that see the point, and say which points any camera sees.

    A camera sees a point when no other point lies clearly in front of it, judged on a coarse
    picture, so that the two sides of a wall are told apart."""
    vote = np.zeros(len(points))
    seen = np.zeros(len(points), bool)
    for R, centre, fx, fy, cx, cy, width, height in poses:
        cam = (points - centre) @ R.T
        z = cam[:, 2]
        with np.errstate(divide="ignore", invalid="ignore"):
            u, v = fx * cam[:, 0] / z + cx, fy * cam[:, 1] / z + cy
            inside = np.flatnonzero((z > 0) & (u >= 0) & (u < width) & (v >= 0) & (v < height))
        if not len(inside):
            continue
        scale = grid / max(width, height)
        w, h = int(width * scale) + 1, int(height * scale) + 1
        cell = (v[inside] * scale).astype(int) * w + (u[inside] * scale).astype(int)
        front = np.full(w * h, np.inf)
        np.minimum.at(front, cell, z[inside])
        visible = inside[z[inside] < 1.03 * front[cell]]
        ray = centre - points[visible]
        vote[visible] += np.einsum("ij,ij->i", ray, normals[visible]) / np.linalg.norm(ray, axis=1)
        seen[visible] = True
    return np.where(vote[:, None] < 0, -normals, normals), seen


def estimate_normals(points, k=NEIGHBOURS):
    """(unit normals of unknown sign, distance to the k nearest points, how flat it is there 0..1)."""
    from scipy.spatial import cKDTree

    normals = np.zeros_like(points)
    spread, flat = np.zeros(len(points)), np.zeros(len(points))
    tree = cKDTree(points)
    for start in range(0, len(points), 100_000):
        part = slice(start, start + 100_000)
        distance, index = tree.query(points[part], k=k, workers=-1)
        near = points[index] - points[index].mean(axis=1, keepdims=True)
        values, vectors = np.linalg.eigh(np.einsum("nki,nkj->nij", near, near))
        normals[part] = vectors[:, :, 0]
        spread[part] = distance[:, 1:].mean(axis=1)
        flat[part] = 1.0 - values[:, 0] / np.maximum(values[:, 1], 1e-30)
    return normals, spread, flat


def _write_oriented(path, points, normals, colors):
    kind = np.dtype([(n, "<f4") for n in ("x", "y", "z", "nx", "ny", "nz")] +
                    [(n, "u1") for n in ("red", "green", "blue")])
    data = np.empty(len(points), kind)
    for n, v in zip(kind.names, (*points.T, *normals.T, *colors.T)):
        data[n] = v
    header = "".join(f"property {'uchar' if kind[n] == 'u1' else 'float'} {n}\n" for n in kind.names)
    with open(path, "wb") as f:
        f.write(f"ply\nformat binary_little_endian 1.0\nelement vertex {len(data)}\n{header}end_header\n".encode())
        f.write(data.tobytes())


def write_mesh(path, vertices, faces, colors):
    kind = np.dtype([(n, "<f4") for n in "xyz"] + [(n, "u1") for n in ("red", "green", "blue")])
    data = np.empty(len(vertices), kind)
    for n, v in zip(kind.names, (*vertices.T, *colors.T)):
        data[n] = v
    corner = np.empty(len(faces), np.dtype([("n", "u1"), ("i", "<i4", 3)]))
    corner["n"], corner["i"] = 3, faces
    with open(path, "wb") as f:
        f.write((f"ply\nformat binary_little_endian 1.0\nelement vertex {len(data)}\nproperty float x\n"
                 "property float y\nproperty float z\nproperty uchar red\nproperty uchar green\n"
                 f"property uchar blue\nelement face {len(faces)}\n"
                 "property list uchar int vertex_indices\nend_header\n").encode())
        f.write(data.tobytes())
        f.write(corner.tobytes())


def read_mesh(path):
    """(vertices, triangles) of a binary little endian PLY whose faces are all triangles."""
    with open(path, "rb") as f:
        element, counts, props, lists = None, {}, {}, {}
        while (line := f.readline().split()) != [b"end_header"]:
            if not line:
                raise ValueError(f"{path}: header ends early")
            if line[0] == b"element":
                element = line[1].decode()
                counts[element], props[element] = int(line[2]), []
            elif line[0] == b"property" and line[1] == b"list":
                lists[element] = (line[2].decode(), line[3].decode())
            elif line[0] == b"property":
                props[element].append((line[2].decode(), line[1].decode()))
        types = {"float": "<f4", "double": "<f8", "uchar": "u1", "int": "<i4", "uint": "<u4", "char": "i1",
                 "short": "<i2", "ushort": "<u2", "float32": "<f4", "uint8": "u1", "int32": "<i4"}
        vertex = np.fromfile(f, np.dtype([(n, types[t]) for n, t in props["vertex"]]), counts["vertex"])
        n_type, i_type = lists["face"]
        face = np.fromfile(f, np.dtype([("n", types[n_type]), ("i", types[i_type], 3)]), counts["face"])
    if len(face) and not (face["n"] == 3).all():
        raise ValueError(f"{path}: not only triangles")
    return np.stack([vertex[n] for n in "xyz"], axis=1).astype(np.float64), face["i"].astype(np.int64)


_POISSON = """
import ctypes, os, sys, pycolmap
c = ctypes.CDLL(None)                       # end quietly: no crash report on a Mac
c.signal.argtypes, c.signal.restype = [ctypes.c_int, ctypes.c_void_p], ctypes.c_void_p
c.signal(6, ctypes.cast(c._exit, ctypes.c_void_p))
if sys.argv[1] == "fail":
    os.abort()                              # for the tests
o = pycolmap.PoissonMeshingOptions()
o.depth, o.trim, o.color = int(sys.argv[3]), 0.0, False
pycolmap.poisson_meshing(sys.argv[1], sys.argv[2], o)
"""


def poisson(points, normals, depth, timeout=1800):
    """(vertices, faces) or None when the Poisson code fails, however it does."""
    with tempfile.TemporaryDirectory() as folder:
        source, target = (pathlib.Path(folder) / n for n in ("points.ply", "mesh.ply"))
        _write_oriented(source, points, normals, np.zeros_like(points))     # colours follow later
        try:
            done = subprocess.run([sys.executable, "-c", _POISSON, str(source), str(target), str(depth)],
                                  capture_output=True, timeout=timeout)
            if done.returncode or not target.exists():
                return None
            return read_mesh(target)
        except (subprocess.TimeoutExpired, OSError, ValueError, KeyError):
            return None


def _keys(cells, span):
    return (cells[:, 0] * span[1] + cells[:, 1]) * span[2] + cells[:, 2]


def _find(keys, wanted):
    """Positions of wanted in the sorted keys, -1 where they are missing."""
    at = np.minimum(np.searchsorted(keys, wanted), len(keys) - 1)
    return np.where(keys[at] == wanted, at, -1)


def join(points, normals, step, neighbours=16):
    """(vertices, faces) of the surface through oriented points, without filling holes.

    The signed distance to the surface is the weighted mean distance to the planes of the nearest points,
    taken on the corners of a grid around the points. Every cube where it changes sign gets one vertex, and
    every cube edge where it does joins the vertices of the four cubes around it (surface nets)."""
    from scipy.spatial import cKDTree

    size = 1.4 * step
    low = points.min(axis=0) - 3 * size
    span = np.ceil((points.max(axis=0) - low) / size).astype(np.int64) + 4
    around = np.stack(np.meshgrid(*[[-1, 0, 1]] * 3, indexing="ij"), axis=-1).reshape(-1, 3)
    corner = np.stack(np.meshgrid(*[[0, 1]] * 3, indexing="ij"), axis=-1).reshape(-1, 3)
    unpack = lambda key: np.stack([key // (span[1] * span[2]), key // span[2] % span[1], key % span[2]], axis=1)
    cubes = np.unique(_keys(np.floor((points - low) / size).astype(np.int64), span))
    cubes = np.unique(np.concatenate([_keys(unpack(cubes) + a, span) for a in around]))
    nodes = np.unique(np.concatenate([_keys(unpack(cubes) + c, span) for c in corner]))

    tree, value = cKDTree(points), np.empty(len(nodes))
    for start in range(0, len(nodes), 200_000):
        part = slice(start, start + 200_000)
        x = unpack(nodes[part]) * size + low
        distance, index = tree.query(x, k=min(neighbours, len(points)), workers=-1)
        near = np.maximum(distance[:, :1], size)            # wider where points are sparse
        weight = np.exp(-(distance / near) ** 2) + 1e-12
        plane = np.einsum("nkj,nkj->nk", x[:, None] - points[index], normals[index])
        value[part] = (weight * plane).sum(axis=1) / weight.sum(axis=1)
    value = np.where(value == 0, 1e-12 * size, value)

    at = np.stack([_find(nodes, _keys(unpack(cubes) + c, span)) for c in corner], axis=1)
    v = value[at]
    mixed = (v > 0).any(axis=1) & (v < 0).any(axis=1)
    cubes, v = cubes[mixed], v[mixed]
    if not len(cubes):
        return np.zeros((0, 3)), np.zeros((0, 3), np.int64)
    total, count = np.zeros((len(cubes), 3)), np.zeros(len(cubes))
    for a in range(8):
        for b in range(a + 1, 8):
            if np.abs(corner[a] - corner[b]).sum() == 1:
                cross = (v[:, a] > 0) != (v[:, b] > 0)
                t = v[cross, a] / (v[cross, a] - v[cross, b])
                total[cross] += corner[a] + t[:, None] * (corner[b] - corner[a])
                count[cross] += 1
    vertices = (unpack(cubes) + total / count[:, None]) * size + low

    faces = []
    cell = unpack(cubes)
    for axis in range(3):                                   # the edge from a cube's first corner along axis
        one, two = np.eye(3, dtype=np.int64)[[(axis + 1) % 3, (axis + 2) % 3]]
        far = int(np.flatnonzero((corner == np.eye(3, dtype=np.int64)[axis]).all(axis=1))[0])
        up = v[:, 0] < 0                                    # inside to outside along the axis
        here = np.flatnonzero((v[:, 0] > 0) != (v[:, far] > 0))
        ring = np.stack([here] + [_find(cubes, _keys(cell[here] - d, span)) for d in (one, one + two, two)], axis=1)
        whole = (ring >= 0).all(axis=1)
        ring, up = ring[whole], up[here][whole]
        ring = np.where(up[:, None], ring, ring[:, ::-1])
        faces += [ring[:, [0, 1, 2]], ring[:, [0, 2, 3]]]
    faces = np.concatenate(faces)
    # The distance also changes sign halfway between two surfaces. That false surface faces the wrong way
    # or lies off the points.
    t = vertices[faces]
    across = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    across /= np.linalg.norm(across, axis=1)[:, None] + 1e-300
    distance, index = tree.query(t.mean(axis=1), k=4, workers=-1)
    agree = np.einsum("nj,nkj->nk", across, normals[index]).mean(axis=1)
    return smooth(vertices, faces[(agree > 0) & (distance[:, 0] < 2 * size)])


def smooth(vertices, faces, rounds=3):
    """Take out the steps of the grid without shrinking the shape (Taubin)."""
    from scipy.sparse import coo_matrix, diags

    if not len(faces):
        return vertices, faces
    a, b = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]).T
    link = coo_matrix((np.ones(2 * len(a)), (np.r_[a, b], np.r_[b, a])), (len(vertices),) * 2).tocsr()
    link.data[:] = 1.0
    mean = diags(1.0 / np.maximum(np.asarray(link.sum(axis=1)).ravel(), 1.0)) @ link
    alone = np.asarray(link.sum(axis=1)).ravel() == 0
    for _ in range(rounds):
        for amount in (0.5, -0.53):
            move = mean @ vertices - vertices
            move[alone] = 0
            vertices = vertices + amount * move
    return vertices, faces


def compact(vertices, faces):
    """Drop the vertices that no face uses."""
    used, index = np.unique(faces, return_inverse=True)
    return vertices[used], index.reshape(-1, 3)


def cut(vertices, faces, points, reach, smallest=0.005):
    """Remove the surface farther than reach from every point, and then loose scraps: pieces with fewer
    than this share of the triangles of the largest one."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree

    far = cKDTree(points).query(vertices, distance_upper_bound=reach, workers=-1)[0] > reach
    faces = faces[~far[faces].any(axis=1)]
    if not len(faces):
        return vertices[:0], faces
    vertices, faces = compact(vertices, faces)
    edges = np.concatenate([faces[:, :2], faces[:, 1:]])
    label = connected_components(coo_matrix((np.ones(len(edges)), edges.T), (len(vertices),) * 2), directed=False)[1]
    size = np.bincount(label[faces[:, 0]])
    return compact(vertices, faces[size[label[faces[:, 0]]] >= smallest * size.max()])


def simplify(vertices, faces, triangles):
    """At most about this many triangles, more of them where the surface bends."""
    if len(faces) <= triangles:
        return vertices, faces
    import pycolmap

    with tempfile.TemporaryDirectory() as folder:
        source, target = (pathlib.Path(folder) / n for n in ("a.ply", "b.ply"))
        write_mesh(source, vertices, faces, np.zeros_like(vertices, np.uint8))
        options = pycolmap.MeshSimplificationOptions()
        options.target_face_ratio = triangles / len(faces)
        pycolmap.simplify_mesh(source, target, options)
        return compact(*read_mesh(target))


def build_mesh(points, colors, poses, triangles=500_000, max_points=MAX_POINTS, log=print):
    """(vertices, faces, vertex colours uint8) or None when the points do not make a surface."""
    from scipy.spatial import cKDTree

    points, colors = np.asarray(points, np.float64), np.asarray(colors)
    keep = near_scene(points, poses)
    points, colors = points[keep], colors[keep]
    if len(points) < 1000:
        return None
    centre = np.median(points, axis=0)                      # Poisson works in single precision
    points = points - centre
    poses = [(R, c - centre, *rest) for R, c, *rest in poses]
    cell = cell_size(points, max_points)
    log(f"[mesh] 1/4 cleaning {len(points)} points")
    p, c, _ = thin(points, colors, cell)
    normals, spread, flat = estimate_normals(p)
    keep = spread < 3.0 * np.median(spread)                 # lone points are mostly wrong
    normals, seen = facing(p, normals, poses)
    keep &= seen
    p, c, normals = p[keep], c[keep], normals[keep]
    if len(p) < 1000:
        return None
    step = float(np.median(spread[keep]))
    extent = float(np.ptp(p, axis=0).max())
    log(f"[mesh] 2/4 joining {len(p)} points")
    depth = int(np.clip(np.ceil(np.log2(1.1 * extent / step)), 6, 11))
    made = poisson(p, normals, depth) or poisson(p, normals, depth - 1)
    if made is None:
        log("[mesh] the Poisson code gave up on these points; joining them another way")
        made = join(p, normals, step)
    vertices, faces = made
    log(f"[mesh] 3/4 cutting {len(faces)} triangles down to what was seen")
    vertices, faces = cut(vertices, faces, p, 3.0 * step)
    if not len(faces):
        return None
    vertices, faces = simplify(vertices, faces, triangles)
    log("[mesh] 4/4 colouring")
    distance, index = cKDTree(p).query(vertices, k=4, workers=-1)
    weight = 1.0 / np.maximum(distance, 0.1 * step)
    shade = (c[index] * weight[..., None]).sum(axis=1) / weight.sum(axis=1)[:, None]
    return vertices + centre, faces, np.clip(np.round(shade), 0, 255).astype(np.uint8)


def mesh_result(dense_ply, sparse_dir, out_ply, log=print, **options):
    """Mesh a finished result and write it. Returns (vertices, faces, colours) or None."""
    import pycolmap

    from ..viewer.export import read_ply

    points, colors, _ = read_ply(dense_ply)
    made = build_mesh(points, colors, view_poses(pycolmap.Reconstruction(str(sparse_dir))), log=log, **options)
    if made is None:
        log("[mesh] the points do not make a surface")
        return None
    write_mesh(out_ply, *made)
    log(f"[mesh] {len(made[1])} triangles in {out_ply}")
    return made
