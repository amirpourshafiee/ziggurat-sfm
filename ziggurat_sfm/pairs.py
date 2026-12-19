"""Choose which image pairs to match.

Video order gives sequential pairs. GPS gives loop closures between flight
lines, and removes the look alike pairs that are physically impossible
(repeated rooftops far apart), which is a common source of broken models.
"""
import numpy as np
from scipy.spatial import cKDTree


def sequential_pairs(n, window=4):
    return {(i, j) for i in range(n) for j in range(i + 1, min(n, i + window + 1))}


def spatial_pairs(positions, k=8, exclude_window=4):
    """For each image, its k horizontally nearest images that are not already
    sequential neighbors. positions: (n, 3) ENU, NaN where unknown."""
    positions = np.asarray(positions, float)
    known = np.flatnonzero(np.isfinite(positions[:, :2]).all(axis=1))
    out = set()
    if len(known) < 2:
        return out
    tree = cKDTree(positions[known, :2])
    want = min(len(known), k + 2 * exclude_window + 1)
    for row, i in enumerate(known):
        _, nbr = tree.query(positions[i, :2], k=want)
        picked = 0
        for m in np.atleast_1d(nbr):
            j = int(known[m])
            if abs(j - int(i)) <= exclude_window:
                continue
            out.add((min(int(i), j), max(int(i), j)))
            picked += 1
            if picked >= k:
                break
    return out


def vlad_descriptors(descriptor_list, clusters=32, seed=0):
    """Global image descriptors (VLAD: Vector of Locally Aggregated
    Descriptors) from local ones, for retrieval when there is no GPS."""
    import cv2

    stack = np.concatenate([d[:500] for d in descriptor_list]).astype(np.float32)
    clusters = min(clusters, len(stack))
    cv2.setRNGSeed(seed)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-4)
    _, _, centers = cv2.kmeans(stack, clusters, None, criteria, 3, cv2.KMEANS_PP_CENTERS)
    out = []
    for d in descriptor_list:
        d = d.astype(np.float32)
        assign = ((d[:, None, :] - centers[None]) ** 2).sum(-1).argmin(1) if len(d) < 4000 else \
            (-2 * d @ centers.T + (centers ** 2).sum(1)).argmin(1)
        v = np.zeros_like(centers)
        np.add.at(v, assign, d - centers[assign])
        # Power normalization. Per cluster normalization would inflate the noise
        # of near empty clusters to full weight.
        v = (np.sign(v) * np.sqrt(np.abs(v))).ravel()
        out.append(v / (np.linalg.norm(v) + 1e-12))
    return np.array(out)


def retrieval_pairs(global_desc, k=10):
    sim = global_desc @ global_desc.T
    np.fill_diagonal(sim, -np.inf)
    k = min(k, len(global_desc) - 1)
    return {(min(i, int(j)), max(i, int(j)))
            for i in range(len(global_desc)) for j in np.argsort(sim[i])[::-1][:k]}


def covisible_pairs(rec, names, existing, per_image=20, min_overlap=0.2):
    """Pairs that a solved model says overlap but were never matched: the model stands in for GPS.

    Each sparse point is projected into every registered image (a pinhole with the solved focal
    length and principal point, lens distortion ignored, a small margin around the frame). Two
    images overlap by the share of the smaller image's visible points that the other also sees.
    Occlusion is not tested, which is fair for a nadir survey and generous for walls.

    names: the image names in capture order; existing: the (i, j) pairs already matched.
    Returns up to per_image new pairs per image, best overlap first, each at least min_overlap."""
    from scipy import sparse

    index = {name: i for i, name in enumerate(names)}
    points = np.array([p.xyz for p in rec.points3D.values()], float)
    if len(points) == 0:
        return set()
    rows, cols, who = [], [], []
    for image in rec.images.values():
        if not image.has_pose or image.name not in index:
            continue
        cam = rec.cameras[image.camera_id]
        pose = image.cam_from_world()
        R = np.asarray(pose.rotation.matrix())
        pc = points @ R.T + np.asarray(pose.translation)
        f = float(cam.params[cam.focal_length_idxs()[0]])
        cx, cy = (float(cam.params[i]) for i in cam.principal_point_idxs())
        z = np.maximum(pc[:, 2], 1e-9)
        u, v = f * pc[:, 0] / z + cx, f * pc[:, 1] / z + cy
        margin = 0.05 * max(cam.width, cam.height)
        seen = np.flatnonzero((pc[:, 2] > 0) & (u > -margin) & (u < cam.width + margin)
                              & (v > -margin) & (v < cam.height + margin))
        rows += [len(who)] * len(seen)
        cols += seen.tolist()
        who.append(index[image.name])
    if len(who) < 2:
        return set()
    visible = sparse.csr_matrix((np.ones(len(rows), np.float32), (rows, cols)),
                                shape=(len(who), len(points)))
    size = np.asarray(visible.sum(axis=1)).ravel()
    shared = (visible @ visible.T).toarray()
    score = shared / np.maximum(np.minimum.outer(size, size), 1.0)
    np.fill_diagonal(score, 0.0)
    have = {(min(i, j), max(i, j)) for i, j in existing}
    out, count = set(), {}
    for a in range(len(who)):
        for b in np.argsort(score[a])[::-1]:
            if score[a, b] < min_overlap or count.get(who[a], 0) >= per_image:
                break
            pair = (min(who[a], who[int(b)]), max(who[a], who[int(b)]))
            if pair in have or pair in out or count.get(who[int(b)], 0) >= per_image:
                continue
            out.add(pair)
            count[who[a]] = count.get(who[a], 0) + 1
            count[who[int(b)]] = count.get(who[int(b)], 0) + 1
    return out
