"""Signs that parts of a finished model were joined in the wrong place.

Parts of a building that look alike can be matched to each other. Each part of the model is then
right by itself, the reprojection error is low, and one part sits in the wrong place. How few points
hold the parts together does not show it: good models of a flat town are held by fewer. What does is
photos the model puts side by side, looking the same way, that share almost nothing, because in
truth they show different places."""
import numpy as np

SIDE_BY_SIDE = 0.3        # distance between two cameras, as a share of their distance to the scene
SAME_WAY_DEG = 25.0       # total rotation between them, so their pictures overlap for the most part
SHARED = 0.05             # share of the poorer photo's points: 0.17 and up in models known to be right
MIN_POINTS = 50           # a photo with fewer points says nothing
MIN_PAIRS = 2             # no model known to be right had even one; one wrong join showed only two
MIN_AGREE = 0.15          # used in a repair only: right models of lookalike scenes go down to 0.10
BROKEN = 0.05             # below this even without strangers(); wrong parts gave up to 0.036, other models 0.067 and up
MIN_MATCHES = 100         # a split with fewer matches across it says nothing


def _seen(rec, row, points):
    """Photo by point matrix, 1 where the photo sees the point. row: image id -> row."""
    from scipy import sparse
    r, c = np.array([(row[e.image_id], j) for j, p in enumerate(points) for e in p.track.elements
                     if e.image_id in row]).T
    A = sparse.csr_matrix((np.ones(len(r), np.int32), (r, c)), shape=(len(row), len(points)))
    A.data[:] = 1                                           # a point seen twice in a photo counts once
    return A


def strangers(rec):
    """(image name, image name) pairs that stand side by side in the model and look the same way,
    yet share under 5 percent of their points; least shared first."""
    ids = sorted(rec.reg_image_ids())
    row = {image_id: k for k, image_id in enumerate(ids)}
    points = list(rec.points3D.values())
    if len(ids) < 2 or not points:
        return []
    A = _seen(rec, row, points)
    count = np.asarray(A.sum(axis=1)).ravel()
    X = np.array([p.xyz for p in points])
    R = np.array([rec.image(i).cam_from_world().rotation.matrix() for i in ids])
    C = np.array([rec.image(i).projection_center() for i in ids])
    depth = np.array([np.median((X[A[k].indices] - C[k]) @ R[k, 2]) if count[k] else 0.0
                      for k in range(len(ids))])
    usable = (count >= MIN_POINTS) & (depth > 0)
    flat = R.reshape(len(ids), 9)
    least = 1.0 + 2.0 * np.cos(np.radians(SAME_WAY_DEG))    # trace of a rotation by that angle
    found = []
    for k in np.flatnonzero(usable):
        near = np.linalg.norm(C[k + 1:] - C[k], axis=1) < SIDE_BY_SIDE * np.minimum(depth[k + 1:], depth[k])
        others = k + 1 + np.flatnonzero(near & usable[k + 1:] & (flat[k + 1:] @ flat[k] > least))
        if len(others):
            shared = np.asarray((A[others] @ A[k].T).todense()).ravel()
            share = shared / np.minimum(count[others], count[k])
            found += [(s, rec.image(ids[k]).name, rec.image(ids[o]).name)
                      for s, o in zip(share, others) if s < SHARED]
    return [(a, b) for _, a, b in sorted(found)]


def agreement(rec, inliers):
    """(image ids, agreeing, matches): square tables over the placed photos with the verified matches of
    each pair, and how many of them the model bears out by points that both photos see.

    inliers: (image id, image id) -> number of verified matches."""
    ids = sorted(rec.reg_image_ids())
    row = {image_id: k for k, image_id in enumerate(ids)}
    A = _seen(rec, row, list(rec.points3D.values()))
    matches = np.zeros((len(ids), len(ids)))
    for (a, b), n in inliers.items():
        if a in row and b in row:
            matches[row[a], row[b]] = matches[row[b], row[a]] = n
    return ids, np.minimum((A @ A.T).toarray(), matches), matches


def _worst_split(agree, matches):
    """(share, side): the split that the fewest of the matches across it agree with. Matches
    between photos that the model puts apart are promises it broke. Tried along the slowest
    directions of the web of agreeing matches, where its thin places are, and for each photo alone."""
    n = len(agree)
    degree = agree.sum(axis=1) + 1e-9
    web = np.eye(n) - agree / np.sqrt(degree[:, None] * degree[None])
    slow = np.linalg.eigh(web)[1][:, 1:6] / np.sqrt(degree)[:, None]
    best = (1.0, None)
    for direction in slow.T:
        order = np.argsort(direction)
        used, found = (_across(t[np.ix_(order, order)]) for t in (agree, matches))
        share = np.where(found >= MIN_MATCHES, used / np.maximum(found, 1), 1.0)
        k = int(np.argmin(share))
        if share[k] < best[0]:
            best = (float(share[k]), order[:k + 1])
    found = matches.sum(axis=1)
    alone = np.where(found >= MIN_MATCHES, agree.sum(axis=1) / np.maximum(found, 1), 1.0)
    if alone.min() < best[0]:
        best = (float(alone.min()), np.array([int(alone.argmin())]))
    return best


def _across(table):
    """For k = 1 .. n - 1: the sum of a symmetric table between its first k rows and the others."""
    row = table.sum(axis=1)
    inside = np.cumsum(np.tril(table, -1).sum(axis=1))
    return (np.cumsum(row) - 2 * inside)[:-1]


def sound_parts(agree, matches):
    """Rows of the photos of each part, largest part first, after splitting wherever under MIN_AGREE of
    the matches agree."""
    todo, done = [np.arange(len(agree))], []
    while todo:
        rows = todo.pop()
        share, side = (1.0, None) if len(rows) < 3 else \
            _worst_split(agree[np.ix_(rows, rows)], matches[np.ix_(rows, rows)])
        if side is None or share >= MIN_AGREE:
            done.append(rows)
        else:
            todo += [rows[side], np.delete(rows, side)]
    return sorted(done, key=len, reverse=True)


def broken_part(agree, matches):
    """Rows of the smaller side of a split that nearly all matches speak against, else None."""
    if len(agree) < 3:
        return None
    share, side = _worst_split(agree, matches)
    if side is None or share >= BROKEN:
        return None
    return side if 2 * len(side) <= len(agree) else np.setdiff1d(np.arange(len(agree)), side)


def broken_note(agree, matches):
    """A caution when the model goes against nearly all matches between two of its parts, else None.

    This finds wrong parts that stand where no other photo does, which strangers() cannot see."""
    part = broken_part(agree, matches)
    if part is None:
        return None
    return (f"parts of this model may be joined in the wrong place: {len(part)} of its {len(agree)} photos have "
            f"many matches with the others, but under {100 * BROKEN:.0f} percent of them agree with where the "
            "model puts these photos. This happens when parts of a scene look alike. Photos with GPS "
            "positions avoid it; otherwise check the model against something you know.")


def join_note(pairs):
    """A caution when enough pairs from strangers() turned up, else None."""
    if len(pairs) < MIN_PAIRS:
        return None
    return (f"parts of this model may be joined in the wrong place: {len(pairs)} pairs of photos stand "
            f"side by side in the model but share almost nothing (for example {pairs[0][0]} and "
            f"{pairs[0][1]}). This happens when parts of a scene look alike. Photos with GPS "
            "positions avoid it; otherwise check the model against something you know.")
