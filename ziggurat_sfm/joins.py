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
MIN_PAIRS = 2          # no model known to be right had even one; one wrong join showed only two


def strangers(rec):
    """(image name, image name) pairs that stand side by side in the model and look the same way,
    yet share under 5 percent of their points; least shared first."""
    from scipy import sparse
    ids = sorted(rec.reg_image_ids())
    row = {image_id: k for k, image_id in enumerate(ids)}
    points = list(rec.points3D.values())
    if len(ids) < 2 or not points:
        return []
    seen = [(row[e.image_id], j) for j, p in enumerate(points) for e in p.track.elements
            if e.image_id in row]
    r, c = np.array(seen).T
    A = sparse.csr_matrix((np.ones(len(r), np.int32), (r, c)), shape=(len(ids), len(points)))
    A.data[:] = 1                                           # a point seen twice in a photo counts once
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


def join_note(pairs):
    """A caution when enough pairs from strangers() turned up, else None."""
    if len(pairs) < MIN_PAIRS:
        return None
    return (f"parts of this model may be joined in the wrong place: {len(pairs)} pairs of photos stand "
            f"side by side in the model but share almost nothing (for example {pairs[0][0]} and "
            f"{pairs[0][1]}). This happens when parts of a scene look alike. Photos with GPS "
            "positions avoid it; otherwise check the model against something you know.")
