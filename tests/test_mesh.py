"""The closed 3D surface: the right shape, facing outwards, and open where nothing was seen."""
import numpy as np
import pytest

from ziggurat_sfm import products
from ziggurat_sfm.dense import mesh
from ziggurat_sfm.viewer import export

quiet = dict(log=lambda *a: None)


def _ring(n=12, radius=6.0, heights=(1.0, 3.0), target=(0, 0, 1.0)):
    """Cameras on circles around the target, all looking at it."""
    poses = []
    for h in heights:
        for a in np.linspace(0, 2 * np.pi, n, endpoint=False):
            centre = np.array([radius * np.cos(a), radius * np.sin(a), h])
            z = np.asarray(target) - centre
            z /= np.linalg.norm(z)
            x = np.cross(z, [0, 0, 1.0])
            x /= np.linalg.norm(x)
            poses.append((np.array([x, np.cross(z, x), z]), centre, 500.0, 500.0, 320.0, 240.0, 640, 480))
    return poses


def _pillar(n=60_000, noise=0.004, seed=0, skip=None):
    """A round pillar, radius 1 and 2 high, with a flat top: red to the east, blue to the west."""
    rng = np.random.default_rng(seed)
    a, r = rng.uniform(0, 2 * np.pi, n), np.sqrt(rng.uniform(0, 1, n))
    side = rng.uniform(size=n) < 0.8
    p = np.where(side[:, None], np.c_[np.cos(a), np.sin(a), rng.uniform(0, 2, n)], np.c_[r * np.cos(a), r * np.sin(a), np.full(n, 2.0)])
    if skip is not None:
        p = p[~skip(p)]
    colors = np.where(p[:, :1] > 0, [[220, 30, 30]], [[30, 30, 220]]).astype(np.uint8)
    return p + rng.normal(0, noise, p.shape), colors


def _off(v):
    """Distance of points from the true pillar."""
    r = np.hypot(v[:, 0], v[:, 1])
    side = np.hypot(r - 1, np.maximum(0, np.maximum(v[:, 2] - 2, -v[:, 2])))
    return np.minimum(side, np.hypot(v[:, 2] - 2, np.maximum(0, r - 1)))


@pytest.fixture(scope="module")
def pillar():
    points, colors = _pillar()
    return mesh.build_mesh(points + 1e5, colors, [(R, c + 1e5, *k) for R, c, *k in _ring()], triangles=20_000, **quiet)


def test_a_pillar_gets_its_walls(pillar):
    """What a height map cannot do. Far from the origin, as with real coordinates."""
    v, f, colors = pillar
    v = v - 1e5
    assert len(f) <= 21_000 and colors.shape == v.shape and colors.dtype == np.uint8
    assert np.quantile(_off(v), 0.95) < 0.02
    corner = v[f]
    area = np.linalg.norm(np.cross(corner[:, 1] - corner[:, 0], corner[:, 2] - corner[:, 0]), axis=1).sum() / 2
    assert area == pytest.approx(2 * np.pi * 2 + np.pi, rel=0.05)


def test_it_faces_outwards(pillar):
    v, f, _ = pillar
    corner = v[f] - 1e5
    normal = np.cross(corner[:, 1] - corner[:, 0], corner[:, 2] - corner[:, 0])
    away = corner.mean(axis=1) - [0, 0, 1.0]
    assert (np.einsum("ij,ij->i", normal, away) > 0).mean() > 0.98


def test_the_colours_are_where_they_belong(pillar):
    v, _, colors = pillar
    east, west = v[:, 0] - 1e5 > 0.2, v[:, 0] - 1e5 < -0.2
    assert (colors[east, 0] > 150).mean() > 0.99 and (colors[west, 2] > 150).mean() > 0.99


def test_what_was_not_seen_stays_open():
    hole = lambda p: (np.abs(p[:, 1]) < 0.4) & (np.abs(p[:, 2] - 1) < 0.4) & (p[:, 0] > 0)
    v, _, _ = mesh.build_mesh(*_pillar(skip=hole), _ring(), triangles=20_000, **quiet)
    middle = (np.abs(v[:, 1]) < 0.2) & (np.abs(v[:, 2] - 1) < 0.2) & (v[:, 0] > 0)
    assert not middle.any()


def test_noise_and_far_things_do_not_become_surface():
    points, colors = _pillar()
    rng = np.random.default_rng(1)
    more = np.concatenate([rng.uniform(-4, 4, (300, 3)), rng.normal([500, 0, 0], 5, (500, 3))])
    v, _, _ = mesh.build_mesh(np.concatenate([points, more]), np.concatenate([colors, np.zeros((800, 3), np.uint8)]),
                              _ring(), triangles=20_000, **quiet)
    assert _off(v).max() < 0.15


def test_both_sides_of_a_thin_wall_face_their_own_cameras():
    rng = np.random.default_rng(0)
    n = 4000
    p = np.c_[np.repeat([-0.1, 0.1], n), rng.uniform(-1, 1, 2 * n), rng.uniform(0, 2, 2 * n)]
    normals = np.tile([1.0, 0, 0], (2 * n, 1))
    turned, seen = mesh.facing(p, normals, _ring(heights=(1.0,)))
    inner = (np.abs(p[:, 1]) < 0.8) & (np.abs(p[:, 2] - 1) < 0.8)
    assert seen[inner].all() and (np.sign(turned[inner, 0]) == np.sign(p[inner, 0])).mean() > 0.99


def test_poisson_that_crashes_does_not_take_the_program_with_it(monkeypatch):
    """What happened on a Mac: a C++ exception in one of its threads, which nothing can catch."""
    points, normals = np.eye(3), np.eye(3)
    monkeypatch.setattr(mesh, "_POISSON", "import os; os.abort()")
    assert mesh.poisson(points, normals, 6) is None
    monkeypatch.setattr(mesh, "_POISSON", "import time; time.sleep(60)")
    assert mesh.poisson(points, normals, 6, timeout=0.5) is None


def test_a_crash_ends_without_a_signal():
    """So that a Mac does not show a crash report."""
    import subprocess
    import sys

    done = subprocess.run([sys.executable, "-c", mesh._POISSON, "fail"], capture_output=True)
    assert done.returncode == 6


def test_the_other_way_makes_the_same_shape(monkeypatch):
    depths = []
    monkeypatch.setattr(mesh, "poisson", lambda p, n, depth: depths.append(depth))
    hole = lambda p: (np.abs(p[:, 1]) < 0.4) & (np.abs(p[:, 2] - 1) < 0.4) & (p[:, 0] > 0)
    v, f, _ = mesh.build_mesh(*_pillar(skip=hole), _ring(), triangles=20_000, **quiet)
    assert depths[1] == depths[0] - 1                       # a second try before giving up
    assert np.quantile(_off(v), 0.95) < 0.02
    corner = v[f]
    normal = np.cross(corner[:, 1] - corner[:, 0], corner[:, 2] - corner[:, 0])
    assert (np.einsum("ij,ij->i", normal, corner.mean(axis=1) - [0, 0, 1.0]) > 0).mean() > 0.98
    assert np.linalg.norm(normal, axis=1).sum() / 2 == pytest.approx(2 * np.pi * 2 + np.pi - 0.66, rel=0.05)
    assert not ((np.abs(v[:, 1]) < 0.2) & (np.abs(v[:, 2] - 1) < 0.2) & (v[:, 0] > 0)).any()


def test_too_few_points_make_no_surface():
    points, colors = _pillar(500)
    assert mesh.build_mesh(points, colors, _ring(), **quiet) is None


def test_thinning_keeps_the_mean_and_the_limit():
    points, colors = _pillar(50_000)
    cell = mesh.cell_size(points, 5000)
    p, c, count = mesh.thin(points, colors, cell)
    assert len(p) <= 5000 and count.sum() == 50_000
    assert np.allclose((p * count[:, None]).sum(axis=0), points.sum(axis=0))
    assert np.allclose((c * count[:, None]).sum(axis=0), colors.astype(float).sum(axis=0))


def test_loose_scraps_are_removed():
    grid = np.array([[x, y, 0.0] for x in range(30) for y in range(30)])
    faces = [[30 * x + y, 30 * x + y + 1, 30 * x + y + 30] for x in range(29) for y in range(29)]
    scrap = np.array([[50, 50, 0], [51, 50, 0], [50, 51, 0.0]])
    v, f = mesh.cut(np.concatenate([grid, scrap]), np.array([*faces, [900, 901, 902]]), np.concatenate([grid, scrap]), 1.0)
    assert len(f) == 29 * 29 and v[:, 0].max() == 29


def test_a_mesh_file_is_read_back_whole(tmp_path):
    """The point reader used to stop inside the header of a file with faces, and read rubbish."""
    v, f, c = np.random.default_rng(0).uniform(size=(5, 3)), np.array([[0, 1, 2], [2, 3, 4]]), np.arange(15, dtype=np.uint8).reshape(5, 3)
    mesh.write_mesh(tmp_path / "m.ply", v, f, c)
    points, triangles = mesh.read_mesh(tmp_path / "m.ply")
    assert np.allclose(points, v, atol=1e-6) and (triangles == f).all()
    points, colors, total = export.read_ply(tmp_path / "m.ply")
    assert total == 5 and np.allclose(points, v, atol=1e-6) and (colors == c).all()


@pytest.mark.slow
def test_the_viewer_shows_a_mesh(reconstruction, tmp_path):
    import shutil

    sync_api = pytest.importorskip("playwright.sync_api")
    chrome = shutil.which("google-chrome") or shutil.which("chromium") or shutil.which("chromium-browser")
    if not chrome:
        pytest.skip("no Chrome or Chromium installed")
    _, _, work = reconstruction
    points, colors = _pillar(20_000)
    products.write_ply(tmp_path / "dense.ply", points, colors)
    made = mesh.build_mesh(points, colors, _ring(), triangles=5000, **quiet)
    out = export.write_viewer(tmp_path / "v.html", work / "sparse", dense_ply=tmp_path / "dense.ply", surface=False, mesh=made)
    errors = []
    with sync_api.sync_playwright() as p:
        b = p.chromium.launch(executable_path=chrome, args=[
            "--no-sandbox", "--use-gl=angle", "--use-angle=swiftshader", "--enable-unsafe-swiftshader"])
        page = b.new_page()
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.goto(out.as_uri())
        page.wait_for_function("window.__viewer !== undefined", timeout=20000)
        shown = page.evaluate("window.__viewer.mesh()")
        assert shown["visible"] and shown["triangles"] == len(made[1])
        assert page.is_checked("#l-surface") and not page.is_checked("#l-dense")
        assert "3D mesh" in page.text_content("#surface-sub")
        for mode in ("height", "grey", "rgb"):
            page.select_option("#c-surface", mode)
        page.keyboard.press("v")
        assert "height maps" in page.text_content("#hint")
        b.close()
    assert errors == []
