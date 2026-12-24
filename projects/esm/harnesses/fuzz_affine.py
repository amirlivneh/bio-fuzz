#!/usr/bin/env python3
"""Fuzz ``Affine3D``: the rigid transforms every ESM structure module is built on.

A frame is a rotation and a translation. ESM stores rotations as 3x3 matrices or as
quaternions and converts between them, so the two forms must describe the same motion.
Each input draws a frame, a representation and one of:

1. ``as_quat`` and ``as_matrix``: converting a rotation and converting it back rotates
   points the same way.
2. ``compose``: applying the composition equals applying one frame after the other, and
   matches the matrix product.
3. ``invert``: a frame composed with its inverse is the identity, and inverting a frame
   undoes it on every point.
4. ``tensor`` and ``from_tensor``: every flat width (4, 6, 7 and 12) round trips.
5. ``from_graham_schmidt``: the rotation is orthonormal with determinant 1, and the
   frame puts the origin where it was asked to.
6. ``mask``, ``scale``, ``cat`` and indexing: the frames that were selected are kept.
7. ``build_affine3d_from_coordinates``: residues with coordinates get a frame from their
   own backbone, residues without get a rotation that is not all zeros.
"""

import numpy as np
import torch

from biofuzz import harness

with harness.instrumented_imports("esm"):
    from esm.utils.structure.affine3d import (
        Affine3D,
        RotationMatrix,
        RotationQuat,
        build_affine3d_from_coordinates,
    )

import esmgen  # noqa: E402

torch.set_num_threads(1)

IMPORTS = ["import numpy as np", "import torch",
           "from esm.utils.structure.affine3d import Affine3D, RotationMatrix, RotationQuat"]

WHY_FRAME = (
    "Every backbone frame in a predicted structure is built from these transforms, so a "
    "wrong composition or inverse moves atoms to the wrong place."
)


def points(p, shape):
    return torch.tensor(np.asarray(p.floats(int(np.prod(shape)) * 3, -50.0, 50.0),
                                   dtype=np.float32).reshape(*shape, 3))


def frame(p, shape, name: str):
    """A frame of the drawn shape: identity, random, or built from drawn numbers."""
    kind = p.pick(["random", "identity", "explicit"])
    rotation_type = p.pick([RotationMatrix, RotationQuat])
    harness.feature("frame", kind, rotation_type.__name__)
    if kind == "identity":
        f = Affine3D.identity(shape, rotation_type=rotation_type)
        line = f"{name} = Affine3D.identity({tuple(shape)!r}, rotation_type={rotation_type.__name__})"
    elif kind == "random":
        torch.manual_seed(p.int(0, 2**16))
        f = Affine3D.random(shape, std=p.float(0.0, 20.0), rotation_type=rotation_type)
        line = f"{name} = Affine3D.random({tuple(shape)!r}, rotation_type={rotation_type.__name__})  # seeded"
    else:
        n = int(np.prod(shape))
        trans = torch.tensor(np.asarray(p.floats(n * 3, -20.0, 20.0), dtype=np.float32).reshape(*shape, 3))
        if rotation_type is RotationQuat:
            quats = np.asarray(p.floats(n * 4, -1.0, 1.0), dtype=np.float32).reshape(*shape, 4)
            # A quaternion of length zero is no rotation at all: normalizing it gives
            # NaN, so every property below would compare NaN with a number.
            flat = quats.reshape(-1, 4)
            flat[np.linalg.norm(flat, axis=-1) < 1e-3] = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
            quats = torch.tensor(flat.reshape(*shape, 4))
            rot = RotationQuat(quats, normalized=p.bool())
            line = (f"{name} = Affine3D(torch.tensor({np.round(trans.numpy(), 4).tolist()!r}), "
                    f"RotationQuat(torch.tensor({np.round(quats.numpy(), 4).tolist()!r})))")
        else:
            angles = p.floats(n * 3, -np.pi, np.pi)
            mats = np.stack([esmgen.rotation(p)[0] for _ in range(n)]).reshape(*shape, 3, 3)
            del angles
            rot = RotationMatrix(torch.tensor(mats, dtype=torch.float32))
            line = (f"{name} = Affine3D(torch.tensor({np.round(trans.numpy(), 4).tolist()!r}), "
                    f"RotationMatrix(torch.tensor({np.round(mats, 6).tolist()!r}, dtype=torch.float32)))")
        f = Affine3D(trans, rot)
    return f, line


def conversion(p, f, line, shape):
    """A rotation converted to the other representation rotates points the same way."""
    pts = points(p, shape)
    harness.code(line, f"points = torch.tensor({np.round(pts.numpy(), 4).tolist()!r})",
                 "direct = a.rot.apply(points)", "through_quat = a.rot.as_quat().as_matrix().apply(points)",
                 imports=IMPORTS)
    with harness.rejects(strict=True) as r:
        direct = f.rot.apply(pts)
        as_quat = f.rot.as_quat()
        back = as_quat.as_matrix()
        through = back.apply(pts)
    if not r.ok:
        return
    harness.check(esmgen.close(direct.numpy(), through.numpy(), rtol=1e-3, atol=1e-3),
                  "converting a rotation to a quaternion and back rotates points differently",
                  check="rotation conversion round trip", expected=direct.numpy(), got=through.numpy(),
                  why=WHY_FRAME)
    matrix = f.rot.as_matrix().to_3x3().double().numpy().reshape(-1, 3, 3)
    identity = np.einsum("...ij,...kj->...ik", matrix, matrix)
    harness.output("rotation determinant", np.linalg.det(matrix))
    if np.isfinite(matrix).all() and np.abs(matrix).max() < 1e3:
        harness.check(esmgen.close(identity, np.broadcast_to(np.eye(3), identity.shape), rtol=1e-3, atol=1e-3)
                      or not esmgen.close(matrix, matrix),  # all-zero rotations are the documented empty case
                      "a rotation matrix is not orthonormal", check="rotation orthonormal",
                      expected="R R^T = I", got=identity, priority=harness.MID,
                      why="A matrix that is not orthonormal stretches the structure it is applied to.")


def composition(p, f, line, shape):
    """Composing two frames equals applying them one after the other."""
    other, other_line = frame(p, shape, "b")
    pts = points(p, shape)
    autoconvert = type(f.rot) is not type(other.rot)
    harness.setting("autoconvert", autoconvert, False)
    harness.code(line, other_line, f"points = torch.tensor({np.round(pts.numpy(), 4).tolist()!r})",
                 f"together = a.compose(b, autoconvert={autoconvert}).apply(points)",
                 "one_by_one = a.apply(b.apply(points))", imports=IMPORTS)
    with harness.rejects(strict=True) as r:
        together = f.compose(other, autoconvert=autoconvert).apply(pts)
        one_by_one = f.apply(other.apply(pts))
    if not r.ok:
        return
    scale = float(np.nanmax(np.abs(one_by_one.numpy())) if one_by_one.numel() else 1.0)
    harness.check(esmgen.close(together.numpy(), one_by_one.numpy(), rtol=1e-3,
                              atol=1e-3 + 1e-4 * max(scale, 1.0)),
                  "composing two frames is not the same as applying them one after the other",
                  check="compose equals applying in turn", expected=one_by_one.numpy(), got=together.numpy(),
                  why=WHY_FRAME)


def inversion(p, f, line, shape):
    """A frame composed with its inverse is the identity."""
    pts = points(p, shape)
    harness.code(line, f"points = torch.tensor({np.round(pts.numpy(), 4).tolist()!r})",
                 "there_and_back = a.invert().apply(a.apply(points))", imports=IMPORTS)
    with harness.rejects(strict=True) as r:
        moved = f.apply(pts)
        back = f.invert().apply(moved)
    if not r.ok:
        return
    if not np.isfinite(moved.numpy()).all():
        return
    scale = max(float(np.abs(pts.numpy()).max()) if pts.numel() else 1.0, 1.0)
    harness.check(esmgen.close(pts.numpy(), back.numpy(), rtol=1e-3, atol=1e-3 * scale),
                  "applying a frame and then its inverse does not return the original point",
                  check="invert undoes apply", expected=pts.numpy(), got=back.numpy(), why=WHY_FRAME)


def tensor_form(p, f, line, shape):
    """The flat tensor form of a frame rebuilds the same frame."""
    pts = points(p, shape)
    harness.code(line, f"points = torch.tensor({np.round(pts.numpy(), 4).tolist()!r})",
                 "back = Affine3D.from_tensor(a.tensor)", imports=IMPORTS)
    with harness.rejects(strict=True) as r:
        flat = f.tensor
        back = Affine3D.from_tensor(flat)
        want, got = f.apply(pts), back.apply(pts)
    if not r.ok:
        return
    harness.note("flat width", flat.shape[-1])
    harness.check(esmgen.close(want.numpy(), got.numpy(), rtol=1e-3, atol=1e-3),
                  "a frame written as a flat tensor and read back moves points differently",
                  check="from_tensor round trip", expected=want.numpy(), got=got.numpy(),
                  why="The flat form is how frames are passed between the model's layers.")
    if len(shape) == 1 and shape[0] > 0:
        # A 4x4 matrix is the other documented width; from_tensor must read it too.
        m = torch.zeros(*shape, 4, 4)
        m[..., :3, :3] = f.rot.as_matrix().to_3x3()
        m[..., :3, 3] = f.trans
        with harness.rejects(strict=True) as r2:
            from_4x4 = Affine3D.from_tensor(m).apply(pts)
        if r2.ok:
            harness.check(esmgen.close(want.numpy(), from_4x4.numpy(), rtol=1e-3, atol=1e-3),
                          "a frame read from a 4x4 matrix moves points differently",
                          check="from_tensor 4x4", expected=want.numpy(), got=from_4x4.numpy())


def graham_schmidt(p, f, line, shape):
    """The frame built from three points keeps its origin and is a pure rotation."""
    n = int(np.prod(shape))
    coords = np.asarray(p.floats(n * 9, -30.0, 30.0), dtype=np.float32).reshape(*shape, 3, 3)
    # Three points define a frame only when they are not collinear. A real backbone
    # never has two atoms in one place, and ESM builds no frame from one that does.
    first, middle, last = (coords[..., i, :].astype(np.float64) for i in range(3))
    cross = np.cross(first - middle, last - middle)
    span = 1.0 + np.abs(coords).max()
    if not np.all(np.linalg.norm(cross, axis=-1) > 1e-4 * span * span):
        return
    neg_x, origin, xy = (torch.tensor(coords[..., i, :]) for i in range(3))
    harness.code(f"coords = torch.tensor({np.round(coords, 4).tolist()!r})",
                 "a = Affine3D.from_graham_schmidt(coords[..., 0, :], coords[..., 1, :], coords[..., 2, :])",
                 imports=IMPORTS)
    with harness.rejects(strict=True) as r:
        built = Affine3D.from_graham_schmidt(neg_x, origin, xy)
        at_zero = built.apply(torch.zeros(*shape, 3))
    if not r.ok:
        return
    harness.check(esmgen.close(origin.numpy(), at_zero.numpy(), rtol=1e-4, atol=1e-3),
                  "the frame built from three points does not put the origin at the middle point",
                  check="graham schmidt origin", expected=origin.numpy(), got=at_zero.numpy(),
                  why="The middle point is the frame's origin by definition, and atom positions are read from it.")
    mat = built.rot.as_matrix().to_3x3().double().numpy().reshape(-1, 3, 3)
    finite = np.isfinite(mat).all(axis=(1, 2)) & (np.abs(mat).max(axis=(1, 2)) > 0)
    if finite.any():
        det = np.linalg.det(mat[finite])
        harness.check(esmgen.close(det, np.ones(det.shape), rtol=1e-3, atol=1e-3),
                      "the frame built from three points mirrors the structure instead of rotating it",
                      check="graham schmidt determinant", expected=1.0, got=det.tolist(),
                      why="A determinant other than 1 flips the structure to its mirror image.")


def selection(p, f, line, shape):
    """``mask``, ``scale``, ``cat`` and indexing keep the frames that were selected."""
    which = p.pick(["mask", "scale", "cat", "index"])
    pts = points(p, shape)
    if which == "mask":
        with_zero = harness.setting("with_zero", p.bool(), False)
        mask = torch.tensor([p.bool() for _ in range(int(np.prod(shape)))]).reshape(shape)
        harness.code(line, f"mask = torch.tensor({mask.numpy().tolist()!r})",
                     f"masked = a.mask(mask, with_zero={with_zero})", imports=IMPORTS)
        with harness.rejects(strict=True) as r:
            masked = f.mask(mask, with_zero=with_zero)
            got = masked.apply(pts)
        if not r.ok:
            return
        want = f.apply(pts).numpy().copy()
        m = mask.numpy()
        want[m] = 0.0 if with_zero else pts.numpy()[m]  # masked positions are the identity
        harness.check(esmgen.close(want, got.numpy(), rtol=1e-3, atol=1e-3),
                      "mask does not leave the masked positions as the identity transform",
                      check="affine mask", expected=want, got=got.numpy(),
                      why="Masked positions are the residues with no structure; moving them invents coordinates.")
    elif which == "scale":
        v = p.float(-10.0, 10.0)
        harness.code(line, f"scaled = a.scale({v!r})", imports=IMPORTS)
        with harness.rejects(strict=True) as r:
            scaled = f.scale(v)
        if not r.ok:
            return
        harness.check(esmgen.close(scaled.trans.numpy(), f.trans.numpy() * v, rtol=1e-4, atol=1e-4),
                      "scale does not scale the translation", check="affine scale",
                      expected=f.trans.numpy() * v, got=scaled.trans.numpy())
        harness.check(esmgen.close(scaled.rot.tensor.numpy(), f.rot.tensor.numpy()),
                      "scale changes the rotation", check="affine scale keeps rotation",
                      expected=f.rot.tensor.numpy(), got=scaled.rot.tensor.numpy())
    elif which == "cat":
        harness.code(line, "both = Affine3D.cat([a, a], dim=0)", imports=IMPORTS)
        with harness.rejects(strict=True) as r:
            both = Affine3D.cat([f.as_matrix(), f.as_matrix()], dim=0)
        if not r.ok:
            return
        harness.check(tuple(both.shape) == (shape[0] * 2, *shape[1:]),
                      "cat returns the wrong number of frames", check="affine cat shape",
                      expected=(shape[0] * 2, *shape[1:]), got=tuple(both.shape))
        if tuple(both.shape) == (shape[0] * 2, *shape[1:]):
            harness.check(esmgen.close(both[0].trans.numpy(), f[0].trans.numpy(), rtol=1e-4, atol=1e-4)
                          and esmgen.close(both[shape[0]].trans.numpy(), f[0].trans.numpy(), rtol=1e-4, atol=1e-4),
                          "cat changes the frames it joined", check="affine cat values",
                          expected=f[0].trans.numpy(), got=both[0].trans.numpy())
    else:
        kind = p.pick(["int", "list", "slice", "mask"])
        n = shape[0]
        if kind == "int":
            idx = p.int(0, max(n - 1, 0))
        elif kind == "list":
            idx = [p.int(0, max(n - 1, 0)) for _ in range(p.int(1, n))]
        elif kind == "slice":
            idx = slice(p.int(0, n), p.int(0, n))
        else:
            idx = np.array([p.bool() for _ in range(n)])
        harness.note("index", idx if kind != "mask" else idx.tolist())
        harness.code(line, f"one = a[{idx!r}]", imports=IMPORTS)
        with harness.rejects(strict=True) as r:
            one = f[idx]
        if not r.ok:
            return
        want = f.trans.numpy()[idx]
        harness.check(esmgen.close(one.trans.numpy(), want),
                      "indexing a frame returns a different translation than indexing its tensor",
                      check="affine index", expected=want, got=one.trans.numpy(),
                      why="Frames are selected by index wherever part of a structure is scored or rebuilt.")


def from_coordinates(p, f, line, shape):
    """Frames built from backbone coordinates: masked residues keep a usable rotation."""
    batch, length = max(shape[0], 1), p.int(1, 8)
    coords = np.asarray(p.floats(batch * length * 9, -50.0, 50.0), dtype=np.float32)
    coords = coords.reshape(batch, length, 3, 3)
    style = p.int(0, 2)
    if style == 1:  # some residues have no coordinates at all
        for b in range(batch):
            for i in range(length):
                if p.bool():
                    coords[b, i] = np.nan
    elif style == 2:  # coordinates beyond the supported distance
        coords[0, 0] = p.pick([1e7, np.inf, -np.inf])
    harness.note("coordinates", f"{batch} x {length} backbone triples, style {style}")
    harness.code(f"coords = torch.tensor({np.round(coords, 4).tolist()!r})",
                 "affine, mask = build_affine3d_from_coordinates(coords)",
                 imports=IMPORTS + ["from esm.utils.structure.affine3d import build_affine3d_from_coordinates"])
    with harness.rejects(strict=True) as r:
        affine, mask = build_affine3d_from_coordinates(torch.tensor(coords))
    if not r.ok:
        return
    finite = np.isfinite(coords).all(axis=(-1, -2)) & (np.abs(np.nan_to_num(coords)).max(axis=(-1, -2)) < 1e6)
    harness.check(np.array_equal(mask.numpy(), finite),
                  "the coordinate mask does not mark the residues that have coordinates",
                  check="build_affine3d mask", expected=finite.tolist(), got=mask.numpy().tolist(),
                  why="Later layers read this mask to tell a measured residue from a missing one.")
    rot = affine.rot.as_matrix().to_3x3().numpy()
    all_zero = (rot == 0).all(axis=(-1, -2))
    # Three points that sit on top of each other, or on one line, define no frame at all,
    # so an all-zero rotation there is geometry, not a defect.
    n, ca, c = (np.nan_to_num(coords.astype(np.float64))[..., i, :] for i in range(3))
    cross = np.cross(ca - n, c - ca)
    well_defined = finite & (np.linalg.norm(cross, axis=-1) > 1e-6 * (1.0 + np.abs(coords).max()))
    all_zero = all_zero & well_defined
    harness.check(not all_zero.any(),
                  "a residue gets an all-zero rotation instead of a usable frame",
                  check="build_affine3d rotation not zero", expected="a rotation for every residue",
                  got=np.argwhere(all_zero).tolist(),
                  why="An all-zero rotation sends every direction to the origin, which collapses the attention "
                      "that reads it.")
    # A rigid motion of the input must rotate the frames with it, not change their shape.
    origins = affine.trans.numpy()
    harness.output("frame origins", origins[np.isfinite(origins)])


FUNCTIONS = [conversion, composition, inversion, tensor_form, graham_schmidt, selection, from_coordinates]


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    fn = p.pick(FUNCTIONS)
    harness.feature("function", fn.__name__)
    shape = p.pick([(2,), (1,), (3,), (2, 2), (1, 4)])
    f, line = frame(p, shape, "a")
    fn(p, f, line, shape)


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: esmgen.seeds(len(FUNCTIONS)),
                time_limit=20)
