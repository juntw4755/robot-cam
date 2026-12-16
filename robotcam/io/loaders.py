"""형상 파일 불러오기: STEP(.step/.stp, OpenCASCADE 필요), STL."""
from __future__ import annotations

import struct
from pathlib import Path

import numpy as np

from robotcam.core.mesh import Mesh


def load_shape(path: str | Path, linear_deflection: float = 0.02, angular_deflection: float = 0.05) -> Mesh:
    p = Path(path)
    ext = p.suffix.lower()
    if ext in (".step", ".stp"):
        return load_step(p, linear_deflection, angular_deflection)
    if ext == ".stl":
        return load_stl(p)
    raise ValueError(f"지원하지 않는 형식: {ext}")


def read_step_shape(path: str | Path):
    """STEP -> OCP TopoDS_Shape."""
    from OCP.IFSelect import IFSelect_RetDone
    from OCP.STEPControl import STEPControl_Reader

    r = STEPControl_Reader()
    if r.ReadFile(str(path)) != IFSelect_RetDone:
        raise IOError(f"STEP 읽기 실패: {path}")
    r.TransferRoots()
    return r.OneShape()


def shape_to_mesh(shape, linear_deflection: float = 0.02, angular_deflection: float = 0.05) -> Mesh:
    from OCP.BRep import BRep_Tool
    from OCP.BRepMesh import BRepMesh_IncrementalMesh
    from OCP.TopAbs import TopAbs_FACE, TopAbs_REVERSED
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopLoc import TopLoc_Location
    from OCP.TopoDS import TopoDS

    to_face = getattr(TopoDS, "Face_s", None) or TopoDS.Face  # OCP 버전 차이
    BRepMesh_IncrementalMesh(shape, linear_deflection, False, angular_deflection, True)
    verts, faces, off = [], [], 0
    exp = TopExp_Explorer(shape, TopAbs_FACE)
    while exp.More():
        face = to_face(exp.Current())
        loc = TopLoc_Location()
        tri = BRep_Tool.Triangulation_s(face, loc)
        if tri is not None:
            trsf = loc.Transformation()
            nv = tri.NbNodes()
            v = np.empty((nv, 3))
            for i in range(1, nv + 1):
                pnt = tri.Node(i).Transformed(trsf)
                v[i - 1] = (pnt.X(), pnt.Y(), pnt.Z())
            f = np.empty((tri.NbTriangles(), 3), dtype=np.int64)
            rev = face.Orientation() == TopAbs_REVERSED
            for i in range(1, tri.NbTriangles() + 1):
                a, b, c = tri.Triangle(i).Get()
                f[i - 1] = (a, c, b) if rev else (a, b, c)
            verts.append(v)
            faces.append(f - 1 + off)
            off += nv
        exp.Next()
    if not verts:
        raise ValueError("STEP 에 면(face)이 없습니다")
    return Mesh(np.vstack(verts), np.vstack(faces))


def load_step(path: str | Path, linear_deflection: float = 0.02, angular_deflection: float = 0.05) -> Mesh:
    return shape_to_mesh(read_step_shape(path), linear_deflection, angular_deflection)


def load_stl(path: str | Path) -> Mesh:
    data = Path(path).read_bytes()
    if data[:5].lower() == b"solid" and b"facet" in data[:1000]:
        pts = []
        for line in data.decode("ascii", "replace").splitlines():
            s = line.strip().split()
            if s and s[0] == "vertex":
                pts.append([float(s[1]), float(s[2]), float(s[3])])
        v = np.array(pts)
    else:
        n = struct.unpack("<I", data[80:84])[0]
        rec = np.frombuffer(data[84:84 + n * 50], dtype=np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]))
        v = rec["v"].reshape(-1, 3).astype(float)
    return Mesh(v, np.arange(len(v)).reshape(-1, 3))


def save_stl(mesh: Mesh, path: str | Path) -> None:
    t = mesh.triangles.astype("<f4")
    n = mesh.face_normals().astype("<f4")
    rec = np.zeros(len(t), dtype=np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]))
    rec["n"], rec["v"] = n, t
    Path(path).write_bytes(b"RobotCAM".ljust(80, b" ") + struct.pack("<I", len(t)) + rec.tobytes())
