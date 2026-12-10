"""VTK 기반 3D 뷰: 형상, 소재, 공구경로, 로봇(간이 링크 모델), 포지셔너."""
from __future__ import annotations

import numpy as np
import vtk
from vtk.util.numpy_support import numpy_to_vtk, numpy_to_vtkIdTypeArray

from robotcam.core.mesh import Mesh

OP_COLORS = [(0.95, 0.55, 0.15), (0.2, 0.6, 0.95), (0.25, 0.8, 0.35), (0.85, 0.3, 0.8)]


def _polydata_from_mesh(mesh: Mesh) -> vtk.vtkPolyData:
    pd = vtk.vtkPolyData()
    pts = vtk.vtkPoints()
    pts.SetData(numpy_to_vtk(np.ascontiguousarray(mesh.vertices), deep=True))
    pd.SetPoints(pts)
    cells = np.hstack([np.full((len(mesh.faces), 1), 3), mesh.faces]).astype(np.int64).ravel()
    ca = vtk.vtkCellArray()
    ca.SetCells(len(mesh.faces), numpy_to_vtkIdTypeArray(cells, deep=True))
    pd.SetPolys(ca)
    return pd


def _polyline(points: np.ndarray) -> vtk.vtkPolyData:
    pd = vtk.vtkPolyData()
    pts = vtk.vtkPoints()
    pts.SetData(numpy_to_vtk(np.ascontiguousarray(points, dtype=float), deep=True))
    pd.SetPoints(pts)
    n = len(points)
    lines = vtk.vtkCellArray()
    if n >= 2:
        lines.InsertNextCell(n)
        for i in range(n):
            lines.InsertCellPoint(i)
    pd.SetLines(lines)
    return pd


def _actor(pd, color, opacity=1.0, line_width=1.0, wire=False) -> vtk.vtkActor:
    m = vtk.vtkPolyDataMapper()
    m.SetInputData(pd)
    a = vtk.vtkActor()
    a.SetMapper(m)
    a.GetProperty().SetColor(*color)
    a.GetProperty().SetOpacity(opacity)
    a.GetProperty().SetLineWidth(line_width)
    if wire:
        a.GetProperty().SetRepresentationToWireframe()
    return a


class SceneBuilder:
    """렌더러에 장면 요소를 올리고 갱신한다 (Qt 와 무관해서 오프스크린 렌더링/테스트에도 사용)."""

    def __init__(self, renderer: vtk.vtkRenderer):
        self.ren = renderer
        self.ren.SetBackground(0.16, 0.17, 0.2)
        self.ren.SetBackground2(0.32, 0.34, 0.4)
        self.ren.GradientBackgroundOn()
        self.groups: dict[str, list[vtk.vtkProp]] = {}
        axes = vtk.vtkAxesActor()
        axes.SetTotalLength(300, 300, 300)
        axes.AxisLabelsOff()
        self._set("world_axes", [axes])

    def _set(self, key: str, actors: list) -> None:
        for a in self.groups.pop(key, []):
            self.ren.RemoveViewProp(a)
        for a in actors:
            self.ren.AddViewProp(a)
        self.groups[key] = actors

    def show_part(self, mesh_world: Mesh) -> None:
        a = _actor(_polydata_from_mesh(mesh_world), (0.8, 0.72, 0.55))
        a.GetProperty().SetSpecular(0.2)
        self._set("part", [a])

    def show_stock(self, T_world_wp: np.ndarray, stock) -> None:
        src = vtk.vtkCubeSource()
        src.SetBounds(stock.xmin, stock.xmax, stock.ymin, stock.ymax, stock.zmin, stock.zmax)
        src.Update()
        tf = vtk.vtkTransform()
        tf.SetMatrix(T_world_wp.ravel().tolist())
        f = vtk.vtkTransformPolyDataFilter()
        f.SetInputData(src.GetOutput())
        f.SetTransform(tf)
        f.Update()
        self._set("stock", [_actor(f.GetOutput(), (0.9, 0.85, 0.7), 0.15)])

    def show_positioner(self, T_table: np.ndarray, radius: float = 300.0) -> None:
        src = vtk.vtkCylinderSource()
        src.SetRadius(radius)
        src.SetHeight(40)
        src.SetResolution(48)
        src.Update()
        tf = vtk.vtkTransform()
        tf.SetMatrix(T_table.ravel().tolist())
        tf.RotateX(90)            # 실린더 축(Y) -> 테이블 Z
        tf.Translate(0, -20, 0)   # 윗면이 테이블 면
        f = vtk.vtkTransformPolyDataFilter()
        f.SetInputData(src.GetOutput())
        f.SetTransform(tf)
        f.Update()
        self._set("positioner", [_actor(f.GetOutput(), (0.45, 0.45, 0.5))])

    def show_toolpaths(self, paths_world: list[np.ndarray]) -> None:
        acts = []
        for i, P in enumerate(paths_world):
            if len(P) >= 2:
                acts.append(_actor(_polyline(P), OP_COLORS[i % len(OP_COLORS)], line_width=1.5))
        self._set("toolpaths", acts)

    def show_robot(self, link_pts: np.ndarray, tcp_line: np.ndarray | None = None) -> None:
        tube = vtk.vtkTubeFilter()
        tube.SetInputData(_polyline(link_pts))
        tube.SetRadius(60)
        tube.SetNumberOfSides(16)
        tube.Update()
        acts = [_actor(tube.GetOutput(), (0.98, 0.8, 0.1))]
        if tcp_line is not None:
            t2 = vtk.vtkTubeFilter()
            t2.SetInputData(_polyline(tcp_line))
            t2.SetRadius(25)
            t2.SetNumberOfSides(12)
            t2.Update()
            acts.append(_actor(t2.GetOutput(), (0.75, 0.75, 0.8)))
        self._set("robot", acts)

    def reset_camera(self) -> None:
        self.ren.ResetCamera()
        cam = self.ren.GetActiveCamera()
        cam.SetViewUp(0, 0, 1)
        cam.SetPosition(-1500, -4500, 2500)
        cam.SetFocalPoint(900, 0, -300)
        self.ren.ResetCameraClippingRange()
