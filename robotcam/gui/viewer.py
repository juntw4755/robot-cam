"""VTK 기반 3D 뷰: 형상, 소재, 공구경로, 로봇(간이 링크 모델), 포지셔너."""
from __future__ import annotations

import numpy as np
import vtk
from vtk.util.numpy_support import numpy_to_vtk, numpy_to_vtkIdTypeArray

from robotcam.core.mesh import Mesh

OP_COLORS = [(0.95, 0.55, 0.15), (0.2, 0.6, 0.95), (0.25, 0.8, 0.35), (0.85, 0.3, 0.8)]


def make_tf_z(z: float) -> np.ndarray:
    T = np.eye(4)
    T[2, 3] = z
    return T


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

    def show_positioner(self, T_table: np.ndarray, radius: float = 300.0, square_half: float | None = None,
                        riser_height: float = 0.0, riser_radius: float = 25.0) -> None:
        """인덱스(회전 테이블). square_half 를 주면 정사각 판. riser_height > 0 이면 받침대 기둥도 그린다."""
        acts = []
        if square_half:
            src = vtk.vtkCubeSource()
            src.SetBounds(-square_half, square_half, -square_half, square_half, -40, 0)
            src.Update()
            pd = src.GetOutput()
        else:
            src = vtk.vtkCylinderSource()
            src.SetRadius(radius)
            src.SetHeight(40)
            src.SetResolution(48)
            src.Update()
            t0 = vtk.vtkTransform()
            t0.RotateX(90)
            t0.Translate(0, -20, 0)
            f0 = vtk.vtkTransformPolyDataFilter()
            f0.SetInputData(src.GetOutput())
            f0.SetTransform(t0)
            f0.Update()
            pd = f0.GetOutput()
        a = _actor(pd, (0.45, 0.47, 0.52))
        a.SetUserMatrix(self._matrix(T_table))
        acts.append(a)
        if riser_height > 0:
            c = vtk.vtkCylinderSource()
            c.SetRadius(riser_radius)
            c.SetHeight(riser_height)
            c.SetResolution(32)
            c.Update()
            t = vtk.vtkTransform()
            t.RotateX(90)
            t.Translate(0, riser_height / 2, 0)
            f = vtk.vtkTransformPolyDataFilter()
            f.SetInputData(c.GetOutput())
            f.SetTransform(t)
            f.Update()
            r = _actor(f.GetOutput(), (0.35, 0.5, 0.65))
            r.SetUserMatrix(self._matrix(T_table))
            acts.append(r)
        self._set("positioner", acts)

    def show_stock_sdf(self, sim, T_world_wp: np.ndarray) -> None:
        """소재 제거 시뮬레이션(StockSim) 의 현재 소재 표면. 배열은 공유하므로 Modified() 만 하면 갱신된다."""
        from vtk.util.numpy_support import numpy_to_vtk

        if getattr(self, "_sdf_sim", None) is not sim:
            img = vtk.vtkImageData()
            img.SetDimensions(*[int(v) for v in sim.n])
            img.SetSpacing(sim.res, sim.res, sim.res)
            img.SetOrigin(*[float(v) for v in sim.lo])
            arr = numpy_to_vtk(sim.F.ravel(order="F"), deep=False)
            img.GetPointData().SetScalars(arr)
            fe = vtk.vtkFlyingEdges3D()
            fe.SetInputData(img)
            fe.SetValue(0, 0.0)
            fe.ComputeNormalsOn()
            m = vtk.vtkPolyDataMapper()
            m.SetInputConnection(fe.GetOutputPort())
            m.ScalarVisibilityOff()
            a = vtk.vtkActor()
            a.SetMapper(m)
            a.GetProperty().SetColor(0.86, 0.72, 0.5)
            self._sdf_sim, self._sdf_img, self._sdf_arr, self._sdf_actor = sim, img, arr, a
            self._set("stock_sdf", [a])
        self._sdf_actor.SetUserMatrix(self._matrix(T_world_wp))
        self._sdf_arr.Modified()
        self._sdf_img.Modified()

    def clear(self, key: str) -> None:
        self._set(key, [])
        if key == "stock_sdf":
            self._sdf_sim = None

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
        self.groups.pop("robot_model_key", None)

    # ---- 실제 형상 로봇 -------------------------------------------------------
    def _matrix(self, T: np.ndarray) -> vtk.vtkMatrix4x4:
        m = vtk.vtkMatrix4x4()
        m.DeepCopy(np.asarray(T, float).ravel().tolist())
        return m

    def show_robot_model(self, visual, q_deg, T_robot_base: np.ndarray, T_flange_spindle: np.ndarray,
                         stickout: float, tool_diameter: float = 10.0, spindle_diameter: float = 120.0,
                         spindle_length: float | None = None, holder_diameter: float = 46.0,
                         holder_length: float = 0.0) -> None:
        """링크 메시 로봇 + 스핀들 + 공구. 액터는 한 번 만들고 이후에는 자세(행렬)만 바꾼다 (실시간 표시용)."""
        key = ("robot_model", id(visual))
        if self.groups.get("robot_model_key") != [key]:
            acts = []
            for i, m in enumerate(visual.meshes()):
                if m is None:
                    acts.append(None)
                    continue
                color = (0.25, 0.25, 0.27) if i == 0 else (0.98, 0.82, 0.05)  # FANUC 노랑
                a = _actor(_polydata_from_mesh(m), color)
                a.GetProperty().SetSpecular(0.3)
                a.GetProperty().SetSpecularPower(20)
                acts.append(a)
            sp = vtk.vtkCylinderSource()
            sp.SetResolution(32)
            sp.SetRadius(0.5)
            sp.SetHeight(1.0)
            sp.Update()
            spindle = _actor(sp.GetOutput(), (0.7, 0.72, 0.76))
            tool = _actor(sp.GetOutput(), (0.85, 0.85, 0.9))
            holder = _actor(sp.GetOutput(), (0.4, 0.42, 0.46))
            bracket = _actor(sp.GetOutput(), (0.95, 0.55, 0.15))
            self._robot_acts = acts
            self._spindle_act, self._tool_act, self._holder_act, self._bracket_act = spindle, tool, holder, bracket
            self._set("robot", [a for a in acts if a is not None] + [spindle, tool, holder, bracket])
            self.groups["robot_model_key"] = [key]
        for a, T in zip(self._robot_acts, visual.link_transforms(q_deg)):
            if a is not None:
                a.SetUserMatrix(self._matrix(T_robot_base @ T))
        Tf = T_robot_base @ visual.kin.fk(q_deg)
        Ts = Tf @ T_flange_spindle
        # 실린더 소스: 축 = Y, 중심 원점, 높이 1, 반경 0.5 -> 스케일/회전으로 맞춤
        Ry2z = np.array([[1, 0, 0, 0], [0, 0, -1, 0], [0, 1, 0, 0], [0, 0, 0, 1.0]])
        coax = abs(T_flange_spindle[2, 2]) > 0.99 and np.linalg.norm(T_flange_spindle[:2, 3]) < 1.0
        L = spindle_length or (float(np.linalg.norm(T_flange_spindle[:3, 3])) or 1.0)
        hl = holder_length
        # 스핀들 몸체: 홀더 위부터 공구축 반대 방향으로 L
        S = np.diag([spindle_diameter, L, spindle_diameter, 1.0])
        self._spindle_act.SetUserMatrix(self._matrix(Ts @ make_tf_z(-hl - L / 2) @ Ry2z @ S))
        Sh = np.diag([holder_diameter, max(hl, 1e-3), holder_diameter, 1.0])
        self._holder_act.SetUserMatrix(self._matrix(Ts @ make_tf_z(-hl / 2) @ Ry2z @ Sh))
        self._holder_act.SetVisibility(hl > 0)
        St = np.diag([tool_diameter, stickout, tool_diameter, 1.0])
        self._tool_act.SetUserMatrix(self._matrix(Ts @ make_tf_z(stickout / 2) @ Ry2z @ St))
        # 브래킷: 플랜지 중심 -> 스핀들 몸체 옆 (직각 장착처럼 축이 다를 때만)
        p0 = Tf[:3, 3]
        p1 = (Ts @ np.array([0, 0, -hl - L * 0.5, 1.0]))[:3]
        d = p1 - p0
        n = float(np.linalg.norm(d))
        if coax or n < 1.0:
            self._bracket_act.SetVisibility(False)
        else:
            self._bracket_act.SetVisibility(True)
            y = d / n
            x = np.cross(y, [0, 0, 1.0]) if abs(y[2]) < 0.9 else np.cross(y, [1.0, 0, 0])
            x /= np.linalg.norm(x)
            z = np.cross(x, y)
            R = np.column_stack([x, y, z])
            T = np.eye(4)
            T[:3, :3] = R
            T[:3, 3] = (p0 + p1) / 2
            self._bracket_act.SetUserMatrix(self._matrix(T @ np.diag([spindle_diameter * 0.8, n, spindle_diameter * 0.8, 1.0])))

    def reset_camera(self) -> None:
        self.ren.ResetCamera()
        cam = self.ren.GetActiveCamera()
        cam.SetViewUp(0, 0, 1)
        cam.SetPosition(-1500, -4500, 2500)
        cam.SetFocalPoint(900, 0, -300)
        self.ren.ResetCameraClippingRange()
