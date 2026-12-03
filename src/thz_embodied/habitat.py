"""Habitat-Sim visibility for procedural forklift and warehouse geometry.

World coordinates (x, y, z) map to Habitat coordinates (x, z, −y). Posed objects use millimetres. Bullet intersects rays with a subdivided box mesh after transforming them into each box’s local frame. The floor navigation scene uses metres to match PathFinder’s search extents."""
import importlib
import platform
import tempfile
from pathlib import Path
import numpy as np
from .world import ray_target_inset_m, RAY_RULE, box_entry

R_HC = np.array([[1.,0,0],[0,0,1],[0,-1,0]])
NATIVE_UNITS_PER_M = 1000.
NATIVE_RAY_RULE = "bullet-graded-box-mesh64-pairs-v4"
BOX_FACE_SUBDIVISIONS = 64


def write_box_mesh(path, subdivisions=BOX_FACE_SUBDIVISIONS):
    """Write the closed [-1,1]³ box as a UTF-8 triangle mesh with LF line endings.

    Subdividing the faces reduces Bullet’s edge tolerance along the physical silhouette and preserves the box dimensions."""
    if not isinstance(subdivisions, int) or subdivisions < 1:
        raise ValueError("box subdivisions must be a positive integer")
    n, vertex_count = subdivisions, 0
    # Smaller triangles near silhouette edges reduce Bullet’s barycentric edge tolerance.
    u_grid = np.arange(n+1, dtype=float)/n
    grid = 2*u_grid*u_grid*(3-2*u_grid)-1
    with Path(path).open("w", encoding="utf-8", newline="\n") as stream:
        for axis in range(3):
            u, v = (axis+1)%3, (axis+2)%3
            for sign in (-1, 1):
                for j in range(n+1):
                    for i in range(n+1):
                        point = [0., 0., 0.]
                        point[axis], point[u], point[v] = sign, grid[i], grid[j]
                        stream.write("v "+" ".join(format(x, ".17g") for x in point)+"\n")
                for j in range(n):
                    for i in range(n):
                        a = vertex_count+j*(n+1)+i+1
                        for face in ((a,a+1,a+n+2), (a,a+n+2,a+n+1)):
                            if sign < 0:
                                face = tuple(reversed(face))
                            stream.write("f "+" ".join(map(str, face))+"\n")
                vertex_count += (n+1)**2


def write_floor(path, units_per_m=1.):
    """Identical UTF-8/LF procedural asset on Python 3.9 and newer."""
    with Path(path).open("w", encoding="utf-8", newline="\n") as stream:
        for x,y,z in ((-5,0,2),(5,0,2),(5,0,-10),(-5,0,-10)):
            stream.write(f"v {x*units_per_m:g} {y*units_per_m:g} {z*units_per_m:g}\n")
        stream.write("f 1 2 3\nf 1 3 4\n")


def metric_navmesh_settings(settings):
    """Preserve SI navigation, including native PathFinder's fixed search extents."""
    settings.set_defaults()
    settings.agent_radius = .7
    settings.agent_height = 1.8
    return settings


def preflight():
    try:
        h = importlib.import_module("habitat_sim")
        importlib.import_module("magnum")
    except ImportError as exc:
        raise RuntimeError("Install habitat_sim and magnum to use the Habitat backend.") from exc
    return {"habitat_sim":getattr(h,"__version__","unknown"),"system":platform.system(),
            "import_only":True,"end_to_end_pass":False}


class HabitatBackend:
    def __init__(self, world):
        info = preflight()
        import habitat_sim as h
        import magnum as mn
        self.h,self.mn,self.world = h,mn,world
        self.info = info
        self.temp = tempfile.TemporaryDirectory(prefix="thz-embodied-habitat-")
        self.sim = None
        self.nav_sim = None
        self.ray_sim = None
        self.objects = {}
        self.object_ids = {}
        self.updates,self.rays,self.native_queries = 0,0,0
        try:
            # Generate the floor mesh with upward-facing triangles.
            floor = Path(self.temp.name)/"floor.obj"
            write_floor(floor, NATIVE_UNITS_PER_M)
            sc = h.SimulatorConfiguration()
            sc.scene_id = str(floor)
            sc.enable_physics = True
            # Raycasting and navigation use a headless simulator.
            sc.create_renderer = False
            ac = h.agent.AgentConfiguration()
            ac.sensor_specifications = []
            self.sim = h.Simulator(h.Configuration(sc,[ac]))
            mgr = self.sim.get_object_template_manager()
            handles = mgr.get_template_handles("cubeSolid")
            if not handles:
                raise RuntimeError("Habitat cubeSolid primitive unavailable")
            for ident,center,size,rotation in world.at(0).boxes:
                template = mgr.get_template_by_handle(handles[0])
                template.scale = mn.Vector3(*(NATIVE_UNITS_PER_M*size/2))
                handle = f"thz-proxy-{ident}"
                mgr.register_template(template,handle)
                obj = self.sim.get_rigid_object_manager().add_object_by_template_handle(handle)
                obj.motion_type = h.physics.MotionType.KINEMATIC
                self.objects[ident] = obj
                self.object_ids[int(obj.object_id)] = ident
                if not np.allclose(np.asarray(obj.scale)/NATIVE_UNITS_PER_M,size/2,rtol=2e-6,atol=1e-7):
                    raise RuntimeError("Habitat proxy scale readback mismatch")
            self.update(world.at(0))
            # The navigation mesh uses the static floor geometry.
            metric_floor = Path(self.temp.name)/"floor-m.obj"
            write_floor(metric_floor)
            nav_sc = h.SimulatorConfiguration()
            nav_sc.scene_id = str(metric_floor)
            nav_sc.enable_physics = False
            nav_sc.create_renderer = False
            self.nav_sim = h.Simulator(h.Configuration(nav_sc,[ac]))
            settings = metric_navmesh_settings(h.nav.NavMeshSettings())
            if not self.nav_sim.recompute_navmesh(self.nav_sim.pathfinder,settings):
                raise RuntimeError("Habitat floor navmesh failed")
            # Bullet intersects the canonical box mesh. The affine transform preserves the hit fraction along each segment.
            cube = Path(self.temp.name)/"ray-box.obj"
            write_box_mesh(cube)
            ray_sc = h.SimulatorConfiguration()
            ray_sc.scene_id = str(cube)
            ray_sc.enable_physics = True
            ray_sc.create_renderer = False
            self.ray_sim = h.Simulator(h.Configuration(ray_sc,[ac]))
        except BaseException:
            self.close()
            raise

    def update(self, snapshot):
        mn = self.mn
        self.query_boxes = tuple((ident, np.array(center, copy=True), np.array(size, copy=True),
                                  np.array(rotation, copy=True))
                                 for ident,center,size,rotation in snapshot.boxes)
        for ident,center,size,rotation in snapshot.boxes:
            obj = self.objects[ident]
            p = NATIVE_UNITS_PER_M*(R_HC@center)
            rot = R_HC@rotation
            obj.translation = mn.Vector3(*p)
            obj.rotation = mn.Quaternion.from_matrix(mn.Matrix3(rot.T.tolist()))
            if not np.allclose(np.asarray(obj.translation)/NATIVE_UNITS_PER_M,p/NATIVE_UNITS_PER_M,rtol=2e-6,atol=2e-6):
                raise RuntimeError("Habitat translation readback mismatch")
            if not np.allclose(np.asarray(obj.rotation.to_matrix()),rot,rtol=2e-6,atol=2e-6):
                raise RuntimeError("Habitat rotation readback mismatch")
        if self.updates and not self.nav_sim.pathfinder.is_navigable(self.mn.Vector3(*(R_HC@snapshot.root))):
            raise RuntimeError("reference root outside static-floor navmesh")
        self.updates += 1

    def cast(self, origin, target):
        inset = ray_target_inset_m(origin, target)
        origin, target = np.asarray(origin, dtype=float), np.asarray(target, dtype=float)
        limit = 1-inset/float(np.linalg.norm(target-origin))
        entries = []
        for ident,center,size,rotation in self.query_boxes:
            o = ((origin-center)@rotation)/(size/2)
            t = ((target-center)@rotation)/(size/2)
            # Native surface queries start outside each solid box.
            if np.all(np.abs(o) <= 1):
                raise ValueError("native ray origin is on or inside a solid proxy")
            delta = t-o
            distance = float(np.linalg.norm(delta))
            ray = self.h.geo.Ray(self.mn.Vector3(*o), self.mn.Vector3(*(delta/distance)))
            result = self.ray_sim.cast_ray(ray,max_distance=distance*limit,buffer_distance=0.)
            self.native_queries += 1
            fractions = [float(hit.ray_distance)/distance for hit in result.hits
                         if 0 <= float(hit.ray_distance)/distance < limit]
            if fractions:
                entries.append((min(fractions),ident))
        self.rays += 1
        return min(entries)[1] if entries else -1

    def cast_pairs(self, tx, rx, limit):
        """Cast physical element-pair segments against Bullet triangle meshes.

        Every segment is tested against the first box. Expanded bounds select other candidate boxes. The closest triangle hit determines the result."""
        closest = limit.copy()
        hit = np.full(limit.shape, -1, dtype=np.int16)
        for index, (ident, center, size, rotation) in enumerate(sorted(self.query_boxes, key=lambda b:b[0])):
            origin = ((tx-center) @ rotation)/(size/2)
            if np.any(np.all(abs(origin) <= 1., axis=-1)):
                raise ValueError("native ray origin is on or inside a solid proxy")
            delta = ((rx-tx) @ rotation)/(size/2)
            candidates = np.ones(limit.shape, bool) if index == 0 else np.isfinite(
                box_entry(origin, delta, 1.002))
            k, j, i = np.nonzero(candidates)
            if not len(k):
                continue
            directions = delta[k,j,i]
            lengths = np.linalg.norm(directions,axis=1)
            directions /= lengths[:,None]
            ends = lengths*limit[k,j,i]
            fractions = np.full(len(k), np.inf)
            for n, (o, direction, end, length) in enumerate(zip(
                    origin[k,0,i], directions, ends, lengths)):
                ray = self.h.geo.Ray(self.mn.Vector3(*o), self.mn.Vector3(*direction))
                result = self.ray_sim.cast_ray(ray, max_distance=float(end), buffer_distance=0.)
                fractions[n] = min((float(h.ray_distance)/length for h in result.hits
                                    if 0 <= h.ray_distance < end), default=np.inf)
            self.native_queries += len(k)
            nearer = fractions < closest[k,j,i]
            keys = k[nearer], j[nearer], i[nearer]
            hit[keys], closest[keys] = ident, fractions[nearer]
        self.rays += limit.size
        return hit

    def evidence(self):
        return {"backend":"habitat","real_habitat_executed":True,"version":self.info["habitat_sim"],
                "object_updates":self.updates,"cast_ray_count":self.rays,"object_ids":self.object_ids,
                "navigation":"static_floor_navmesh_only","full_body_collision_checked":False,
                "coordinate_transform":R_HC.tolist(),"scale":NATIVE_UNITS_PER_M,"renderer_enabled":False,
                "public_length_unit":"m","native_length_unit":"mm","native_ray_rule":NATIVE_RAY_RULE,
                "ray_query_scene":"canonical_closed_box_triangle_mesh",
                "ray_query_coordinates":"dimensionless affine proxy-local",
                "ray_query_face_subdivisions":BOX_FACE_SUBDIVISIONS,
                "native_triangle_query_count":self.native_queries,
                "ray_query_scope":"physical box proxies only; no floor obstruction",
                "pair_query_policy":"first box unconditional; other boxes use conservative expanded broad phase; Bullet selects surface hits",
                "embedded_ray_origin":"rejected explicitly",
                "navigation_length_unit":"m","navigation_scene":"same_floor_separate_metric_copy",
                "ray_rule":RAY_RULE,"target_inset":"16*eps32*max(1,abs(endpoints),length) metres"}

    def close(self):
        if self.ray_sim is not None:
            self.ray_sim.close()
            self.ray_sim = None
        if self.nav_sim is not None:
            self.nav_sim.close()
            self.nav_sim = None
        if self.sim is not None:
            self.sim.close()
            self.sim = None
        self.temp.cleanup()
