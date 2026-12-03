from thz_embodied.habitat import write_floor, write_box_mesh, metric_navmesh_settings, NATIVE_UNITS_PER_M, HabitatBackend
from types import SimpleNamespace
import numpy as np
import pytest


def test_floor_asset_portable_utf8_lf(tmp_path):
    path = tmp_path / "floor.obj"
    write_floor(path)
    assert path.read_bytes() == (
        b"v -5 0 2\nv 5 0 2\nv 5 0 -10\nv -5 0 -10\n"
        b"f 1 2 3\nf 1 3 4\n"
    )


def test_native_floor_preserves_physical_dimensions(tmp_path):
    path = tmp_path/'mm.obj'
    write_floor(path,NATIVE_UNITS_PER_M)
    vertices = [list(map(float,line.split()[1:])) for line in path.read_text().splitlines() if line.startswith('v ')]
    np.testing.assert_array_equal(np.array(vertices)/NATIVE_UNITS_PER_M,[[-5,0,2],[5,0,2],[5,0,-10],[-5,0,-10]])


def test_navigation_keeps_metric_search_extent_and_geometry():
    class Settings:
        def set_defaults(self):
            self.agent_radius,self.agent_height,self.agent_max_climb = .1,1.5,.2
            self.cell_size,self.cell_height,self.edge_max_len = .05,.2,12.
            self.agent_max_slope,self.detail_sample_dist,self.detail_sample_max_error = 45.,6.,1.
            self.region_min_size,self.region_merge_size,self.edge_max_error = 20.,20.,1.3
    settings = metric_navmesh_settings(Settings())
    assert [settings.agent_radius,settings.agent_height,settings.agent_max_climb,settings.cell_size,settings.cell_height,settings.edge_max_len] == [.7,1.8,.2,.05,.2,12.]
    assert [settings.agent_max_slope,settings.detail_sample_dist,settings.detail_sample_max_error,settings.region_min_size,settings.region_merge_size,settings.edge_max_error] == [45.,6.,1.,20.,20.,1.3]


def test_native_rays_convert_origins_and_distances_without_analytic_selection():
    backend = object.__new__(HabitatBackend)
    backend.mn = SimpleNamespace(Vector3=lambda *v: np.array(v))
    backend.h = SimpleNamespace(geo=SimpleNamespace(Ray=lambda origin,direction:(origin,direction)))
    calls = []
    def cast(ray,max_distance,buffer_distance):
        calls.append((ray,max_distance,buffer_distance))
        return SimpleNamespace(hits=[SimpleNamespace(ray_distance=3. if len(calls) == 1 else 2.,object_id=-1)])
    backend.ray_sim = SimpleNamespace(cast_ray=cast)
    backend.query_boxes = ((3,np.array([1.,2.,2.]),np.ones(3),np.eye(3)),
                           (2,np.array([1.,1.,2.]),np.full(3,.5),np.eye(3)))
    backend.rays,backend.native_queries = 0,0
    assert backend.cast(np.array([1.,0.,2.]),np.array([1.,3.,2.])) == 2
    np.testing.assert_array_equal(calls[0][0][0],[0.,-4.,0.])
    np.testing.assert_array_equal(calls[0][0][1],[0.,1.,0.])
    assert 5.999 < calls[0][1] < 6. and calls[0][2] == 0.
    assert backend.rays == 1 and backend.native_queries == 2


@pytest.mark.parametrize('n',[1,4,64])
def test_subdivided_cube_preserves_surface_area_extents_and_outward_winding(tmp_path,n):
    path = tmp_path/'cube.obj'
    write_box_mesh(path,n)
    lines = path.read_text().splitlines()
    vertices = np.array([list(map(float,s.split()[1:])) for s in lines if s.startswith('v ')])
    faces = np.array([list(map(int,s.split()[1:])) for s in lines if s.startswith('f ')])-1
    assert vertices.shape == (6*(n+1)**2,3) and faces.shape == (12*n*n,3)
    np.testing.assert_array_equal(vertices.min(axis=0),[-1,-1,-1])
    np.testing.assert_array_equal(vertices.max(axis=0),[1,1,1])
    triangles = vertices[faces]
    normals = np.cross(triangles[:,1]-triangles[:,0],triangles[:,2]-triangles[:,0])
    assert np.all(np.sum(normals*triangles.mean(axis=1),axis=1) > 0)
    assert np.sum(np.linalg.norm(normals,axis=1))/2 == pytest.approx(24.)
    assert b'\r' not in path.read_bytes()


def test_native_embedded_transmitter_fails_closed():
    backend = object.__new__(HabitatBackend)
    backend.query_boxes = ((1,np.zeros(3),np.ones(3),np.eye(3)),)
    with pytest.raises(ValueError,match='origin is on or inside'):
        backend.cast(np.zeros(3),np.array([2.,0.,0.]))
