"""Check receiver endpoint contact and through-solid intersections."""
from types import SimpleNamespace
import numpy as np
import pytest
from thz_embodied import world as geometry
from thz_embodied.habitat import HabitatBackend, NATIVE_UNITS_PER_M


def test_bullet_excludes_target_before_native_cast_not_after_hit_filter():
    origin, target = np.array([0., 0., 2.]), np.array([0., 3., 2.])
    distance = 2*np.linalg.norm(target-origin)  # half-metre box to canonical cube
    calls = []

    def native_cast(ray, max_distance, buffer_distance):
        calls.append(max_distance)
        # Reproduce the rounding of a near-endpoint intersection in a native ray cast.
        hits = [SimpleNamespace(ray_distance=distance-.009*2, object_id=-1)] if max_distance > distance-1e-6*2 else []
        return SimpleNamespace(hits=hits)

    backend = object.__new__(HabitatBackend)
    backend.mn = SimpleNamespace(Vector3=lambda *v: v)
    backend.h = SimpleNamespace(geo=SimpleNamespace(Ray=lambda *v: v))
    backend.ray_sim = SimpleNamespace(cast_ray=native_cast)
    backend.query_boxes = ((9,target+[0.,.5,0.],np.ones(3),np.eye(3)),)
    backend.rays, backend.native_queries = 0, 0
    assert backend.cast(origin, target) == -1
    assert distance-1e-5*2 < calls[0] <= distance-1e-6*2
    assert backend.rays == 1 and backend.native_queries == 1


@pytest.mark.parametrize('angle', [0., .7, np.pi/2, np.pi])
def test_shared_target_inset_preserves_real_through_bracket_and_nearby_blocker(angle):
    rot = geometry.rotation_z(angle)
    center = np.array([.45, 3., 1.03])
    size = np.array([.04, .02, .04])
    target = center + rot@np.array([0., -.01, 0.])
    front = target + rot@np.array([0., -3., 0.])
    behind = target + rot@np.array([0., 3., 0.])
    inset = geometry.ray_target_inset_m(front, target)
    assert 1e-6 <= inset < 2e-5  # 16 eps32 at up to 6.01 m; below the 0.1 mm penetration control
    assert geometry.segment_box_hit(front,target,center,size,rot) is None
    assert geometry.segment_box_hit(behind,target,center,size,rot) is not None
    # A real 0.1 mm penetration remains visible to the blocker test.
    inside = target + rot@np.array([0., .0001, 0.])
    assert geometry.segment_box_hit(front,inside,center,size,rot) is not None
    # Numerical contact within a quarter of the shared inset is excluded.
    near = target + rot@np.array([0., inset/4, 0.])
    assert geometry.segment_box_hit(front,near,center,size,rot) is None


def test_degenerate_ray_fails_explicitly():
    with pytest.raises(ValueError, match='ray'):
        geometry.ray_target_inset_m([1.,2.,3.], [1.,2.,3.])


def test_rotated_contact_guard_is_versioned_and_stays_micrometre_scale():
    origin = np.array([-.19186717312,0.,1.9360442756266667])
    target = np.array([2.0325240221328684,2.9460074171110224,1.48])
    inset = geometry.ray_target_inset_m(origin,target)
    assert inset == pytest.approx(16*np.finfo(np.float32).eps*np.linalg.norm(target-origin))
    assert 7e-6 < inset < 8e-6
    assert geometry.RAY_RULE == 'tx-rx-pair-v1-open-target-16eps32'


def test_controlled_contact_acceptance_analytic():
    import importlib.util
    from pathlib import Path
    path = Path(__file__).resolve().parents[1]/'validation/ray_contact_acceptance.py'
    spec = importlib.util.spec_from_file_location('contact_acceptance', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    report = module.contact_check()
    assert report['ok'] and not report['real_habitat_executed']
    assert len(report['records']) == 16
