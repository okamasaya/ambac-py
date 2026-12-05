import numpy as np
import pytest

from ambac_py.braking import (
    BrakeAllocator,
    BrakeJoint,
    braking_angle,
    l1_assess,
    l2_allocate,
)
from ambac_py.limits import omega_c, stop_reserve

D = np.radians


def one(fuse=False):
    return [BrakeJoint("j", lo=D(-30), hi=D(30), tau_pos=10.0, tau_neg=8.0, fuse=fuse)]


def test_l1_reserve_matches_stage36_formula():
    I, td = 0.05, 0.03
    for v in (2.0, -3.0, 6.0):
        r = l1_assess(one(), [0.0], [v], [I], td=td)
        tau = 8.0 if v > 0 else 10.0
        assert r.reserve[0] == pytest.approx(stop_reserve(abs(v), D(30), I, tau, td), rel=1e-12)


def test_l1_layers_by_speed():
    I, td = 0.05, 0.02
    lay = [l1_assess(one(), [0.0], [w], [I], td=td).layer[0] for w in (1.0, 12.0, 60.0)]
    assert lay == ["control", "ligament", "over"]
    assert l1_assess(one(fuse=True), [0.0], [12.0], [I], td=td).layer[0] == "fuse"


def test_l1_entry_speed_is_energy_left():
    I, td, w = 0.05, 0.0, 20.0
    r = l1_assess(one(), [0.0], [w], [I], td=td)
    ve2 = w * w - 2 * 8.0 / I * D(30)
    assert r.v_entry[0] == pytest.approx(np.sqrt(ve2))
    assert r.cap[0] == pytest.approx(2 * omega_c(I, 8.0, D(20)))


def test_bandwidth_floor():
    assert braking_angle(1.0, 1e-4, 10.0, 0.0, wn=10.0) == pytest.approx(1 / (np.e * 10))
    assert braking_angle(1.0, 1e-4, 10.0, 0.0, wn=np.inf) == pytest.approx(1e-4 / 20)


def test_l2_single_joint_saturates():
    j = one()
    r = l2_allocate(j, [0.0], [5.0], [[0.05]], [1.0], tc=0.01)
    assert r.tau[0] == pytest.approx(-8.0)
    assert r.acc[0] == pytest.approx((-8.0 - 1.0) / 0.05)


def two_link():
    M = np.array([[1.2, 0.35], [0.35, 0.2]])
    joints = [BrakeJoint("shoulder", D(-90), D(90), 60.0, 60.0),
              BrakeJoint("wrist", D(-20), D(35), 8.0, 8.0)]
    return M, joints


@pytest.mark.parametrize("weights", [None, "dist"])
def test_l2_beats_decentralised_on_coupled_body(weights):
    M, joints = two_link()
    q, v = np.array([0.0, D(20)]), np.array([8.0, 0.0])
    r = l2_allocate(joints, q, v, M, tc=0.01, weights=weights)
    # decentralised: each joint brakes against its own speed only (wrist does nothing)
    tau_d = np.clip(-np.diag(M) * v / 0.01, [-60, -8], [60, 8])
    Minv = np.linalg.inv(M)
    W = np.diag(r.weights)
    cost_d = float(np.sum((W @ (Minv @ tau_d - (-v / 0.01))) ** 2))
    assert r.cost <= cost_d + 1e-12
    a_d = Minv @ tau_d
    if weights == "dist":
        # the wrist (close to its end) gets priority and is whipped less than with per-joint braking
        assert abs(r.acc[1]) < abs(a_d[1])


def test_l2_flags_joint_that_cannot_stop():
    M, joints = two_link()
    q, v = np.array([D(85), 0.0]), np.array([10.0, 0.0])
    r = l2_allocate(joints, q, v, M, tc=0.01)
    assert r.layer[0] != "control" and r.stop_dist[0] > r.dist[0]
    assert "shoulder" in r.absorbing()


def test_allocator_wrapper():
    M, joints = two_link()
    a = BrakeAllocator(joints, td=0.02)
    q, v = np.zeros(2), np.array([3.0, 0.0])
    assert a.assess(q, v, M).names == ["shoulder", "wrist"]
    assert a.allocate(q, v, M).tau.shape == (2,)


def test_weights_default_and_bad():
    M, joints = two_link()
    r = l2_allocate(joints, np.zeros(2), np.array([1.0, 0.0]), M)
    assert np.all(r.weights == 1.0)
    with pytest.raises(ValueError):
        l2_allocate(joints, np.zeros(2), np.array([1.0, 0.0]), M, weights="near")
