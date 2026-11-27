import numpy as np

from ecgravity.experiments import conformal_wiggle_scan, torsion_scan

EH = "Einstein-Hilbert, g -> e^(2 phi) g"
EC_LC = "Einstein-Cartan, omega = omega_LC(e^phi e)"
EC_FIXED = "Einstein-Cartan, omega held fixed (paper)"


def test_conformal_wiggles():
    ks = np.array([2.0, 4.0, 8.0, 16.0])
    r = conformal_wiggle_scan(ks)
    # letting omega follow the tetrad is exactly Einstein-Hilbert ...
    assert np.allclose(r[EH], r[EC_LC])
    # ... which runs to -infinity like -k^2 (the conformal factor problem): the gap to the
    # fixed-connection action is exactly the wrong-sign kinetic term, -c k^2 with c > 0
    assert np.all(np.diff(r[EH]) < 0)
    gap_over_k2 = (r[EH] - r[EC_FIXED]) / ks**2
    assert np.allclose(gap_over_k2, gap_over_k2[0]) and gap_over_k2[0] < 0
    # holding omega fixed removes every k dependence (the paper's observation)
    assert np.allclose(r[EC_FIXED], r[EC_FIXED][0]) and r[EC_FIXED][0] > 0


def test_torsion_directions():
    lams = np.array([0.0, 1.0, 2.0, 4.0])
    r = torsion_scan(lams)
    assert np.allclose(r["vector"], 2 + 2 * lams**2)
    assert np.allclose(r["axial"], 2 + 2 * lams**2)
    assert np.allclose(r["tensor"], 2 - lams**2)
