"""Joint-space computed-torque controllers that use any model from ``models.py``.

Commanded acceleration (outer loop, identical for every model):

    a_cmd = qdd_ref + Kd (qd_ref - qd) + Kp wrap(q_ref - q),   Kp = wn^2, Kd = 2 zeta wn

Inner loop (the model), two variants:

* ``classic``:   tau = ID_model(q, qd, a_cmd)
  The textbook law (Assignment 3). It assumes tau acts continuously. Here the plant is sampled:
  tau is held for 10 ms, and the elbow and wrist are damping-dominated (M/D ~ 1e-3 and 6e-5 s
  << 10 ms). Within one step their velocity relaxes to (tau - g - c)/D, so the inertial term
  M a_cmd changes the velocity by only (M/D) a_cmd instead of dt a_cmd, and feedback is
  almost lost on these joints.

* ``sampled`` (default):   tau = ID_model(q, qd + dt a_cmd, a_cmd)
  The same inverse dynamics, but evaluated at the velocity the joint should reach at the end
  of the hold interval (backward Euler over one control step). For a damping-dominated joint
  this gives qd_{k+1} ~ qd_k + dt a_cmd, which is exactly what the outer loop asks for. For an
  inertia-dominated joint it reduces to the classic law plus a small O(dt) correction.

The torque is clipped to the actuator limits |tau| <= gear = [12, 8, 4, 2] N*m.

Baseline controller family, all with the same per-joint gains and the same metrics:
``FeedbackController`` (P, PI, PD, PID with anti-windup) and ``PDWithModelController``
(PD + model gravity compensation, or PD + inverse-dynamics feedforward).
"""

import numpy as np

from .common import CONTROL_DT, GEAR, wrap_angle


def gains(wn=15.0, zeta=1.0):
    wn = np.broadcast_to(np.asarray(wn, float), (4,)).copy()
    return wn ** 2, 2 * zeta * wn


class ComputedTorqueController:
    def __init__(self, model, wn=15.0, zeta=1.0, variant="sampled", dt=CONTROL_DT):
        if variant not in ("classic", "sampled"):
            raise ValueError("variant must be 'classic' or 'sampled'")
        self.model = model
        self.Kp, self.Kd = gains(wn, zeta)
        self.variant = variant
        self.dt = dt
        self.name = model.name if variant == "sampled" else f"{model.name} (classic CT)"

    def command(self, q, qd, q_ref, qd_ref, qdd_ref):
        """Batched: all arguments (B, 4). Returns (tau_clipped, tau_unclipped)."""
        e = wrap_angle(q_ref - q)
        a_cmd = qdd_ref + self.Kd * (qd_ref - qd) + self.Kp * e
        v = qd + self.dt * a_cmd if self.variant == "sampled" else qd
        tau = np.atleast_2d(self.model.inverse_dynamics(q, v, a_cmd))
        return np.clip(tau, -GEAR, GEAR), tau


class FeedbackController:
    """Model-free joint-space feedback: tau = Kp e + Ki * integral(e) + Kd edot.

    ``terms`` selects the active terms among ``"p"``, ``"pi"``, ``"pd"`` and ``"pid"``
    (``"p"`` is always required). Gains keep the same per-joint actuator scaling as the
    original PD baseline: Kp = 2 * gear, Kd = 0.1 * gear, Ki = 1 * gear (an integral time
    Kp / Ki of 2 s). ``e = wrap(q_ref - q)`` and ``edot = qd_ref - qd``.

    The integral term uses conditional anti-windup (it stops accumulating while the
    torque is saturated and the error still pushes in the same direction) and is capped
    so that the integral contribution alone can never exceed the actuator limit.
    ``reset`` is called by the tracking loop at the start of every run; the state is
    per batch element, because all trajectories are stepped together.
    """

    _NAMES = {"p": "P only", "pi": "PI", "pd": "PD only", "pid": "PID"}

    def __init__(self, terms="pd", kp_scale=2.0, ki_scale=1.0, kd_scale=0.1, dt=CONTROL_DT):
        key = terms.lower()
        if set(key) - set("pid") or "p" not in key:
            raise ValueError("terms must be a subset of 'pid' containing 'p'")
        self.terms = "p" + ("i" if "i" in key else "") + ("d" if "d" in key else "")
        self.Kp = kp_scale * GEAR
        self.Ki = ki_scale * GEAR if "i" in self.terms else np.zeros_like(GEAR)
        self.Kd = kd_scale * GEAR if "d" in self.terms else np.zeros_like(GEAR)
        self.dt = dt
        self.integral = None
        self.name = self._NAMES[self.terms]
        self.variant = self.terms
        self.model = None

    def reset(self, batch_size):
        self.integral = np.zeros((int(batch_size), len(GEAR)))

    def command(self, q, qd, q_ref, qd_ref, qdd_ref):
        e = wrap_angle(q_ref - q)
        ed = qd_ref - qd
        if self.integral is None or self.integral.shape[0] != e.shape[0]:
            self.reset(e.shape[0])
        tau = self.Kp * e + self.Kd * ed
        if self.Ki.any():
            tau = tau + self.Ki * self.integral
        tau_clipped = np.clip(tau, -GEAR, GEAR)
        if self.Ki.any():
            winding = (np.abs(tau) >= GEAR) & (np.sign(e) == np.sign(tau))
            self.integral = np.where(winding, self.integral, self.integral + e * self.dt)
            self.integral = np.clip(self.integral, -GEAR / self.Ki, GEAR / self.Ki)
        return tau_clipped, tau


class PDController(FeedbackController):
    """Model-free PD reference: tau = Kp e + Kd edot (Kp = 2 * gear, Kd = 0.1 * gear)."""

    def __init__(self, kp_scale=2.0, kd_scale=0.1):
        super().__init__("pd", kp_scale=kp_scale, kd_scale=kd_scale)


class PDWithModelController:
    """PD feedback plus one model term, evaluated through the shared inverse-dynamics API.

    ``term="gravity"``:      tau = Kp e + Kd edot + g_model(q), where g = ID(q, 0, 0)
                            (the Coriolis vector and the damping force both vanish there).
    ``term="feedforward"``:  tau = Kp e + Kd edot + ID_model(q_ref, qd_ref, qdd_ref).

    Gains are the same as the PD baseline, so the only difference from ``PDController``
    is the model term.
    """

    def __init__(self, model, term="gravity", kp_scale=2.0, kd_scale=0.1):
        if term not in ("gravity", "feedforward"):
            raise ValueError("term must be 'gravity' or 'feedforward'")
        self.model = model
        self.term = term
        self.Kp, self.Kd = kp_scale * GEAR, kd_scale * GEAR
        self.variant = "pd+gravity" if term == "gravity" else "pd+ff"
        self.name = f"PD + {term} ({model.name})"

    def command(self, q, qd, q_ref, qd_ref, qdd_ref):
        e = wrap_angle(q_ref - q)
        ed = qd_ref - qd
        if self.term == "gravity":
            ff = self.model.inverse_dynamics(q, np.zeros_like(q), np.zeros_like(q))
        else:
            ff = self.model.inverse_dynamics(q_ref, qd_ref, qdd_ref)
        tau = self.Kp * e + self.Kd * ed + np.atleast_2d(ff)
        return np.clip(tau, -GEAR, GEAR), tau
