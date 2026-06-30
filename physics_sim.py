"""
3D view double-pendulum simulator with realistic quadratic air resistance.

Run:
    python physics_sim.py

Required packages:
    pip install numpy matplotlib

Controls:
    - upper start speed: initial angular velocity of the upper arm
    - lower start speed: initial angular velocity of the lower arm
    - time scale: simulation playback speed
    - Reset: restart using the current speed sliders
    - Pause/Start: pause or resume the animation
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math

import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.widgets import Button, Slider
import numpy as np


@dataclass
class Parameters:
    upper_mass: float = 1.0
    lower_mass: float = 1.0
    upper_length: float = 1.1
    lower_length: float = 1.1
    gravity: float = 9.80665
    air_density: float = 1.225
    drag_coefficient: float = 0.47
    bob_radius: float = 0.08

    @property
    def bob_area(self) -> float:
        return math.pi * self.bob_radius**2


P = Parameters()
BASE_DT = 1.0 / 240.0
TRACE_SECONDS = 20.0
TRACE_MAXLEN = int(TRACE_SECONDS / BASE_DT)


def bob_positions(theta1: float, theta2: float) -> tuple[np.ndarray, np.ndarray]:
    """Return bob positions in a 3D coordinate system, y being vertical."""
    r1 = np.array([
        P.upper_length * math.sin(theta1),
        -P.upper_length * math.cos(theta1),
        0.0,
    ])
    r2 = r1 + np.array([
        P.lower_length * math.sin(theta2),
        -P.lower_length * math.cos(theta2),
        0.0,
    ])
    return r1, r2


def bob_velocities(theta1: float, omega1: float, theta2: float, omega2: float) -> tuple[np.ndarray, np.ndarray]:
    v1 = np.array([
        P.upper_length * math.cos(theta1) * omega1,
        P.upper_length * math.sin(theta1) * omega1,
        0.0,
    ])
    v2 = v1 + np.array([
        P.lower_length * math.cos(theta2) * omega2,
        P.lower_length * math.sin(theta2) * omega2,
        0.0,
    ])
    return v1, v2


def air_drag_force(velocity: np.ndarray) -> np.ndarray:
    speed = float(np.linalg.norm(velocity))
    if speed == 0.0:
        return np.zeros(3)
    return -0.5 * P.air_density * P.drag_coefficient * P.bob_area * speed * velocity


def derivatives(state: np.ndarray) -> np.ndarray:
    theta1, omega1, theta2, omega2 = state
    delta = theta1 - theta2
    sin_delta = math.sin(delta)
    cos_delta = math.cos(delta)

    v1, v2 = bob_velocities(theta1, omega1, theta2, omega2)
    drag1 = air_drag_force(v1)
    drag2 = air_drag_force(v2)

    # Generalized torque from drag: Q = sum(force dot position_derivative).
    dr1_dtheta1 = np.array([
        P.upper_length * math.cos(theta1),
        P.upper_length * math.sin(theta1),
        0.0,
    ])
    dr2_dtheta1 = dr1_dtheta1
    dr2_dtheta2 = np.array([
        P.lower_length * math.cos(theta2),
        P.lower_length * math.sin(theta2),
        0.0,
    ])
    q1 = float(np.dot(drag1, dr1_dtheta1) + np.dot(drag2, dr2_dtheta1))
    q2 = float(np.dot(drag2, dr2_dtheta2))

    m1 = P.upper_mass
    m2 = P.lower_mass
    l1 = P.upper_length
    l2 = P.lower_length

    mass_matrix = np.array([
        [(m1 + m2) * l1**2, m2 * l1 * l2 * cos_delta],
        [m2 * l1 * l2 * cos_delta, m2 * l2**2],
    ])
    force_vector = np.array([
        q1 - m2 * l1 * l2 * sin_delta * omega2**2 - (m1 + m2) * P.gravity * l1 * math.sin(theta1),
        q2 + m2 * l1 * l2 * sin_delta * omega1**2 - m2 * P.gravity * l2 * math.sin(theta2),
    ])
    alpha1, alpha2 = np.linalg.solve(mass_matrix, force_vector)
    return np.array([omega1, alpha1, omega2, alpha2], dtype=float)


def rk4_step(state: np.ndarray, dt: float) -> np.ndarray:
    k1 = derivatives(state)
    k2 = derivatives(state + 0.5 * dt * k1)
    k3 = derivatives(state + 0.5 * dt * k2)
    k4 = derivatives(state + dt * k3)
    return state + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)


class DoublePendulumSimulation:
    def __init__(self) -> None:
        self.state = np.array([math.radians(118.0), 0.0, math.radians(-42.0), 0.0])
        self.time = 0.0
        self.running = True
        self.trace: deque[np.ndarray] = deque(maxlen=TRACE_MAXLEN)

        self.figure = plt.figure(figsize=(12, 8))
        self.figure.canvas.manager.set_window_title("Double Pendulum 3D Physics Simulator")

        self.scene = self.figure.add_axes([0.05, 0.20, 0.66, 0.75], projection="3d")
        self.panel = self.figure.add_axes([0.75, 0.47, 0.22, 0.40])
        self.panel.axis("off")

        self.upper_speed_axis = self.figure.add_axes([0.12, 0.105, 0.52, 0.025])
        self.lower_speed_axis = self.figure.add_axes([0.12, 0.065, 0.52, 0.025])
        self.time_axis = self.figure.add_axes([0.12, 0.025, 0.52, 0.025])
        self.upper_speed = Slider(self.upper_speed_axis, "upper start speed", -8.0, 8.0, valinit=0.0, valstep=0.1)
        self.lower_speed = Slider(self.lower_speed_axis, "lower start speed", -8.0, 8.0, valinit=0.0, valstep=0.1)
        self.time_scale = Slider(self.time_axis, "time scale", 0.1, 4.0, valinit=1.0, valstep=0.1)

        self.reset_axis = self.figure.add_axes([0.75, 0.31, 0.10, 0.045])
        self.pause_axis = self.figure.add_axes([0.87, 0.31, 0.10, 0.045])
        self.reset_button = Button(self.reset_axis, "Reset")
        self.pause_button = Button(self.pause_axis, "Pause")
        self.reset_button.on_clicked(self.reset)
        self.pause_button.on_clicked(self.toggle_pause)

        self.rod_line, = self.scene.plot([], [], [], color="#222222", linewidth=3)
        self.upper_bob, = self.scene.plot([], [], [], marker="o", markersize=12, color="#2878b5")
        self.lower_bob, = self.scene.plot([], [], [], marker="o", markersize=15, color="#d1495b")
        self.trace_line, = self.scene.plot([], [], [], color="#d1495b", linewidth=1.2, alpha=0.65)
        self.status_text = self.panel.text(0.0, 1.0, "", va="top", family="monospace", fontsize=10)

        self.configure_scene()
        self.reset(None)

    def configure_scene(self) -> None:
        limit = P.upper_length + P.lower_length + 0.25
        self.scene.set_xlim(-limit, limit)
        self.scene.set_ylim(-limit, limit)
        self.scene.set_zlim(-limit, limit)
        self.scene.set_xlabel("x")
        self.scene.set_ylabel("vertical y")
        self.scene.set_zlabel("z")
        self.scene.view_init(elev=22, azim=-62)
        self.scene.set_title("Double Pendulum: Chaos with Realistic Air Drag")
        self.scene.grid(True, alpha=0.35)

    def reset(self, _event) -> None:
        self.state = np.array([
            math.radians(118.0),
            float(self.upper_speed.val),
            math.radians(-42.0),
            float(self.lower_speed.val),
        ], dtype=float)
        self.time = 0.0
        self.trace.clear()
        self.running = True
        self.pause_button.label.set_text("Pause")
        self.draw()

    def toggle_pause(self, _event) -> None:
        self.running = not self.running
        self.pause_button.label.set_text("Pause" if self.running else "Start")

    def total_energy(self) -> float:
        theta1, omega1, theta2, omega2 = self.state
        r1, r2 = bob_positions(theta1, theta2)
        v1, v2 = bob_velocities(theta1, omega1, theta2, omega2)
        kinetic = 0.5 * P.upper_mass * float(np.dot(v1, v1)) + 0.5 * P.lower_mass * float(np.dot(v2, v2))
        potential = P.upper_mass * P.gravity * r1[1] + P.lower_mass * P.gravity * r2[1]
        return kinetic + potential

    def draw(self) -> None:
        r1, r2 = bob_positions(self.state[0], self.state[2])
        x_values = [0.0, r1[0], r2[0]]
        y_values = [0.0, r1[1], r2[1]]
        z_values = [0.0, r1[2], r2[2]]

        self.rod_line.set_data(x_values, y_values)
        self.rod_line.set_3d_properties(z_values)
        self.upper_bob.set_data([r1[0]], [r1[1]])
        self.upper_bob.set_3d_properties([r1[2]])
        self.lower_bob.set_data([r2[0]], [r2[1]])
        self.lower_bob.set_3d_properties([r2[2]])

        if self.trace:
            trace_array = np.array(self.trace)
            self.trace_line.set_data(trace_array[:, 0], trace_array[:, 1])
            self.trace_line.set_3d_properties(trace_array[:, 2])

        self.status_text.set_text(
            "time:        {:6.2f} s\n"
            "theta upper: {:6.1f} deg\n"
            "theta lower: {:6.1f} deg\n"
            "omega upper: {:6.2f} rad/s\n"
            "omega lower: {:6.2f} rad/s\n"
            "energy:      {:6.2f} J\n\n"
            "Air drag model\n"
            "rho:         {:6.3f} kg/m^3\n"
            "Cd sphere:   {:6.2f}\n"
            "bob radius:  {:6.2f} m".format(
                self.time,
                math.degrees(self.state[0]),
                math.degrees(self.state[2]),
                self.state[1],
                self.state[3],
                self.total_energy(),
                P.air_density,
                P.drag_coefficient,
                P.bob_radius,
            )
        )

    def update(self, _frame):
        if self.running:
            steps = max(1, int(4 * self.time_scale.val))
            dt = BASE_DT * self.time_scale.val / steps
            for _ in range(steps):
                self.state = rk4_step(self.state, dt)
                self.time += dt
                _, lower_position = bob_positions(self.state[0], self.state[2])
                self.trace.append(lower_position)

        self.draw()
        return self.rod_line, self.upper_bob, self.lower_bob, self.trace_line, self.status_text

    def run(self) -> None:
        self.animation = FuncAnimation(
            self.figure,
            self.update,
            interval=16,
            blit=False,
            cache_frame_data=False,
        )
        plt.show()


if __name__ == "__main__":
    DoublePendulumSimulation().run()
