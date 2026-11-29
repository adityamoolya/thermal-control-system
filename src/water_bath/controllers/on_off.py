"""Hysteresis-based ON/OFF (bang-bang) temperature controller."""

from dataclasses import dataclass


@dataclass(frozen=True)
class OnOffParameters:
    """Configuration for a hysteresis ON/OFF controller.

    The heater switches ON when T <= setpoint - hysteresis / 2
    and switches OFF when T >= setpoint + hysteresis / 2.

    Attributes:
        setpoint: Target water temperature [°C].
        hysteresis: Total deadband width around the setpoint [°C]. Must be >= 0.
            For example, hysteresis=2.0°C around 60.0°C turns ON at <= 59.0°C
            and OFF at >= 61.0°C.
    """

    setpoint: float = 60.0
    hysteresis: float = 2.0

    def __post_init__(self) -> None:
        if self.hysteresis < 0.0:
            raise ValueError(f"Hysteresis width must be non-negative, got {self.hysteresis} °C.")

    @property
    def lower_threshold(self) -> float:
        """Temperature at or below which the heater turns ON [°C]."""
        return self.setpoint - 0.5 * self.hysteresis

    @property
    def upper_threshold(self) -> float:
        """Temperature at or above which the heater turns OFF [°C]."""
        return self.setpoint + 0.5 * self.hysteresis


class OnOffController:
    """Discrete hysteresis ON/OFF controller returning normalized command (0.0 or 1.0)."""

    def __init__(
        self,
        params: OnOffParameters | None = None,
        initial_state: bool = False,
    ) -> None:
        """Initialize controller with parameters and initial relay state."""
        self.params: OnOffParameters = params if params is not None else OnOffParameters()
        self._is_on: bool = initial_state

    @property
    def is_on(self) -> bool:
        """Current boolean state of the controller output."""
        return self._is_on

    def reset(self, initial_state: bool = False) -> None:
        """Reset controller internal relay state."""
        self._is_on = initial_state

    def set_setpoint(self, new_setpoint: float) -> None:
        """Update target setpoint while preserving hysteresis width."""
        self.params = OnOffParameters(setpoint=new_setpoint, hysteresis=self.params.hysteresis)

    def update(self, measured_temperature: float) -> float:
        """Compute normalized control output (1.0 for ON, 0.0 for OFF) given current T [°C]."""
        if measured_temperature <= self.params.lower_threshold:
            self._is_on = True
        elif measured_temperature >= self.params.upper_threshold:
            self._is_on = False
        return 1.0 if self._is_on else 0.0
