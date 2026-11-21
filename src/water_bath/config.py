"""Configuration module for water bath thermal parameters and physical constants.

All parameters adhere to the International System of Units (SI):
- Mass in kilograms (kg)
- Temperature in degrees Celsius (°C) [temperature differences identically in Kelvin (K)]
- Power in Watts (W = J/s)
- Time in seconds (s)
- Energy in Joules (J)
- Specific heat capacity in J/(kg·K)
- Overall heat loss coefficient in W/K
"""

from dataclasses import dataclass


class PhysicalConstants:
    """Standard thermophysical constants."""

    # Specific heat capacity of liquid water at ~40°C-50°C (atmospheric pressure)
    # Range is 4178 - 4184 J/(kg·K) across 20°C - 90°C.
    WATER_SPECIFIC_HEAT: float = 4184.0  # J/(kg·K)

    # Approximate density of liquid water at operating temperatures
    WATER_DENSITY: float = 1000.0  # kg/m^3


@dataclass(frozen=True)
class ThermalParameters:
    """Configurable physical parameters of the lumped-capacitance water bath system.

    Governing Differential Equation:
        m * c_p * (dT/dt) = P_heater(t) - UA * (T(t) - T_ambient)

    Attributes:
        mass_water: Mass of water in the bath, m [kg]. Must be > 0.
        c_p: Specific heat capacity of water, c_p [J/(kg·K)]. Default 4184 J/(kg·K).
        ua: Overall heat loss coefficient, UA [W/K]. Must be > 0.
            Captures convection, conduction through container walls, and radiation.
        ambient_temperature: Surrounding environmental temperature, T_ambient [°C].
    """

    mass_water: float = 1.0  # kg (e.g. 1 Litre of water)
    c_p: float = PhysicalConstants.WATER_SPECIFIC_HEAT  # J/(kg·K)
    ua: float = 5.0  # W/K (e.g. partially insulated 1-2L laboratory vessel)
    ambient_temperature: float = 25.0  # °C

    def __post_init__(self) -> None:
        """Validate physical parameters to prevent non-physical simulation states."""
        if self.mass_water <= 0.0:
            raise ValueError(f"Water mass must be strictly positive, got {self.mass_water} kg.")
        if self.c_p <= 0.0:
            raise ValueError(f"Specific heat capacity must be strictly positive, got {self.c_p} J/(kg·K).")
        if self.ua <= 0.0:
            raise ValueError(f"Heat loss coefficient UA must be strictly positive, got {self.ua} W/K.")

    @property
    def thermal_capacitance(self) -> float:
        """Total thermal capacitance C_th = m * c_p [J/K].

        Physical interpretation:
        Energy in Joules required to change the water bath temperature by 1 Kelvin.
        Higher capacitance increases system thermal inertia (slower response).
        """
        return self.mass_water * self.c_p

    @property
    def thermal_resistance(self) -> float:
        """Thermal resistance to ambient R_th = 1 / UA [K/W].

        Physical interpretation:
        Temperature gradient across boundary per Watt of heat flow.
        Higher thermal resistance corresponds to better thermal insulation.
        """
        return 1.0 / self.ua

    @property
    def thermal_time_constant(self) -> float:
        """Thermal time constant tau = R_th * C_th = (m * c_p) / UA [seconds].

        Physical interpretation:
        In a first-order linear system, tau is the time required for the system
        to reach ~63.2% of its total transition toward steady state after a step input.
        After 3*tau, the system completes ~95.0%; after 5*tau, ~99.3%.
        """
        return self.thermal_capacitance / self.ua

    def equilibrium_temperature(self, heater_power: float) -> float:
        """Calculate the theoretical asymptotic steady-state temperature [°C].

        At steady state: dT/dt = 0
            => P_heater = UA * (T_eq - T_ambient)
            => T_eq = T_ambient + (P_heater / UA)

        Args:
            heater_power: Electrical heat power input [W].

        Returns:
            Steady-state temperature in °C.
        """
        return self.ambient_temperature + (heater_power / self.ua)
