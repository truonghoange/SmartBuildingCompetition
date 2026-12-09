"""Day 11 candidate using zone temperature quantiles."""

import numpy as np

from .rule_pid import Precondition60PID


class OccupiedQuantilePID(Precondition60PID):
    """Use the 15th/85th percentiles during comfort and preconditioning."""

    QUANTILE = 0.85

    @property
    def name(self) -> str:
        return "pid_precondition_60_occ_q85"

    def _ahu_error(self, obs: np.ndarray, ctrl, low: float, high: float) -> float:
        if not (obs[self.now_idx] > 0.5 or obs[self.soon_idx] > 0.5):
            return super()._ahu_error(obs, ctrl, low, high)

        temps = [self._denormalize_zone_temp(obs[i]) for i in ctrl["zone_obs_indices"]]
        if not temps:
            return 0.0

        cold, hot = np.quantile(temps, [1.0 - self.QUANTILE, self.QUANTILE])
        cold_error = self._deadband_error(float(cold), low, high)
        hot_error = self._deadband_error(float(hot), low, high)
        return cold_error if abs(cold_error) >= abs(hot_error) else hot_error
