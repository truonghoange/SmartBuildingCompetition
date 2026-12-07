from smart_buildings.baselines.pid_plus import PIDWaterResetPolicy


class SensorBandPID(PIDWaterResetPolicy):
    USE_SENSOR_BAND = True
    USE_WORST_ZONE = False  

    @property
    def name(self) -> str:
        return "pid_sensor_band"

class SensorBandWorstZonePID(SensorBandPID):
    USE_WORST_ZONE = True

    @property
    def name(self) -> str:
        return "pid_sensor_band_worst_zone"

class WorstZonePID(PIDWaterResetPolicy):
    USE_SENSOR_BAND = False
    USE_WORST_ZONE = True

    @property
    def name(self) -> str:
        return "pid_worst_zone"

class NoSetbackPID(PIDWaterResetPolicy):
    USE_SENSOR_BAND = False
    USE_WORST_ZONE = False

    def __init__(self, building_meta_data, action_spec):
        super().__init__(
            building_meta_data=building_meta_data,
            action_spec=action_spec,
        )
        self.eco_temp_window = self.comfort_temp_window

    @property
    def name(self) -> str:
        return "pid_no_setback"


class NoSetbackWorstZonePID(NoSetbackPID):
    USE_WORST_ZONE = True

    @property
    def name(self) -> str:
        return "pid_no_setback_worst_zone"

class InnerMarginPID(NoSetbackPID):
    MARGIN_K = 0.3

    def __init__(self, building_meta_data, action_spec):
        super().__init__(building_meta_data, action_spec)
        low, high = self.comfort_temp_window
        inner_band = (low + self.MARGIN_K, high - self.MARGIN_K)

        self.comfort_temp_window = inner_band
        self.eco_temp_window = inner_band

    @property
    def name(self):
        return "pid_no_setback_margin_03"

class Precondition60PID(PIDWaterResetPolicy):
    def __init__(self, building_meta_data, action_spec):
        super().__init__(building_meta_data, action_spec)
        self.now_idx = self.field_names.index("comfort_mode_now")
        self.soon_idx = self.field_names.index("comfort_mode_soon")

    @property
    def name(self):
        return "pid_precondition_60"

    def get_action(self, obs):
        in_comfort_mode = obs[self.now_idx] > 0.5
        soon_in_comfort_mode = obs[self.soon_idx] > 0.5

        if in_comfort_mode or not soon_in_comfort_mode:
            return super().get_action(obs)

        original_eco_band = self.eco_temp_window
        self.eco_temp_window = self.comfort_temp_window
        try:
            return super().get_action(obs)
        finally:
            self.eco_temp_window = original_eco_band