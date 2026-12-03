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