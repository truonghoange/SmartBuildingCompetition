"""Policy ngoài để tự kiểm tra day3_ablation.py: bọc PIDWaterResetPolicy của BTC, phải ra LB y hệt --builtin pid_water."""
from smart_buildings.baselines.pid_plus import PIDWaterResetPolicy


class SelfTestPIDWater(PIDWaterResetPolicy):
    def __init__(self, building_meta_data, action_spec, **params):
        super().__init__(building_meta_data, action_spec)
        self.params = params
