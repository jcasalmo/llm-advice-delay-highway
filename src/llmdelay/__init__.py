"""llmdelay: delayed LLM advice for a DQN driver in highway-env."""
from llmdelay.env import make_env  # noqa: F401
from llmdelay.snapshot import Snapshot, VehicleState, take_snapshot, lead_vehicle  # noqa: F401

ACTIONS = {0: "LANE_LEFT", 1: "IDLE", 2: "LANE_RIGHT", 3: "FASTER", 4: "SLOWER"}
LANE_LEFT, IDLE, LANE_RIGHT, FASTER, SLOWER = 0, 1, 2, 3, 4
