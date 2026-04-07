from gymnasium.envs.registration import register

register(
    id="TrustCalibrationEnv-v0",
    entry_point="envs.trust_env:TrustCalibrationEnv",
)