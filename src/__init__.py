def get_config() -> dict:
    """Lightweight in-repo configuration until a full config system is added.
    Returns a nested dict with defaults.
    """
    return {
        "mitigation": {
            "enabled": True,
            "abstention_threshold": 0.15,
            "use_multi_model_agreement": False,
        },
        "clip": {
            "model_name": "openai/clip-vit-base-patch32",
        },
        "knowledge": {
            "path": None,
        },
    }


