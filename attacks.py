def attack_type(cfg):
    """The actual attack used (oscillating just wraps another attack)."""
    return cfg["osc_base"] if cfg["attack"] == "oscillating" else cfg["attack"]

def is_active(cfg, rnd):
    """Is the attack switched on in this round?"""
    if cfg["attack"] == "none":
        return False
    if cfg["attack"] == "oscillating":
        period = cfg["osc_honest_rounds"] + cfg["osc_attack_rounds"]
        return (rnd - 1) % period >= cfg["osc_honest_rounds"]
    return True

def poison_labels(y):
    """Data poisoning: the label 3 becomes 6, 0 becomes 9, and so on."""
    return 9 - y

def poison_delta(delta, cfg):
    """Model poisoning: edit the update after honest training."""
    t = attack_type(cfg)
    if t == "sign_flip":
        return -delta
    if t == "scaled_flip":
        return -cfg["scale_factor"] * delta
    return delta   # label_flip is handled during training