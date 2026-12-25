from dataclasses import dataclass, field

@dataclass
class BinaryKnob:
    name: str
    low_label: str
    high_label: str
    value: float = 0.5

    def set(self, v: float):
        self.value = float(max(0.0, min(1.0, v)))

    def shift(self, delta: float):
        self.set(self.value + delta)

    def __repr__(self):
        return f"<{self.name}={self.value:.3f} ({self.low_label}↔{self.high_label})>"

def default_knobs():
    return {
        "X": BinaryKnob("X.physics", "dark", "bright"),
        "Y": BinaryKnob("Y.math", "chaos", "geometry"),
        "Z": BinaryKnob("Z.cognition", "absurd", "semantic"),
    }
