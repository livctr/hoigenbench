"""Body anatomy maps for SOMA-X link names (CONTRACT §3): hands (palm, phalanges, distal links, MCP knuckles), arms,
pelvis, legs, torso. Rubrics refer to body parts through these maps, never through raw link names, so a different
skeleton only needs a new map.
"""
from __future__ import annotations

from dataclasses import dataclass, field

FINGERS = ("thumb", "index", "middle", "ring", "little")
LONG_FINGERS = ("index", "middle", "ring", "little")
SIDE_NAMES = {"L": "Left", "R": "Right", "Left": "Left", "Right": "Right"}


@dataclass(frozen=True)
class HandMap:
    side: str                                   # "L" | "R"
    palm: str                                   # the wrist/palm link
    fingers: dict[str, tuple[str, ...]]         # finger -> phalanges, proximal -> distal
    mcp_index: str                              # link whose frame origin is the index MCP knuckle
    mcp_little: str                             # ... little-finger MCP knuckle
    forearm: str
    upper_arm: str
    shoulder: str = ""

    @property
    def wrist(self) -> str:
        return self.palm

    def distal(self, finger: str) -> str:
        return self.fingers[finger][-1]

    def phalanges(self, finger: str | None = None) -> list[str]:
        if finger is not None:
            return list(self.fingers[finger])
        return [l for f in FINGERS for l in self.fingers[f]]

    def non_distal(self) -> list[str]:
        return [l for f in FINGERS for l in self.fingers[f][:-1]]

    @property
    def links(self) -> list[str]:
        """Palm + all phalanges: what 'the hand touches X' means."""
        return [self.palm] + self.phalanges()

    def finger_of(self, link: str) -> str | None:
        for f, ls in self.fingers.items():
            if link in ls:
                return f
        return None


def soma_hand(side: str) -> HandMap:
    s = SIDE_NAMES[side]
    p = f"{s}Hand"
    fingers = {
        "thumb": (f"{p}Thumb1", f"{p}Thumb2", f"{p}Thumb3"),
        "index": (f"{p}Index2", f"{p}Index3", f"{p}Index4"),
        "middle": (f"{p}Middle2", f"{p}Middle3", f"{p}Middle4"),
        "ring": (f"{p}Ring2", f"{p}Ring3", f"{p}Ring4"),
        "little": (f"{p}Pinky2", f"{p}Pinky3", f"{p}Pinky4"),
    }
    return HandMap(side="L" if s == "Left" else "R", palm=p, fingers=fingers, mcp_index=f"{p}Index2",
                   mcp_little=f"{p}Pinky2", forearm=f"{s}ForeArm", upper_arm=f"{s}Arm", shoulder=f"{s}Shoulder")


@dataclass(frozen=True)
class BodyMap:
    pelvis: str
    torso: tuple[str, ...]
    head: tuple[str, ...]
    hands: dict[str, HandMap] = field(default_factory=dict)
    legs: dict[str, tuple[str, ...]] = field(default_factory=dict)     # side -> thigh, shin, foot, toe
    thighs: dict[str, str] = field(default_factory=dict)

    def hand(self, side: str) -> HandMap:
        return self.hands["L" if SIDE_NAMES[side] == "Left" else "R"]

    def arm_links(self, side: str) -> list[str]:
        h = self.hand(side)
        return [h.shoulder, h.upper_arm, h.forearm]

    def leg_links(self, side: str | None = None) -> list[str]:
        sides = ["L", "R"] if side is None else ["L" if SIDE_NAMES[side] == "Left" else "R"]
        return [l for s in sides for l in self.legs[s]]


def soma_body() -> BodyMap:
    return BodyMap(
        pelvis="Hips",
        torso=("Spine1", "Spine2", "Chest"),
        head=("Neck1", "Neck2", "Head"),
        hands={"L": soma_hand("L"), "R": soma_hand("R")},
        legs={"L": ("LeftLeg", "LeftShin", "LeftFoot", "LeftToeBase"),
              "R": ("RightLeg", "RightShin", "RightFoot", "RightToeBase")},
        thighs={"L": "LeftLeg", "R": "RightLeg"},
    )


SOMA = soma_body()
