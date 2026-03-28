from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass, field
from typing import Deque

import cv2
import numpy as np


ROOM_TYPE_ORDER = [
    "living_room",
    "bedroom",
    "kitchen",
    "dining_room",
    "bathroom",
    "hallway",
    "office",
    "laundry_room",
    "entryway",
    "storage",
    "other",
]

ROOM_COLOR_PALETTE = [
    (239, 83, 80),
    (255, 167, 38),
    (255, 238, 88),
    (102, 187, 106),
    (38, 198, 218),
    (66, 165, 245),
    (171, 71, 188),
    (141, 110, 99),
    (236, 64, 122),
    (124, 179, 66),
]


@dataclass
class RoomObservation:
    step: int
    objects: list[str]
    room_type_scores: dict[str, float]
    predicted_type: str
    current_room_type: str
    room_relevance: float
    object_relevance: float
    search_score: float
    search_mode: str
    confidence: float
    reason: str


@dataclass
class RoomState:
    room_id: int
    color: tuple[int, int, int]
    mask: np.ndarray
    last_mask: np.ndarray
    observation_steps: list[int] = field(default_factory=list)
    observations: Deque[RoomObservation] = field(default_factory=lambda: deque(maxlen=3))
    object_counts: Counter = field(default_factory=Counter)
    aggregated_scores: dict[str, float] = field(
        default_factory=lambda: {room_type: 0.0 for room_type in ROOM_TYPE_ORDER}
    )
    confirmed_type: str = "unknown"
    current_room_type: str = "unknown"
    confidence: float = 0.0
    room_relevance: float = 0.0
    object_relevance: float = 0.0
    search_score: float = 0.0
    search_mode_hint: str = "skip"

    def update_with_observation(self, observation: RoomObservation, current_mask: np.ndarray) -> None:
        self.observation_steps.append(observation.step)
        self.observations.append(observation)
        self.mask = np.logical_or(self.mask, current_mask)
        self.last_mask = current_mask
        self.object_counts.update(observation.objects)

        score_sums = {room_type: 0.0 for room_type in ROOM_TYPE_ORDER}
        for item in self.observations:
            for room_type in ROOM_TYPE_ORDER:
                score_sums[room_type] += float(item.room_type_scores.get(room_type, 0.0))

        observation_count = max(len(self.observations), 1)
        self.aggregated_scores = {
            room_type: score_sums[room_type] / observation_count for room_type in ROOM_TYPE_ORDER
        }

        ranked = sorted(self.aggregated_scores.items(), key=lambda x: x[1], reverse=True)
        top_type, top_score = ranked[0]
        second_score = ranked[1][1] if len(ranked) > 1 else 0.0
        self.confirmed_type = top_type if len(self.observations) >= 2 and top_score >= 5.5 else "unknown"
        self.current_room_type = observation.current_room_type
        self.confidence = max(0.0, top_score - second_score)
        self.room_relevance = float(np.mean([item.room_relevance for item in self.observations]))
        self.object_relevance = float(np.mean([item.object_relevance for item in self.observations]))
        self.search_score = float(np.mean([item.search_score for item in self.observations]))
        self.search_mode_hint = observation.search_mode

    def top_objects(self, limit: int = 6) -> list[str]:
        return [name for name, _ in self.object_counts.most_common(limit)]

    def label(self) -> str:
        if self.confirmed_type != "unknown":
            room_name = self.confirmed_type
            prefix = "R"
        else:
            ranked = sorted(self.aggregated_scores.items(), key=lambda x: x[1], reverse=True)
            room_name = f"{ranked[0][0]}?" if ranked and ranked[0][1] > 0 else "tentative"
            prefix = "F"
        return f"{prefix}{self.room_id}:{room_name}"


class RoomClassificationSkill:
    def __init__(
        self,
        map_shape: tuple[int, int, int],
        history_size: int = 3,
        overlap_threshold: float = 0.12,
        association_radius_px: int = 180,
    ) -> None:
        self.map_shape = map_shape
        self.history_size = history_size
        self.overlap_threshold = overlap_threshold
        self.association_radius_px = association_radius_px
        self.reset()

    def reset(self) -> None:
        self.rooms: dict[int, RoomState] = {}
        self.current_room_id: int | None = None
        self.next_room_id = 1

    def claimed_mask(self, exclude_room_id: int | None = None) -> np.ndarray:
        return self._claimed_mask(exclude_room_id=exclude_room_id)

    def associate_room(self, current_mask: np.ndarray, agent_coords: tuple[int, int]) -> int | None:
        return self._associate_room(current_mask, agent_coords)

    def get_room(self, room_id: int | None) -> RoomState | None:
        if room_id is None:
            return None
        return self.rooms.get(room_id)

    def expand_room(self, room_id: int, expansion_mask: np.ndarray) -> RoomState:
        room = self.rooms[room_id]
        claimed_mask = self._claimed_mask(exclude_room_id=room_id)
        expansion_mask = np.logical_and(expansion_mask, ~claimed_mask)
        if np.any(expansion_mask):
            room.mask = np.logical_or(room.mask, expansion_mask)
            room.last_mask = expansion_mask
        else:
            room.last_mask = np.logical_and(room.mask, expansion_mask)
        self.current_room_id = room_id
        return room

    def _claimed_mask(self, exclude_room_id: int | None = None) -> np.ndarray:
        claimed = np.zeros(self.map_shape[:2], dtype=bool)
        for room_id, room in self.rooms.items():
            if exclude_room_id is not None and room_id == exclude_room_id:
                continue
            claimed = np.logical_or(claimed, room.mask)
        return claimed

    def apply_observation(
        self,
        room_id: int | None,
        current_mask: np.ndarray,
        agent_coords: tuple[int, int],
        parsed_response: dict,
        step: int,
    ) -> RoomState:
        claimed_mask = self._claimed_mask(exclude_room_id=room_id)
        current_mask = np.logical_and(current_mask, ~claimed_mask) if np.any(claimed_mask) else current_mask
        if not np.any(current_mask):
            current_mask = np.zeros(self.map_shape[:2], dtype=bool)
            current_mask[agent_coords[1], agent_coords[0]] = True

        if room_id is None:
            room_id = self._create_room(current_mask)

        room = self.rooms[room_id]
        room.mask = np.logical_or(room.mask, current_mask)
        room.last_mask = current_mask

        observation = RoomObservation(
            step=step,
            objects=self._normalize_objects(
                parsed_response.get("objects_in_frontier", parsed_response.get("objects", []))
            ),
            room_type_scores=self._normalize_scores(
                parsed_response.get("frontier_room_scores", parsed_response.get("room_type_scores", {}))
            ),
            predicted_type=str(
                parsed_response.get("frontier_room_type", parsed_response.get("current_room_type", "other"))
            ).strip().lower(),
            current_room_type=str(parsed_response.get("current_room_type", "unknown")).strip().lower(),
            room_relevance=self._normalize_score(parsed_response.get("frontier_room_relevance", 0.0)),
            object_relevance=self._normalize_score(parsed_response.get("frontier_object_relevance", 0.0)),
            search_score=self._normalize_score(parsed_response.get("frontier_search_score", 0.0)),
            search_mode=self._normalize_mode(parsed_response.get("frontier_search_mode", "skip")),
            confidence=float(parsed_response.get("confidence", 0.0) or 0.0),
            reason=str(parsed_response.get("reason", "")).strip(),
        )
        room.update_with_observation(observation, current_mask)
        self.current_room_id = room_id
        return room

    def render(
        self,
        base_map: np.ndarray,
        agent_coords: tuple[int, int],
        step: int,
        zoom_delta: int,
    ) -> np.ndarray:
        canvas = base_map.copy()

        for room in self.rooms.values():
            self._blend_mask(canvas, room.mask, room.color, alpha=0.35)
            if room.room_id == self.current_room_id:
                self._blend_mask(canvas, room.last_mask, room.color, alpha=0.65)
                contours, _ = cv2.findContours(room.last_mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(canvas, contours, -1, (255, 255, 255), 3)

            label_pos = self._mask_centroid(room.last_mask if room.room_id == self.current_room_id else room.mask)
            if label_pos is not None:
                cv2.putText(
                    canvas,
                    room.label(),
                    (label_pos[0] - 30, label_pos[1]),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (255, 255, 255),
                    2,
                    cv2.LINE_AA,
                )

        cv2.circle(canvas, agent_coords, 14, (255, 255, 255), -1)
        cv2.circle(canvas, agent_coords, 14, (255, 0, 0), 2)
        cv2.putText(canvas, f"step {step}", (30, 90), cv2.FONT_HERSHEY_SIMPLEX, 3, (255, 255, 255), 2, cv2.LINE_AA)

        x, y = agent_coords
        max_x, max_y = canvas.shape[1], canvas.shape[0]
        x1 = max(0, x - zoom_delta)
        x2 = min(max_x, x + zoom_delta)
        y1 = max(0, y - zoom_delta)
        y2 = min(max_y, y + zoom_delta)
        return canvas[y1:y2, x1:x2]

    def _associate_room(self, current_mask: np.ndarray, agent_coords: tuple[int, int]) -> int | None:
        best_room_id = None
        best_score = 0.0

        for room_id, room in self.rooms.items():
            if room.mask[agent_coords[1], agent_coords[0]]:
                return room_id

            intersection = np.logical_and(room.mask, current_mask).sum()
            union = np.logical_or(room.mask, current_mask).sum()
            iou = intersection / union if union > 0 else 0.0

            centroid = self._mask_centroid(room.mask)
            if centroid is None:
                continue
            distance = np.linalg.norm(np.array(centroid) - np.array(agent_coords))
            distance_bonus = 1.0 if distance < self.association_radius_px else 0.0
            score = iou + 0.05 * distance_bonus

            if score > best_score:
                best_score = score
                best_room_id = room_id

        if best_score >= self.overlap_threshold:
            return best_room_id
        return None

    def _create_room(self, current_mask: np.ndarray) -> int:
        room_id = self.next_room_id
        color = ROOM_COLOR_PALETTE[(room_id - 1) % len(ROOM_COLOR_PALETTE)]
        self.rooms[room_id] = RoomState(
            room_id=room_id,
            color=color,
            mask=current_mask.copy(),
            last_mask=current_mask.copy(),
            observations=deque(maxlen=self.history_size),
        )
        self.next_room_id += 1
        return room_id

    @staticmethod
    def _normalize_objects(raw_objects) -> list[str]:
        if not isinstance(raw_objects, list):
            return []
        cleaned = []
        for item in raw_objects:
            text = str(item).strip().lower().replace(" ", "_")
            if text and text not in cleaned:
                cleaned.append(text)
        return cleaned

    @staticmethod
    def _normalize_scores(raw_scores) -> dict[str, float]:
        scores = {room_type: 0.0 for room_type in ROOM_TYPE_ORDER}
        if not isinstance(raw_scores, dict):
            return scores
        for room_type, value in raw_scores.items():
            key = str(room_type).strip().lower().replace(" ", "_")
            if key in scores:
                try:
                    scores[key] = float(value)
                except (TypeError, ValueError):
                    scores[key] = 0.0
        return scores

    @staticmethod
    def _normalize_score(raw_value) -> float:
        try:
            return float(raw_value)
        except (TypeError, ValueError):
            return 0.0

    @staticmethod
    def _normalize_mode(raw_mode) -> str:
        mode = str(raw_mode).strip().lower()
        if mode in {"focused", "standard", "glance", "skip"}:
            return mode
        return "skip"

    @staticmethod
    def _mask_centroid(mask: np.ndarray) -> tuple[int, int] | None:
        ys, xs = np.where(mask)
        if len(xs) == 0:
            return None
        return int(np.mean(xs)), int(np.mean(ys))

    @staticmethod
    def _blend_mask(image: np.ndarray, mask: np.ndarray, color: tuple[int, int, int], alpha: float) -> None:
        for channel in range(3):
            image[:, :, channel] = np.where(
                mask,
                (image[:, :, channel] * (1 - alpha) + color[channel] * alpha).astype(np.uint8),
                image[:, :, channel],
            )
