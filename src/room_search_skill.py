from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from room_skill import RoomState


@dataclass
class RoomSurveySnapshot:
    event: str = "inactive"
    active: bool = False
    room_id: int | None = None
    room_type: str = "unknown"
    survey_mode: str = "inactive"
    total_score: float = 0.0
    room_score: float = 0.0
    object_score: float = 0.0
    steps_used: int = 0
    max_steps_budget: int = 0
    stagnant_steps: int = 0
    object_stagnant_steps: int = 0
    coverage_gain: int = 0
    new_objects: list[str] = field(default_factory=list)
    feedback: str = "NONE"
    memory_summary: str = "NONE"
    subtask_override: str | None = None
    should_expand_room: bool = False
    allowed_mask: np.ndarray | None = None
    finish_reason: str = "NONE"


@dataclass
class RoomSurveySession:
    room_id: int
    room_type: str
    survey_mode: str
    goal: str
    total_score: float
    room_score: float
    object_score: float
    max_steps_budget: int
    started_step: int
    coverage_mask: np.ndarray
    seen_objects: set[str]
    steps_used: int = 0
    stagnant_steps: int = 0
    object_stagnant_steps: int = 0
    memory_lines: list[str] = field(default_factory=list)
    last_visible_mask: np.ndarray | None = None


class RoomSearchSkill:
    def __init__(
        self,
        map_shape: tuple[int, int] | None = None,
        relevance_threshold: float = 6.5,
        min_steps: int = 2,
        max_steps: int = 5,
        coverage_patience: int = 2,
        object_patience: int = 2,
        min_new_pixels: int = 500,
    ) -> None:
        self.relevance_threshold = relevance_threshold
        self.min_steps = min_steps
        self.max_steps = max_steps
        self.coverage_patience = coverage_patience
        self.object_patience = object_patience
        self.min_new_pixels = min_new_pixels
        self.map_shape = map_shape
        self.reset()

    def reset(self) -> None:
        self.active_session: RoomSurveySession | None = None
        self.completed_memory: dict[int, str] = {}
        self.surveyed_mask = np.zeros(self.map_shape, dtype=bool) if self.map_shape is not None else None

    def active_room_id(self) -> int | None:
        return None if self.active_session is None else self.active_session.room_id

    def cancel_active(self, reason: str) -> RoomSurveySnapshot:
        if self.active_session is None:
            return RoomSurveySnapshot(
                event="inactive",
                active=False,
                feedback="No active survey to cancel.",
                finish_reason=reason,
            )
        return self._finish_session(self.active_session, reason)

    def _room_type_for(self, room_state: RoomState) -> str:
        if room_state.confirmed_type != "unknown":
            return room_state.confirmed_type
        ranked = sorted(room_state.aggregated_scores.items(), key=lambda item: item[1], reverse=True)
        return ranked[0][0] if ranked else "unknown"

    def evaluate_room(self, room_state: RoomState, goal: str) -> tuple[float, float, float]:
        room_score = float(room_state.room_relevance)
        object_score = float(room_state.object_relevance)
        total_score = float(room_state.search_score)
        return total_score, room_score, object_score

    def _build_subtask(self, room_type: str, goal: str, survey_mode: str) -> str:
        if survey_mode == "focused":
            return (
                f"Quickly but thoroughly search the {room_type} for the {goal}. "
                f"Stay inside the {room_type}, inspect unseen corners and likely furniture locations, and only leave after coverage growth clearly slows down."
            )
        if survey_mode == "standard":
            return (
                f"Quickly scan the {room_type} for clues about the {goal}. "
                f"Stay inside the {room_type}, sweep the visible corners and large furniture, and avoid leaving before the room is reasonably covered."
            )
        return (
            f"Briefly survey the {room_type} before moving on. "
            f"Stay inside the {room_type}, look around the nearby corners and fixtures, and stop once you have a quick understanding of the room."
        )

    def _choose_survey_mode(self, room_state: RoomState, goal: str, total_score: float, room_score: float, object_score: float) -> tuple[str, int]:
        mode_hint = str(room_state.search_mode_hint).strip().lower()
        if mode_hint == "focused":
            return "focused", self.max_steps
        if mode_hint == "standard":
            return "standard", max(self.min_steps + 1, min(self.max_steps - 1, self.min_steps + 2))
        if mode_hint == "glance":
            return "glance", max(2, self.min_steps)
        if mode_hint == "skip" and total_score >= 2.5:
            return "glance", max(2, self.min_steps)

        if total_score >= self.relevance_threshold or room_score >= 7.0 or object_score >= 5.0:
            return "focused", self.max_steps
        if total_score >= max(3.5, self.relevance_threshold - 2.0):
            return "standard", max(self.min_steps + 1, min(self.max_steps - 1, self.min_steps + 2))
        return "glance", max(2, self.min_steps)

    def _min_commitment_steps(self, session: RoomSurveySession) -> int:
        if session.survey_mode == "focused":
            return min(session.max_steps_budget, max(self.min_steps, 3))
        if session.survey_mode == "standard":
            return min(session.max_steps_budget, max(self.min_steps, 2))
        return min(session.max_steps_budget, 2)

    def _finish_session(self, session: RoomSurveySession, reason: str) -> RoomSurveySnapshot:
        memory_summary = " ".join(session.memory_lines[-3:]) if session.memory_lines else "NONE"
        self.completed_memory[session.room_id] = memory_summary
        if self.surveyed_mask is not None:
            self.surveyed_mask = np.logical_or(self.surveyed_mask, session.coverage_mask)
        snapshot = RoomSurveySnapshot(
            event="finish",
            active=False,
            room_id=session.room_id,
            room_type=session.room_type,
            survey_mode=session.survey_mode,
            total_score=session.total_score,
            room_score=session.room_score,
            object_score=session.object_score,
            steps_used=session.steps_used,
            max_steps_budget=session.max_steps_budget,
            stagnant_steps=session.stagnant_steps,
            object_stagnant_steps=session.object_stagnant_steps,
            feedback=f"Finished quick survey of the {session.room_type}: {reason}.",
            memory_summary=memory_summary,
            finish_reason=reason,
            allowed_mask=session.coverage_mask,
        )
        self.active_session = None
        return snapshot

    def update(self, room_state: RoomState | None, current_mask: np.ndarray | None, goal: str, step: int) -> RoomSurveySnapshot:
        if room_state is None or current_mask is None:
            if self.active_session is not None:
                return self._finish_session(self.active_session, "lost the target survey region")
            return RoomSurveySnapshot(
                event="inactive",
                active=False,
                feedback="No new room trigger at this step.",
            )

        room_type = self._room_type_for(room_state)
        total_score, room_score, object_score = self.evaluate_room(room_state, goal)
        visible_mask = np.logical_and(current_mask, room_state.mask) if np.any(room_state.mask) else current_mask
        visible_mask = visible_mask if np.any(visible_mask) else current_mask
        current_objects = set(room_state.top_objects(limit=12))
        transition_feedback = ""

        if self.active_session is not None and self.active_session.room_id != room_state.room_id:
            finished_snapshot = self._finish_session(self.active_session, "left the room before the survey finished")
            transition_feedback = finished_snapshot.feedback

        if self.active_session is None:
            if room_state.room_id in self.completed_memory:
                return RoomSurveySnapshot(
                    event="inactive",
                    active=False,
                    room_id=room_state.room_id,
                    room_type=room_type,
                    survey_mode="completed",
                    total_score=round(total_score, 2),
                    room_score=round(room_score, 2),
                    object_score=round(object_score, 2),
                    feedback="This room has already been surveyed once in the current episode.",
                    memory_summary=self.completed_memory.get(room_state.room_id, "NONE"),
                )

            if room_state.search_mode_hint == "skip" and total_score < 2.5:
                memory_summary = (
                    f"Detected {room_type} but skipped quick search because relevance is low "
                    f"(room {room_score:.1f}, objects {object_score:.1f}, total {total_score:.1f})."
                )
                return RoomSurveySnapshot(
                    event="inactive",
                    active=False,
                    room_id=room_state.room_id,
                    room_type=room_type,
                    survey_mode="skip",
                    total_score=round(total_score, 2),
                    room_score=round(room_score, 2),
                    object_score=round(object_score, 2),
                    feedback="Detected a new room region, but it is not important enough for quick search.",
                    memory_summary=memory_summary,
                    finish_reason="low_relevance",
                )

            survey_mode, max_steps_budget = self._choose_survey_mode(room_state, goal, total_score, room_score, object_score)
            session = RoomSurveySession(
                room_id=room_state.room_id,
                room_type=room_type,
                survey_mode=survey_mode,
                goal=goal,
                total_score=round(total_score, 2),
                room_score=round(room_score, 2),
                object_score=round(object_score, 2),
                max_steps_budget=max_steps_budget,
                started_step=step,
                coverage_mask=visible_mask.copy(),
                seen_objects=set(current_objects),
                steps_used=1,
                last_visible_mask=visible_mask.copy(),
            )
            line = (
                f"Survey step 1: entered {room_type}, mode={survey_mode}, relevance {session.total_score:.1f} "
                f"(room {session.room_score:.1f}, objects {session.object_score:.1f}, budget {max_steps_budget}); "
                f"objects: {', '.join(sorted(current_objects)) if current_objects else 'none'}."
            )
            session.memory_lines.append(line)
            self.active_session = session
            start_feedback = f"Started {survey_mode} room survey of the {room_type}."
            if transition_feedback:
                start_feedback = f"{transition_feedback} {start_feedback}"
            return RoomSurveySnapshot(
                event="enter",
                active=True,
                room_id=room_state.room_id,
                room_type=room_type,
                survey_mode=survey_mode,
                total_score=session.total_score,
                room_score=session.room_score,
                object_score=session.object_score,
                steps_used=1,
                max_steps_budget=max_steps_budget,
                feedback=start_feedback,
                memory_summary=line,
                subtask_override=self._build_subtask(room_type, goal, survey_mode),
                should_expand_room=True,
                allowed_mask=room_state.mask.copy(),
            )

        session = self.active_session
        session.steps_used += 1
        new_pixels = int(np.logical_and(visible_mask, ~session.coverage_mask).sum())
        session.coverage_mask = np.logical_or(session.coverage_mask, visible_mask)

        new_objects = sorted(current_objects - session.seen_objects)
        session.seen_objects.update(current_objects)
        session.last_visible_mask = visible_mask.copy()

        if new_pixels < self.min_new_pixels:
            session.stagnant_steps += 1
        else:
            session.stagnant_steps = 0

        if new_objects:
            session.object_stagnant_steps = 0
        else:
            session.object_stagnant_steps += 1

        line = (
            f"Survey step {session.steps_used}: coverage +{new_pixels} px; "
            f"new objects: {', '.join(new_objects) if new_objects else 'none'}."
        )
        session.memory_lines.append(line)

        if session.steps_used >= session.max_steps_budget:
            return self._finish_session(session, "reached the quick-search step limit")

        if (
            session.steps_used >= self._min_commitment_steps(session)
            and session.stagnant_steps >= self.coverage_patience
            and session.object_stagnant_steps >= self.object_patience
        ):
            return self._finish_session(session, "coverage and object discovery both plateaued")

        return RoomSurveySnapshot(
            event="continue",
            active=True,
            room_id=session.room_id,
            room_type=session.room_type,
            survey_mode=session.survey_mode,
            total_score=session.total_score,
            room_score=session.room_score,
            object_score=session.object_score,
            steps_used=session.steps_used,
            max_steps_budget=session.max_steps_budget,
            stagnant_steps=session.stagnant_steps,
            object_stagnant_steps=session.object_stagnant_steps,
            coverage_gain=new_pixels,
            new_objects=new_objects,
            feedback=f"Continue {session.survey_mode} room survey of the {session.room_type}.",
            memory_summary=" ".join(session.memory_lines[-3:]),
            subtask_override=self._build_subtask(session.room_type, goal, session.survey_mode),
            should_expand_room=True,
            allowed_mask=room_state.mask.copy(),
        )

    def render(
        self,
        base_map: np.ndarray,
        agent_coords: tuple[int, int],
        step: int,
        zoom_delta: int,
    ) -> np.ndarray:
        canvas = base_map.copy()
        if self.active_session is not None:
            coverage_mask = self.active_session.coverage_mask
            for channel, color in enumerate((0, 255, 255)):
                canvas[:, :, channel] = np.where(
                    coverage_mask,
                    (canvas[:, :, channel] * 0.45 + color * 0.55).astype(np.uint8),
                    canvas[:, :, channel],
                )
            if self.active_session.last_visible_mask is not None and np.any(self.active_session.last_visible_mask):
                contours, _ = cv2.findContours(
                    self.active_session.last_visible_mask.astype(np.uint8),
                    cv2.RETR_EXTERNAL,
                    cv2.CHAIN_APPROX_SIMPLE,
                )
                cv2.drawContours(canvas, contours, -1, (255, 255, 255), 2)

            label = (
                f"survey {self.active_session.survey_mode} "
                f"R{self.active_session.room_id}:{self.active_session.room_type} "
                f"s{self.active_session.steps_used}/{self.active_session.max_steps_budget}"
            )
            cv2.putText(canvas, label, (30, 140), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2, cv2.LINE_AA)
        else:
            cv2.putText(canvas, "survey inactive", (30, 140), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2, cv2.LINE_AA)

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
