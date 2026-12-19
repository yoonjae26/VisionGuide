# Safety, Privacy and Ethics (spec §15)

**VisionGuide is a research prototype.** It does not replace a white cane, a guide dog or
a sighted guide, and it is not certified for independent walking or stair use.

## How the code enforces the rules

| Rule (spec §11.2 / §15) | Where it is enforced |
|---|---|
| Danger decisions are deterministic, not LLM | `navigation/safety_engine.py`; LLM only phrases events (`language/guidance.py`) |
| Critical events (stairs, obstacle ahead, path lost, camera blocked, disconnect, stop) never go through the LLM | `language/event_schema.py: CRITICAL_EVENTS`, `GuidanceGenerator` |
| No distance unless metric and valid | `Event.__post_init__` drops non-metric distance; engine only attaches distance if `depth_valid`; pipeline marks monocular "metric" depth as **not speakable** until validated (`speak_mono_depth_distance: false`) |
| Relative depth never shown as metres | `MetricDepthEstimator` refuses non-metric checkpoints |
| Stair direction only when confident | geometry needs depth + intrinsics + gravity; vote over frames; `direction_conf < 0.7` → `STAIRS_UNKNOWN` ("계단으로 보이는 구조물 … 잠시 멈춰 주세요") |
| Stairs end only after several flat frames | `SafetyEngine` stairs-end logic + debouncer |
| Low path confidence → stop, no direction | `PATH_LOST` instead of MOVE_LEFT/RIGHT |
| Localization lost → never "on route" | engine emits `LOCALIZATION_LOST`, suppresses route events |
| Camera blocked → only "check camera" | `camera_blocked()` short-circuits all other events |
| Stale / disconnected → no old guidance | engine ignores frames older than 1.2 s; server drops guidance on stale results; client must play `SERVER_DISCONNECTED` locally when the socket drops |
| No repeated warnings every frame | N-of-M debouncing + per-event cooldown |
| LLM output that adds facts is rejected | `language/llm_adapter.validate` → template fallback |

These rules are covered by `tests/test_safety_rules.py` (17 tests).

## Testing protocol

- Researchers test first, with a safety spotter; stairs only in a controlled setting.
- Blind or low-vision participants are not asked to walk stairs alone.
- Log failure cases: reflective glass, darkness, rain/snow, camera shake, crowded scenes.

## Privacy

Campus recordings contain faces, licence plates and building interiors. Before recording:
written consent where people are identifiable, access limited to the project account on
the project storage, a retention period, and a deletion procedure agreed with
the supervisor. Server session logs (`runs/server_logs/*.jsonl`) store events and timings
only, not images.

## Wording

The system never says "안전합니다". The validator rejects reassurance phrases.
