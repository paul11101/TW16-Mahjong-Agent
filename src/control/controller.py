"""Agent 控制骨架：負責執行狀態與 pause/stop 安全控制。"""

from __future__ import annotations

from enum import Enum

import numpy as np

from src.common.events import EventSource, EventType, create_event
from src.common.logger import AppLogger
from src.control.capture import ScreenCapture
from src.control.errors import ERR_CONTROLLER_NOT_RUNNING, ERR_WINDOW_NOT_FOREGROUND
from src.control.mouse import ClickInterrupted, MouseController, guarded_click


class ControlState(str, Enum):
    IDLE = "idle"
    RUNNING = "running"
    PAUSED = "paused"
    STOPPED = "stopped"


class AgentController:
    """W1-W2 最小控制器。

    目前只提供：
    - start()
    - pause()
    - resume()
    - stop()
    - click()
    - capture()

    真正的「辨識 -> 決策 -> 點擊 -> 驗證」流程留到後續週次。
    """

    def __init__(
        self,
        *,
        game_id: str = "test_game",
        mouse: MouseController | None = None,
        capturer: ScreenCapture | None = None,
        logger: AppLogger | None = None,
    ) -> None:
        self.game_id = game_id
        self.mouse = mouse or MouseController()
        self.capturer = capturer or ScreenCapture()
        self.logger = logger
        self.state = ControlState.IDLE
        self._event_counter = 0
        self.pause_count = 0
        self._observed_pause = None
        self.click_foreground_check = None
        self.last_interruption = None

    @property
    def is_running(self) -> bool:
        return self.state == ControlState.RUNNING

    @property
    def is_paused(self) -> bool:
        return self.state == ControlState.PAUSED

    @property
    def is_stopped(self) -> bool:
        return self.state == ControlState.STOPPED

    def _next_event_id(self, prefix: str) -> str:
        self._event_counter += 1
        return f"{prefix}_{self._event_counter:04d}"

    def _log_state_event(self, event_type: EventType, message: str) -> None:
        if self.logger is None:
            return

        event = create_event(
            event_id=self._next_event_id("evt"),
            game_id=self.game_id,
            event_type=event_type,
            source=EventSource.INTEGRATION,
            payload={"control_state": self.state.value},
        )
        self.logger.log_event(event, console_message=message)

    def start(self) -> None:
        """啟動控制器；STOPPED 後不可直接重新啟動。"""
        if self.state == ControlState.STOPPED:
            raise RuntimeError("Controller is stopped; create a new controller to restart.")

        self.state = ControlState.RUNNING
        self._log_state_event(EventType.GAME_STARTED, "Agent controller started.")

    def pause(self) -> None:
        """暫停後禁止新的 UI 點擊。"""
        if self.state != ControlState.RUNNING:
            return

        self.state = ControlState.PAUSED
        self.pause_count += 1
        self._log_state_event(EventType.GAME_PAUSED, "Agent controller paused.")

    def resume(self) -> None:
        """從 PAUSED 回到 RUNNING。"""
        if self.state != ControlState.PAUSED:
            return

        self.state = ControlState.RUNNING
        self._log_state_event(EventType.GAME_RESUMED, "Agent controller resumed.")

    def stop(self) -> None:
        """立即進入 STOPPED；後續 click() 一律拒絕。"""
        if self.state == ControlState.STOPPED:
            return

        self.state = ControlState.STOPPED
        self._log_state_event(EventType.GAME_STOPPED, "Agent controller stopped.")

    def begin_observation(self) -> None:
        """記下本輪觀察前的暫停次數，快速暫停又恢復也會令舊決策失效。"""
        self._observed_pause = self.pause_count

    @property
    def observation_current(self) -> bool:
        """未加入連續觀察流程的呼叫者沿用原先執行狀態。"""
        return self.is_running and self._observed_pause in (None, self.pause_count)

    def click(self, x: int, y: int) -> bool:
        """執行一次滑鼠點擊。

        W1 只做安全閘門，不處理牌面座標映射或 ActionReceipt。
        """
        self.last_interruption = None
        if not self.observation_current:
            return False
        generation = self.pause_count

        def check():
            """雙擊間隔與移動等待都可能跨過暫停或前景切換。"""
            if not self.observation_current or generation != self.pause_count:
                raise ClickInterrupted(ERR_CONTROLLER_NOT_RUNNING)
            if self.click_foreground_check and not self.click_foreground_check():
                raise ClickInterrupted(ERR_WINDOW_NOT_FOREGROUND)
            if generation != self.pause_count or not self.is_running:
                raise ClickInterrupted(ERR_CONTROLLER_NOT_RUNNING)

        try:
            guarded_click(self.mouse, x, y, check)
        except ClickInterrupted as exc:
            self.last_interruption = exc
            return False
        return True

    def capture(self) -> np.ndarray | None:
        """擷取一張畫面；STOPPED 後回傳 None。

        擷取不會改變牌局，所以 IDLE / RUNNING / PAUSED 都允許，
        這樣暫停時仍可觀察畫面；只有 stop 後一律拒絕。
        """
        if self.is_stopped:
            return None

        return self.capturer.grab()


    def capture_roi(self, roi: tuple[int, int, int, int]) -> np.ndarray | None:
        """只擷取 frame 內一塊區域；規則與 capture() 相同（STOPPED 後回傳 None）。"""
        if self.is_stopped:
            return None

        return self.capturer.grab_roi(roi)
