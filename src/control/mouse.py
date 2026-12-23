"""滑鼠操作抽象層。

pyautogui 延後到 click() 才 import：沒裝 pyautogui 或沒有顯示器的環境
（例如只跑單元測試）也能載入本模組。但 import pyautogui 要數百毫秒，
實機流程請在計時開始前呼叫 warmup()（live_common.make_mouse 已經會做）。

包裝類別（都只需要 inner.click(x, y)）：
- RepeatClickMouse：同一座標連點 times 次（給「第一下選牌、第二下打出」的遊戲）。
- CountingMouse：記錄「邏輯上的點擊」次數與座標；GameRunner 用它統計實際點擊數與重複點擊。
"""

from __future__ import annotations

import time
from typing import Any, Callable


class ClickInterrupted(RuntimeError):
    """記下中斷前已送出的實體點擊，避免把半次雙擊當成零次。"""

    def __init__(self, code: str):
        super().__init__(code)
        self.code = code
        self.sent = 0


def guarded_click(mouse, x, y, guard):
    """每層滑鼠都可在等待後重查；簡單的測試滑鼠仍只需 click。"""
    if hasattr(type(mouse), "click_guarded"):
        mouse.click_guarded(x, y, guard)
    else:
        guard()
        mouse.click(x, y)


class MouseController:
    """PyAutoGUI 的薄包裝，方便之後替換成測試 fake。"""

    def __init__(
        self, *, duration: float = 0.0, hover_delay: float = 0.0,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.duration = duration
        self.hover_delay = hover_delay  # > 0：先移動到目標、等這麼久，再點擊
        self._sleep = sleep
        self.click_spans = None  # 真人桌按步收集，其他入口不保留紀錄。

    def warmup(self) -> None:
        """提前載入 pyautogui，避免第一次點擊多花 import 的時間。沒裝 pyautogui 會拋 ImportError。"""
        import pyautogui  # noqa: F401

    def click(self, x: int, y: int) -> None:
        self.click_guarded(x, y, None)

    def click_guarded(self, x, y, guard):
        """有移動或懸停時，把最後一次檢查放在送出 click 之前。"""
        import pyautogui

        if self.hover_delay > 0 or (guard and self.duration > 0):
            if guard:
                guard()
            pyautogui.moveTo(x, y, duration=self.duration)
            if self.hover_delay > 0:
                self._sleep(self.hover_delay)
            if guard:
                guard()
            options = {}
        else:
            if guard:
                guard()
            options = {"duration": self.duration}

        self._send_click(x, y, options)

    def repeat_at_target(self, x, y, guard):
        """同一次雙擊已完成首次懸停。游標若離開或無法查詢，沿用原來的移動與等待。"""
        import pyautogui

        guard()
        position = getattr(pyautogui, "position", None)
        if not callable(position) or tuple(position()) != (x, y):
            return self.click_guarded(x, y, guard)
        guard()
        self._send_click(x, y, {})

    def _send_click(self, x, y, options):
        """兩下實體點擊共用原有計時及 PyAutoGUI 安全機制。"""
        import pyautogui

        # 只記錄成功返回的實體呼叫。包含 PyAutoGUI 自身的等待，不代表遊戲接收時間。
        started = time.perf_counter()
        pyautogui.click(x=x, y=y, **options)
        if self.click_spans is not None:
            self.click_spans.append((started, time.perf_counter()))

    def move(self, x: int, y: int, *, duration: float = 0.4) -> None:
        """只移動不點擊（hover 檢查座標用）。"""
        import pyautogui

        pyautogui.moveTo(x, y, duration=duration)


class RepeatClickMouse:
    """同一個座標連點 times 次（click 一次 = 實體點 times 次）。"""

    def __init__(
        self, inner: Any, times: int = 2, gap: float = 0.25,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if times < 1:
            raise ValueError("times 必須 >= 1")
        self._inner = inner
        self.times = times
        self.reuse_hover = False
        self.gap = gap
        self._sleep = sleep

    def click(self, x: int, y: int) -> None:
        self.click_guarded(x, y, None)

    def click_guarded(self, x, y, guard):
        """連點間隔後重新確認狀態，保留已完成的實體點擊數。"""
        for i in range(self.times):
            if i:
                self._sleep(self.gap)
            if guard is None:
                self._inner.click(x, y)
                continue
            try:
                if (self.reuse_hover and self.times == 2 and i == 1
                        and isinstance(self._inner, MouseController) and self._inner.hover_delay > 0):
                    self._inner.repeat_at_target(x, y, guard)
                else:
                    guarded_click(self._inner, x, y, guard)
            except ClickInterrupted as exc:
                exc.sent += i
                raise


class CountingMouse:
    """記錄點擊次數與座標。inner 點擊成功（沒拋例外）才計數。"""

    def __init__(self, inner: Any) -> None:
        self._inner = inner
        self.count = 0
        self.points: list[tuple[int, int]] = []

    def click(self, x: int, y: int) -> None:
        self.click_guarded(x, y, None)

    def click_guarded(self, x, y, guard):
        """雙擊中斷時，只要第一下已送出仍計一次邏輯操作。"""
        try:
            if guard is None:
                self._inner.click(x, y)
            else:
                guarded_click(self._inner, x, y, guard)
        except ClickInterrupted as exc:
            if exc.sent:
                self.count += 1
                self.points.append((x, y))
            raise
        self.count += 1
        self.points.append((x, y))
