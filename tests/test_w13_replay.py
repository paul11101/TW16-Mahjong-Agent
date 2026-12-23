"""W13 D3/D4：離線重播，所有滑鼠、畫面和驗證回執均為測試替身。"""
from concurrent.futures import ThreadPoolExecutor
from threading import Event

import numpy as np
import pytest

from src.control.action_executor import RetryPolicy
from src.control.model_adapter import ModelPolicy
from src.control.verifier import VerifyResult
from src.perception.utils import match_templates_in_crop
from src.strategy.action_mask import ACTION_SPACE_SIZE
from test_interface.run_real_loop import build_parser
from test_interface.scripted_policy import ScriptedPolicy
from tests.test_discard_check import seen
from tests.test_retry import FakeVerifier, ok
from tests.test_vision_turns import HAND, build


@pytest.mark.parametrize("retries", [0, 2])
def test_w12_timeout(retries):
    """realloop_20261214_135950 步 0，run_0004/0008/0009。補拍用無新證據的合成畫面。"""
    hand = [1, 4, 19, 20, 21, 10, 10, 12, 12, 14, 17, 27, 28, 29, 30, 32, 33]
    verifier = FakeVerifier([
        VerifyResult(False, False, 1022.2008, 14, 0., "ACTION_TIMEOUT"),
        VerifyResult(False, False, 536.7392, 8, 0., "ACTION_TIMEOUT"),
    ])
    runner, mouse, _, _ = build(
        [seen(hand, turn=True)], confirm=True, policy=ScriptedPolicy("discard_27"),
        retry=RetryPolicy(max_retries=retries), verifier=verifier,
        verify_discard=True, defer_discard=True,
    )
    runner.max_steps = 2
    summary = runner.run()
    step, = runner.records
    assert step.action_id == "discard_27" and step.error == "ACTION_TIMEOUT"
    assert not step.success and not step.state_verified and summary.interventions == 1
    assert len(mouse.clicks) == 1 and step.retry_count == 0
    assert verifier.wait_timeouts == [None, 0.5]


@pytest.mark.parametrize("stop", [False, True])
def test_late_model(stop):
    """慢模型逾時交給基準策略，停止時連代打都不能點；晚到結果也不能補點。"""
    release, returned = Event(), Event()

    class Slow:
        """阻擋模型直到主迴圈已經處理逾時。"""
        def predict(self, features, mask):
            """由測試釋放晚到結果。"""
            release.wait(5)
            returned.set()
            return [0.] * ACTION_SPACE_SIZE

    policy = ModelPolicy(Slow(), timeout=0.05)
    frames = [seen(HAND, turn=True)]
    runner, mouse, _, _ = build(frames, confirm=True, policy=policy,
                                verifier=FakeVerifier([ok()]), verify_discard=True,
                                defer_discard=True, retry=RetryPolicy(max_retries=2))
    runner.max_steps = 1
    decide = policy.decide

    def decide_once(*args, **kwargs):
        """模擬代打決定後、執行前收到停止。"""
        decision = decide(*args, **kwargs)
        if stop:
            runner.controller.stop()
        return decision

    policy.decide = decide_once
    try:
        summary = runner.run()
        assert not returned.is_set()
        assert policy.timeouts == policy.fallback_decisions == 1
        assert any("ModelTimeoutError" in reason for reason in policy.fallback_reasons)
        if stop:
            assert summary.reason == "stopped"
        else:
            step, = runner.records
            assert step.error == "DISCARD_UNCONFIRMED" and step.retry_count == 0
    finally:
        release.set()
    assert returned.wait(2)
    assert len(mouse.clicks) == (0 if stop else 1)


def test_template_order():
    """同分模板、缺模板和過大模板並存時，保留候選、座標及低信心標記。"""
    image = np.random.default_rng(42).integers(0, 256, (100, 200), dtype=np.uint8)
    tile = np.ones((39, 79), np.uint8)
    templates = {"1": tile, "2": tile, "3": image}
    args = (image, dict(left=0, top=0, width=200, height=100), templates, templates,
            ["missing", "3", "2", "1"], .6, .4)
    serial = match_templates_in_crop(*args)
    assert serial and serial[0]["name"] == "2" and serial[0]["low_confidence"]
    with ThreadPoolExecutor(4) as pool:
        assert match_templates_in_crop(*args, executor=pool) == serial


def test_workers_parser():
    """舊指令預設循序執行，限制可配置的執行緒數。"""
    parser = build_parser()
    assert parser.parse_args([]).template_workers == 1
    assert parser.parse_args(["--template-workers", "4"]).template_workers == 4
    with pytest.raises(SystemExit):
        parser.parse_args(["--template-workers", "0"])


def test_w12_first_refresh_failure():
    """realloop_20261214_135806 步 0，run_0002..0005。初始手牌為合成替身。"""
    before = seen(HAND, turn=True)
    retry = dict(before, validity={"need_recap": True})
    runner, mouse, detector, _ = build(
        [before, retry, retry, retry], refresh_attempts=3, confirm=True,
        discard_frame_unchanged=lambda frame: False,
    )
    summary = runner.run()
    step, = runner.records
    assert step.error == "LOW_CONFIDENCE" and step.action_id is None
    assert detector.calls == 4 and not mouse.clicks and summary.interventions == 1

