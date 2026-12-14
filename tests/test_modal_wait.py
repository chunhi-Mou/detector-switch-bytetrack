"""Kiem tra modal_wait.wait_call bang FunctionCall gia: cho xong, qua mat mang tam thoi, nem loi that ngay, gioi han thoi gian mat mang.
Chay: python test_modal_wait.py   (khong can mang, khong can Modal)
Vao: khong. Ra: in OK hoac loi cua unittest.
"""
import importlib.util
import os
import socket
import unittest

HERE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
spec = importlib.util.spec_from_file_location("mw", os.path.join(HERE, "modal_wait.py"))
mw = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mw)


class FakeCall:
    """get() lan luot tra/nem theo kich ban: ngoai le thi nem, gia tri khac thi tra ve."""

    def __init__(self, script):
        self.script, self.n = list(script), 0

    def get(self, timeout=None):
        self.n += 1
        x = self.script.pop(0)
        if isinstance(x, BaseException):
            raise x
        return x


class Clock:
    def __init__(self):
        self.t, self.sleeps, self.logs = 0.0, [], []

    def now(self):
        return self.t

    def sleep(self, s):
        self.sleeps.append(s)
        self.t += s

    def log(self, msg, flush=False):
        self.logs.append(msg)


def run(script, **kw):
    c = Clock()
    fc = FakeCall(script)
    try:
        return mw.wait_call(fc, sleep=c.sleep, now=c.now, log=c.log, **kw), fc, c
    except Exception as e:  # noqa: BLE001
        return e, fc, c


class IsTransientTest(unittest.TestCase):
    def test_network_errors_are_transient_remote_errors_are_not(self):
        self.assertTrue(mw.is_transient(ConnectionError("[Errno 11001] getaddrinfo failed")))
        self.assertTrue(mw.is_transient(socket.gaierror(11001, "getaddrinfo failed")))
        self.assertTrue(mw.is_transient(RuntimeError("Server disconnected without sending a response")))
        self.assertFalse(mw.is_transient(FileNotFoundError("khong thay /data/x")))     # loi that cua ham, du la OSError
        self.assertFalse(mw.is_transient(ValueError("sai tham so")))
        self.assertFalse(mw.is_transient(RuntimeError("GPU_SAI_LOAI")))


class WaitTest(unittest.TestCase):
    def test_returns_result_after_timeouts(self):
        res, fc, c = run([TimeoutError(), TimeoutError(), {"ok": 1}])
        self.assertEqual(res, {"ok": 1})
        self.assertEqual(fc.n, 3)
        self.assertEqual(c.sleeps, [])                                                  # TimeoutError = chua xong, khong ngu them

    def test_survives_dns_failure_then_succeeds(self):
        res, fc, c = run([ConnectionError("[Errno 11001] getaddrinfo failed"), TimeoutError(),
                          socket.gaierror(11001, "getaddrinfo failed"), "xong"], retry_sleep=30)
        self.assertEqual(res, "xong")
        self.assertEqual(c.sleeps, [30, 30])
        self.assertEqual(len(c.logs), 2)

    def test_real_function_error_is_raised_immediately(self):
        res, fc, c = run([FileNotFoundError("khong thay"), "khong toi day"])
        self.assertIsInstance(res, FileNotFoundError)
        self.assertEqual(fc.n, 1)
        self.assertEqual(c.sleeps, [])

    def test_gives_up_after_max_transient_seconds(self):
        res, fc, c = run([ConnectionError("getaddrinfo failed")] * 50, retry_sleep=30, max_transient_seconds=100)
        self.assertIsInstance(res, ConnectionError)
        self.assertEqual(c.sleeps, [30, 30, 30, 30])                                    # 0,30,60,90 ngu; lan thu 5 o t=120 > 100 thi nem

    def test_outage_clock_resets_after_a_good_poll(self):
        script = [ConnectionError("getaddrinfo failed")] * 3 + [TimeoutError()] + [ConnectionError("getaddrinfo failed")] * 3 + ["xong"]
        res, fc, c = run(script, retry_sleep=30, max_transient_seconds=100)
        self.assertEqual(res, "xong")                                                   # hai dot mat mang ngan, moi dot < 100 giay


if __name__ == "__main__":
    unittest.main(verbosity=2)
