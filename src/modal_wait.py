"""Cho ket qua cua mot lenh goi ham Modal (FunctionCall) ma khong chet khi may local mat mang tam thoi.
Dung trong local_entrypoint cua modal_finetune.py, modal_finetune_dfine.py, modal_infer.py: `fc = ham.spawn(spec)` roi `res = wait_call(fc)`.
Vao: doi tuong co `get(timeout=...)` (modal.FunctionCall). Ra: ket qua cua ham; neu ham tu no gay loi (loi that) thi nem lai loi do ngay.

Modal dung app khi client thoat vi ngoai le, ke ca khi da `--detach`, nen mot lan mat mang ngan co the lam mat ca mot lan finetune dai.
Vong cho nay khong thoat vi loi mang, nen app khong bi dung.
Gioi han: loi mang keo dai qua `max_transient_seconds` (mac dinh 1 gio) thi nem loi; moi loi khong phai loi mang nem ngay (khong lap vo han tren loi that cua ham).
"""
import socket
import time

TRANSIENT_NAMES = {"ConnectionError", "gaierror", "StreamTerminatedError", "ProtocolError", "ConnectError", "ReadError", "WriteError",
                   "ConnectTimeout", "ReadTimeout", "ServerDisconnectedError", "ClientConnectionError"}
TRANSIENT_TEXT = ("getaddrinfo failed", "Temporary failure in name resolution", "Name or service not known", "Connection reset",
                  "Connection refused", "Network is unreachable", "Server disconnected")


def is_transient(exc) -> bool:
    """Loi mang tam thoi o phia client (DNS, ket noi bi cat); loi do ham tu nem thi khong tinh."""
    if isinstance(exc, (ConnectionError, socket.gaierror)):
        return True
    if type(exc).__name__ in TRANSIENT_NAMES:
        return True
    s = str(exc)
    return any(t in s for t in TRANSIENT_TEXT)


def wait_call(fc, poll=60, retry_sleep=30, max_transient_seconds=3600, sleep=time.sleep, now=time.monotonic, log=print):
    """Cho `fc.get()`; `TimeoutError` = chua xong, hoi lai; loi mang tam thoi = ghi log, ngu, thu lai; loi khac = nem ngay."""
    first_bad = None
    while True:
        try:
            return fc.get(timeout=poll)
        except TimeoutError:
            first_bad = None
            continue
        except Exception as e:  # noqa: BLE001
            if not is_transient(e):
                raise
            t = now()
            if first_bad is None:
                first_bad = t
            if t - first_bad > max_transient_seconds:
                raise
            log(f"[wait_call] loi mang tam thoi ({type(e).__name__}: {str(e)[:120]}); thu lai sau {retry_sleep} giay", flush=True)
            sleep(retry_sleep)
