"""Brief visible integration test; captures only its own solid-color test window."""
import ctypes
import os
import time
from argparse import Namespace
from threading import Thread
from contextlib import contextmanager

from realtime import (api, C, gui, WindowCapture, Overlay, downsample, Detector,
                      SOURCE, state, overlay_origin, Live)


@contextmanager
def covered(hwnd):
    # Two separate opaque windows with identical bounds; neither steals foreground.
    x, y, r, b = gui.GetWindowRect(hwnd)
    cover = gui.CreateWindowEx(C.WS_EX_TOPMOST | C.WS_EX_NOACTIVATE | C.WS_EX_TOOLWINDOW,
                               'STATIC', 'YOLO smoke cover', C.WS_POPUP | 4,  # SS_BLACKRECT
                               x, y, r-x, b-y, 0, 0, api.GetModuleHandle(None), None)
    try:
        gui.SetWindowPos(cover, C.HWND_TOPMOST, x, y, r-x, b-y, C.SWP_NOACTIVATE | C.SWP_SHOWWINDOW)
        gui.UpdateWindow(cover)
        ctypes.windll.dwmapi.DwmFlush()
        assert gui.GetWindowRect(hwnd) == gui.GetWindowRect(cover)
        above = hwnd
        while above and above != cover:
            above = gui.GetWindow(above, C.GW_HWNDPREV)
        assert above == cover, 'target is not fully covered'
        assert state(hwnd)[1] is not None and overlay_origin(hwnd, state(hwnd)[1]) is None
        yield
    finally:
        gui.DestroyWindow(cover)


def main():
    ctypes.windll.user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))
    wc = gui.WNDCLASS()
    wc.hInstance = api.GetModuleHandle(None)
    wc.lpszClassName = f'SkyWgcSmoke_{os.getpid()}'
    wc.lpfnWndProc = gui.DefWindowProc
    brush = gui.CreateSolidBrush(api.RGB(11, 22, 33))
    wc.hbrBackground = brush
    atom = gui.RegisterClass(wc)
    hwnd = gui.CreateWindowEx(C.WS_EX_TOOLWINDOW, atom, wc.lpszClassName, C.WS_POPUP,
                              0, 0, 800, 600, 0, 0, wc.hInstance, None)
    layer = Overlay()
    try:
        gui.ShowWindow(hwnd, C.SW_SHOWNOACTIVATE)
        assert '800×600' in state(hwnd)[0] and state(hwnd)[1] is None
        gui.SetWindowPos(hwnd, C.HWND_TOPMOST, 0, 0, *SOURCE, C.SWP_NOACTIVATE)
        gui.UpdateWindow(hwnd)
        old_focus = gui.GetForegroundWindow()
        layer.update(hwnd, (0, 0), [])
        assert gui.IsWindowVisible(layer.hwnd) and '目标: 0' in layer.badge[2]
        layer.update(hwnd, None, [])
        assert not gui.IsWindowVisible(layer.hwnd)
        layer.update(hwnd, (0, 0), [dict(xyxy=(20, 20, 100, 100), label='probe', score=1)])
        gui.UpdateWindow(layer.hwnd)
        assert layer.lines[0][0] == (30, 30, 150, 150)
        # Sample just the synthetic box edge and badge edge after desktop composition.
        ctypes.windll.dwmapi.DwmFlush()
        dc = gui.GetDC(0)
        try:
            for point in [(30, 50), (12, 20)]:
                pixel = gui.GetPixel(dc, *point)
                assert pixel == api.RGB(48, 240, 115), (point, hex(pixel))
        finally:
            gui.ReleaseDC(0, dc)
        assert gui.GetForegroundWindow() == old_focus
        assert gui.WindowFromPoint((30, 50)) != layer.hwnd, 'overlay intercepted the hit test'
        layer.update(hwnd, None, [])
        with covered(hwnd), WindowCapture(wc.lpszClassName, wc.lpszClassName, client_area_only=True,
                           capture_cursor=False) as capture:
            # Change target pixels *after* covering it. Seeing both colors rules out a cached frame.
            for brush, value in ((C.WHITE_BRUSH, 255), (C.BLACK_BRUSH, 0)):
                deadline = time.monotonic() + 5
                while time.monotonic() < deadline:
                    dc = gui.GetDC(hwnd)
                    try:
                        gui.FillRect(dc, (250, 250, 310, 310), gui.GetStockObject(brush))
                    finally:
                        gui.ReleaseDC(hwnd, dc)
                    gui.PumpWaitingMessages()
                    frame = capture.capture_one(timeout=.2)
                    if (frame is not None and tuple(frame[50, 30, :3]) == (33, 22, 11)
                            and (frame[280, 280, :3] == value).all()):
                        break
                else:
                    raise RuntimeError('Covered target did not deliver the changed pixels')
        assert frame.shape == (1080, 1920, 4), frame.shape
        assert tuple(frame[50, 30, :3]) == (33, 22, 11), 'wrong window or overlay in WGC frame'
        print('WGC client pixels, size check, coordinate mapping, overlay hit test and focus: OK')
        model = Detector(4)
        print(model.session.get_providers(), 'detections:', len(model.predict(downsample(frame))))
        # Exercise the real background capture loop without stealing foreground from the user.
        del model
        live = Live((hwnd, wc.lpszClassName, wc.lpszClassName), Namespace(threads=6, fps=10, gpu_max_fps=6, gpu_device=os.getenv("SKY_TEST_GPU", "auto"), conf=0.25, original=True, backend='openvino'))
        with covered(hwnd):
            worker = Thread(target=live.worker)
            live.token = object()
            worker.start()
            try:
                deadline = time.monotonic() + float(os.getenv('SKY_TEST_SECONDS', '35'))
                stamps = []
                hybrid_start = None
                tick = 0
                while time.monotonic() < deadline and not live.error:
                    dc = gui.GetDC(hwnd)
                    try:
                        brush_id = C.WHITE_BRUSH if tick % 2 else C.BLACK_BRUSH
                        gui.FillRect(dc, (250, 250, 310, 310), gui.GetStockObject(brush_id))
                    finally:
                        gui.ReleaseDC(hwnd, dc)
                    tick += 1
                    gui.PumpWaitingMessages()
                    token, stamp, boxes = live.latest
                    if live.rates[1] > 0 and not hybrid_start:
                        hybrid_start = time.monotonic()
                    if token is live.token and (not stamps or stamps[-1] != stamp):
                        stamps.append(stamp)
                        layer.update(hwnd, overlay_origin(hwnd, state(hwnd)[1]), boxes)
                        assert not gui.IsWindowVisible(layer.hwnd)
                    time.sleep(0.012)
                assert not live.error, live.error
                assert live.latest[0] is live.token, 'capture worker produced no result'
                assert len(stamps) >= 15, 'not enough distinct results'
                steady = [v for v in stamps if hybrid_start and v > hybrid_start+3]
                if len(steady) > 1:
                    print(f'Hybrid after warmup: {(len(steady)-1)/(steady[-1]-steady[0]):.2f} FPS over {steady[-1]-steady[0]:.1f}s')
                print(f'Last 4s published: CPU {live.rates[0]:.2f} + GPU {live.rates[1]:.2f} FPS')
                print(f'WGC pipeline: {(len(stamps)-1)/(stamps[-1]-stamps[0]):.2f} FPS, {len(stamps)} results')
            finally:
                live.stop.set()
                worker.join()
        print('Background WGC and inference: OK')
    finally:
        layer.close()
        gui.DestroyWindow(hwnd)
        gui.UnregisterClass(atom, wc.hInstance)
        # UnregisterClass releases the class background brush.


if __name__ == '__main__':
    main()


