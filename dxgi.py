"""Enumerate the same DXGI adapter indices used by ORT DirectML's device_id."""
import ctypes as ct
from ctypes import wintypes as wt
from uuid import UUID


class Desc(ct.Structure):
    _fields_ = [('name', ct.c_wchar * 128), ('vendor', wt.UINT), ('device', wt.UINT),
                ('subsys', wt.UINT), ('revision', wt.UINT), ('video', ct.c_size_t),
                ('system', ct.c_size_t), ('shared', ct.c_size_t), ('luid', wt.DWORD * 2),
                ('flags', wt.UINT)]


def method(obj, index, result, *args):
    vtable = ct.cast(obj, ct.POINTER(ct.POINTER(ct.c_void_p))).contents
    return ct.WINFUNCTYPE(result, ct.c_void_p, *args)(vtable[index])


def adapters():
    iid = (ct.c_ubyte * 16).from_buffer_copy(UUID('770aae78-f26f-4dba-a829-253c83d1b387').bytes_le)
    factory = ct.c_void_p()
    ct.OleDLL('dxgi').CreateDXGIFactory1(ct.byref(iid), ct.byref(factory))
    out = {}
    try:
        enum = method(factory, 12, ct.c_long, wt.UINT, ct.POINTER(ct.c_void_p))
        for index in range(32):
            adapter = ct.c_void_p()
            hr = enum(factory, index, ct.byref(adapter))
            if hr & 0xffffffff == 0x887a0002:  # DXGI_ERROR_NOT_FOUND
                break
            if hr < 0:
                raise OSError(f'EnumAdapters1: {hr:#x}')
            try:
                desc = Desc()
                hr = method(adapter, 10, ct.c_long, ct.POINTER(Desc))(adapter, ct.byref(desc))
                if hr < 0:
                    raise OSError(f'GetDesc1: {hr:#x}')
                if not desc.flags & 2:  # ignore software adapters
                    out[index] = (desc.name, desc.vendor)
            finally:
                method(adapter, 2, wt.ULONG)(adapter)
    finally:
        method(factory, 2, wt.ULONG)(factory)
    return out
