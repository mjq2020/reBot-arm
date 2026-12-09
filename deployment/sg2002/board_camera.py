"""Read model-sized RGB directly from an unused SG2002 VPSS channel."""

import ctypes as ct
import os
import re
import struct
import sys
import signal


def checked(result, name):
    if result:
        raise RuntimeError(f"{name} failed (0x{result & 0xFFFFFFFF:08x})")


class FrameReadError(RuntimeError):
    pass


class Camera:
    group = 0
    channel = 1

    def __init__(self, width, height):
        self.width, self.height = width, height
        self.last_pts = None
        self.enabled = self.attached = False
        self.pool = None
        self.libs = [
            ct.CDLL(n, mode=os.RTLD_GLOBAL | os.RTLD_LAZY)
            for n in ("libatomic.so.1", "libsys.so", "libvo.so", "libvpss.so")
        ]
        self.sys, self.vpss = self.libs[1], self.libs[3]
        self.sys.CVI_SYS_MmapCache.argtypes = [ct.c_uint64, ct.c_uint32]
        self.sys.CVI_SYS_MmapCache.restype = ct.c_void_p
        self.sys.CVI_SYS_IonInvalidateCache.argtypes = [ct.c_uint64, ct.c_void_p, ct.c_uint32]
        self.sys.CVI_SYS_Munmap.argtypes = [ct.c_void_p, ct.c_uint32]
        self.sys.CVI_VB_CreatePool.restype = ct.c_uint32
        with open("/proc/cvitek/vpss") as stream:
            status = stream.read().split("VPSS CHN ATTR")[1].split("VPSS GRP CROP")[0]
        if not re.search(r"#\s*0\s+#\s*1\s+N\s", status):
            raise RuntimeError("VPSS channel 0/1 is already in use")
        attr = ct.create_string_buffer(512)
        checked(self.vpss.CVI_VPSS_GetChnAttr(0, 0, attr), "get RGB channel attributes")
        if struct.unpack_from("<I", attr, 12)[0] != 0:
            raise ValueError("Reference channel must be packed RGB888")
        struct.pack_into("<II", attr, 0, width, height)
        # Preserve actual sensor frames in low light. A fixed 30:15 divider also
        # halves a 10 fps sensor stream, making a 300 ms history unrepresentable.
        struct.pack_into("<ii", attr, 16, -1, -1)
        block = ((3 * width + 63) // 64 * 64 * height + 4095) // 4096 * 4096
        pool = self.sys.CVI_VB_CreatePool(struct.pack("<III32s", block, 4, 2, b"isaac-wrist"))
        if pool == 0xFFFFFFFF:
            raise MemoryError("Camera frame pool unavailable")
        self.pool = pool
        try:
            checked(self.vpss.CVI_VPSS_SetChnAttr(0, 1, attr), "configure spare channel")
            checked(self.vpss.CVI_VPSS_AttachVbPool(0, 1, pool), "attach frame pool")
            self.attached = True
            checked(self.vpss.CVI_VPSS_EnableChn(0, 1), "enable spare channel")
            self.enabled = True
        except BaseException:
            self.close()
            raise

    def read(self):
        frame = ct.create_string_buffer(512)
        result = self.vpss.CVI_VPSS_GetChnFrame(0, 1, frame, 400)
        if result:
            raise FrameReadError(f"get frame failed (0x{result & 0xFFFFFFFF:08x})")
        try:
            w, h, fmt = struct.unpack_from("<III", frame)
            (stride,) = struct.unpack_from("<I", frame, 32)
            (phys,) = struct.unpack_from("<Q", frame, 48)
            (length,) = struct.unpack_from("<I", frame, 96)
            (pts,) = struct.unpack_from("<Q", frame, 120)
            if (
                (w, h, fmt) != (self.width, self.height, 0)
                or not phys
                or not 3 * w <= stride <= 3 * w + 256
                or not stride * h <= length <= 1024 * 1024
            ):
                raise ValueError("Unexpected RGB frame layout")
            if self.last_pts is not None and 0 < pts - self.last_pts < 52000:
                return pts / 1e6, None
            self.last_pts = pts
            ptr = self.sys.CVI_SYS_MmapCache(phys, length)
            if not ptr:
                raise MemoryError("Frame mapping failed")
            try:
                checked(self.sys.CVI_SYS_IonInvalidateCache(phys, ptr, length), "invalidate frame cache")
                raw = ct.string_at(ptr, stride * h)
            finally:
                checked(self.sys.CVI_SYS_Munmap(ptr, length), "unmap frame")
            packed = b"".join(raw[i : i + 3 * w] for i in range(0, stride * h, stride))
            return pts / 1e6, packed[0::3] + packed[1::3] + packed[2::3]
        finally:
            checked(self.vpss.CVI_VPSS_ReleaseChnFrame(0, 1, frame), "release frame")

    def close(self):
        if self.enabled:
            checked(self.vpss.CVI_VPSS_DisableChn(0, 1), "disable spare channel")
            self.enabled = False
        if self.attached:
            checked(self.vpss.CVI_VPSS_DetachVbPool(0, 1), "detach frame pool")
            self.attached = False
        if self.pool is not None:
            checked(self.sys.CVI_VB_DestroyPool(self.pool), "destroy frame pool")
            self.pool = None


if __name__ == "__main__":
    stopping = False

    def terminate(sig, frame):
        # A successful GetChnFrame must always reach its matching ReleaseChnFrame.
        global stopping
        stopping = True

    signal.signal(signal.SIGTERM, terminate)
    camera = Camera(int(sys.argv[1]), int(sys.argv[2]))
    try:
        while not stopping:
            try:
                stamp, rgb = camera.read()
            except FrameReadError:
                if stopping:
                    break
                raise
            if stopping or rgb is None:
                continue
            sys.stdout.buffer.write(struct.pack("<d", stamp) + rgb)
            sys.stdout.buffer.flush()
    finally:
        camera.close()
