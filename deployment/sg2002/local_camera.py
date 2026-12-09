"""Read the kit's public H.264 WebSocket locally on an SG2002 with FFmpeg 4.x."""
import ctypes as ct
import time
from pathlib import Path

from _ws import connect


def bind(lib, name, result, *args):
    fn = getattr(lib,name)
    fn.argtypes, fn.restype = list(args), result
    return fn


class Frame(ct.Structure):
    _fields_ = [("data",ct.c_void_p*8),("stride",ct.c_int*8),("extended",ct.c_void_p),
                ("width",ct.c_int),("height",ct.c_int),("samples",ct.c_int),("format",ct.c_int)]


class Camera:
    def __init__(self, width, height):
        self.width,self.height = width,height
        codec,util=ct.CDLL("/usr/lib/libavcodec.so.58"),ct.CDLL("/usr/lib/libavutil.so.56")
        ptr,num=ct.c_void_p,ct.c_int
        decoder=bind(codec,"avcodec_find_decoder_by_name",ptr,ct.c_char_p)(b"h264")
        self.ctx=ptr(bind(codec,"avcodec_alloc_context3",ptr,ptr)(decoder))
        self.free_ctx=bind(codec,"avcodec_free_context",None,ct.POINTER(ptr))
        self.packet=ptr(bind(codec,"av_packet_alloc",ptr)())
        self.frame=ptr(bind(util,"av_frame_alloc",ptr)())
        self.free_packet=bind(codec,"av_packet_free",None,ct.POINTER(ptr))
        self.free_frame=bind(util,"av_frame_free",None,ct.POINTER(ptr))
        if not all([decoder,self.ctx,self.packet,self.frame]):
            raise MemoryError("H.264 decoder allocation failed")
        # P-only wrist stream: avoid the deblocking pass in the software decoder.
        set_option = bind(util, "av_opt_set_int", num, ptr, ct.c_char_p, ct.c_int64, num)
        if set_option(self.ctx, b"skip_loop_filter", 48, 0) < 0:
            raise RuntimeError("Cannot configure H.264 deblocking")
        if bind(codec,"avcodec_open2",num,ptr,ptr,ptr)(self.ctx,decoder,None)<0:
            raise RuntimeError("H.264 decoder unavailable")
        self.alloc=bind(util,"av_mallocz",ptr,ct.c_size_t)
        self.free=bind(util,"av_free",None,ptr)
        self.from_data=bind(codec,"av_packet_from_data",num,ptr,ptr,num)
        self.unref=bind(codec,"av_packet_unref",None,ptr)
        self.send=bind(codec,"avcodec_send_packet",num,ptr,ptr)
        self.receive=bind(codec,"avcodec_receive_frame",num,ptr,ptr)
        lib=ct.CDLL(str(Path(__file__).with_name("libplanar_rgb.so").resolve()))
        self.convert=bind(lib,"downsample_yuv420",None,ptr,ptr,ptr,*([num]*8),ptr,ptr)
        self.floats=ct.create_string_buffer(width*height*3*4)
        self.rgb=ct.create_string_buffer(width*height*3)
        self.ws=connect("ws://127.0.0.1:8001/",timeout=3)
        self.synced=False

    def read(self):
        deadline=time.monotonic()+4
        while time.monotonic()<deadline:
            msg=self.ws.recv(timeout=max(.05,deadline-time.monotonic()))
            if not isinstance(msg,bytes) or len(msg)<13:
                continue
            data=msg[:-8]
            if not self.synced:
                self.synced=any(n and n[0]&31==5 for n in data.split(b"\x00\x00\x01")[1:])
                if not self.synced:
                    continue
            stamp=int.from_bytes(msg[-8:], "little")
            addr=self.alloc(len(data)+64)
            if not addr:
                raise MemoryError("Packet allocation failed")
            ct.memmove(addr,data,len(data))
            if self.from_data(self.packet,addr,len(data))<0:
                self.free(addr)
                raise MemoryError("Packet initialization failed")
            try:
                if self.send(self.ctx,self.packet)<0:
                    raise RuntimeError("H.264 packet rejected")
            finally:
                self.unref(self.packet)
            ret=self.receive(self.ctx,self.frame)
            if ret == -11:
                continue
            if ret < 0:
                raise RuntimeError("H.264 frame decode failed")
            f=Frame.from_address(self.frame.value)
            if f.width!=1280 or f.height!=720 or f.format not in (0,12):
                raise ValueError(f"Unexpected frame {f.width}x{f.height} format {f.format}")
            self.convert(*f.data[:3],*f.stride[:3],f.width,f.height,self.width,self.height,
                         int(f.format==12),self.floats,self.rgb)
            return stamp,self.floats.raw,self.rgb.raw
        raise TimeoutError("No fresh H.264 frame in four seconds")

    def close(self):
        self.ws.close()
        self.free_frame(ct.byref(self.frame))
        self.free_packet(ct.byref(self.packet))
        self.free_ctx(ct.byref(self.ctx))
